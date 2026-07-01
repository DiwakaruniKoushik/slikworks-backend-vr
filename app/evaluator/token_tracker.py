# app/evaluator/token_tracker.py

"""
Token & latency observability for verification evaluation.

Two responsibilities:

  1. LOG LINE PER CALL — after each LLM call completes (whether single,
     row-batched, multi-question, or fallback), emit a structured log
     line with tokens in/out, latency, provider, question(s), and a
     running review total. Easy to `tail -f` while a run is in progress
     to watch cost accumulate.

  2. PERSISTED ROLLUP — atomically increment aggregate stats on the
     `verification_reviews` document. Fields: `token_stats.total_calls`,
     `total_tokens_in`, `total_tokens_out`, `total_llm_latency_ms`,
     `by_question.<qid>.{calls,tokens_in,tokens_out,latency_ms}`,
     `by_call_type.<type>.{calls,tokens_in,tokens_out,latency_ms}`.

     All updates use `$inc` with atomic MongoDB semantics — safe under
     concurrent question/row evaluation.

Deterministic calls
-------------------
Deterministic verdicts (F-1.2, F-2.1, F-2.4, F-3.3, F-3.5, C-3.1, C-4.1,
C-4.3) don't invoke an LLM, so tokens_in/tokens_out/latency_ms are all
zero. The tracker still counts them as a "call" (via call_type=
"deterministic") so per-question call counts remain accurate — e.g.
you can query "how many F-2.1 evaluations happened on this review"
without special-casing deterministic questions.

Call types
----------
The `call_type` field distinguishes evaluation paths so cost analysis
can attribute time and tokens to the right path:

  "single"            — Single question × single row LLM call (baseline path).
  "row_batch"         — N rows × 1 question in one call (Stage 2, parked).
  "multi_question"    — 1 row × N questions in one call (Stage 3, active).
  "row_batch_fallback"        — Retry after a row-batch call failed.
  "multi_question_fallback"   — Retry after a multi-question call failed.
  "deterministic"     — Deterministic verdict (no LLM).

Question-ID key encoding (dot handling)
---------------------------------------
Question IDs contain dots (e.g. "F-1.3"). MongoDB interprets '.' in a
dotted key path as a sub-object separator, which would silently split
"F-1.3" into a nested "F-1 → 3" structure inside token_stats.by_question.
To avoid that, we substitute '.' → '_' when writing the by_question key:
  "F-1.3" → stored under `token_stats.by_question.F-1_3`
Reader code (see cost_report.py) inverts this transform on display so
users see "F-1.3" in reports. Storage-only transform.

Reviews written before this transform was added carry the legacy nested
shape; cost_report.py handles both shapes on read.

Cost analysis via MongoDB
-------------------------
Persisted rollups let you compare cost/latency between call_types
without re-scanning verification_question_results:

  db.verification_reviews.find(
      {_id: <id>},
      {token_stats: 1}
  )

For cross-review analysis, verification_question_results still carries
per-call tokens_in / tokens_out / latency_ms / evaluated_by / batch_call_id,
so cross-review aggregations remain the source of truth. token_stats
on the review is a fast-read summary, not a replacement.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from bson import ObjectId
from motor.motor_asyncio import AsyncIOMotorDatabase


log = logging.getLogger(__name__)


# ── Constants ────────────────────────────────────────────────────────────────

REVIEWS_COLLECTION = "verification_reviews"


# Valid call_type values. Kept explicit so any typo in a caller surfaces
# at review time rather than as a mysterious missing rollup bucket.
CALL_TYPES = frozenset({
    "single",
    "row_batch",
    "multi_question",
    "row_batch_fallback",
    "multi_question_fallback",
    "deterministic",
})


# ── Call record shape ────────────────────────────────────────────────────────

@dataclass
class CallRecord:
    """
    Data captured per LLM call (or deterministic verdict) for both the
    log line and the persisted rollup.

    Fields:
      call_type    — one of CALL_TYPES (see module docstring).
      question_ids — list of question IDs this call evaluated. For single
                     & row_batch: one ID. For multi_question: N IDs.
      row_count    — how many rows this call produced verdicts for. For
                     single & multi_question: 1. For row_batch: N. For
                     deterministic: 1 (per-row verdicts).
      provider     — LLM provider label (e.g. "openrouter"). Empty for
                     deterministic calls.
      model        — LLM model string. Empty for deterministic calls.
      tokens_in    — prompt tokens consumed by the call. Zero for
                     deterministic.
      tokens_out   — completion tokens produced by the call. Zero for
                     deterministic.
      latency_ms   — end-to-end LLM latency in milliseconds. Zero for
                     deterministic.
      batch_call_id — UUID for row-batch and multi-question calls, so
                     downstream analysis can group per-verdict rows back
                     to their source call. None for single & deterministic.
      finish_reason — LLM finish_reason if available (from raw_metadata).
                     "length" indicates truncation — a critical signal.

    Every field except `batch_call_id` and `finish_reason` is required;
    zero-valued numeric fields are fine.
    """
    call_type:      str
    question_ids:   List[str]
    row_count:      int
    provider:       str
    model:          str
    tokens_in:      int
    tokens_out:     int
    latency_ms:     int
    batch_call_id:  Optional[str] = None
    finish_reason:  Optional[str] = None


# ── UUID helper ──────────────────────────────────────────────────────────────

def new_batch_call_id() -> str:
    """
    Return a UUID4 string. Called by the orchestrator once per batched
    LLM call (row_batch or multi_question) so all persisted result docs
    from that call share a batch_call_id.
    """
    return str(uuid.uuid4())


# ── Question ID key encoding ─────────────────────────────────────────────────
#
# MongoDB interprets '.' in dotted keys as a sub-object separator. Question
# IDs like "F-1.3" would split into a nested `F-1 → 3` structure under
# `token_stats.by_question` if written directly. We substitute '_' for '.'
# on write. Reader code un-substitutes on display so users still see the
# canonical "F-1.3" form in reports.
#
# Keep this transform trivial and centralized — if a question ID convention
# ever changes (e.g. gains slashes), extend `_encode_qid_for_storage` and
# the reader in cost_report.py in lockstep.

def _encode_qid_for_storage(qid: str) -> str:
    """Encode a question ID for use as a MongoDB nested-object key."""
    return qid.replace(".", "_")


# ── Log line ─────────────────────────────────────────────────────────────────

def _fmt_qids(qids: List[str], max_shown: int = 4) -> str:
    """Compact question-id list for log lines."""
    if not qids:
        return "-"
    if len(qids) <= max_shown:
        return ",".join(qids)
    return ",".join(qids[:max_shown]) + f"+{len(qids) - max_shown}"


def log_call(
    *,
    review_id:      str,
    record:         CallRecord,
    running_total:  Optional[Dict[str, int]] = None,
) -> None:
    """
    Emit a single log line for one completed call.

    Format (space-separated k=v pairs, easy to grep/awk):

      VR_CALL review=<id> type=<call_type> qids=<qid1,qid2,...>
              rows=<N> tokens_in=<N> tokens_out=<N> lat_ms=<N>
              provider=<name> model=<name> [finish=<reason>]
              [batch_call_id=<uuid>]
              [total_calls=<N> total_in=<N> total_out=<N>]

    running_total (optional) reflects the review-level accumulator AFTER
    this call's numbers are added, so you can watch cost climb in real
    time without waiting for the persisted rollup.
    """
    parts: List[str] = [
        f"review={review_id}",
        f"type={record.call_type}",
        f"qids={_fmt_qids(record.question_ids)}",
        f"rows={record.row_count}",
        f"tokens_in={record.tokens_in}",
        f"tokens_out={record.tokens_out}",
        f"lat_ms={record.latency_ms}",
    ]

    if record.provider:
        parts.append(f"provider={record.provider}")
    if record.model:
        # Model strings can contain slashes (e.g. qwen/qwen3-30b-...).
        # Keep unquoted; the format is space-separated, not JSON, so a
        # slash is fine.
        parts.append(f"model={record.model}")

    if record.finish_reason:
        parts.append(f"finish={record.finish_reason}")
    if record.batch_call_id:
        parts.append(f"batch_call_id={record.batch_call_id}")

    if running_total:
        parts.append(f"total_calls={running_total.get('total_calls', 0)}")
        parts.append(f"total_in={running_total.get('total_tokens_in', 0)}")
        parts.append(f"total_out={running_total.get('total_tokens_out', 0)}")

    # WARNING when the LLM truncated. Batching failures often manifest here
    # first — a length-truncated response is why row-batching's fallback
    # path exists.
    if record.finish_reason == "length":
        log.warning("VR_CALL " + " ".join(parts) + " [TRUNCATED]")
    else:
        log.info("VR_CALL " + " ".join(parts))


# ── Persisted rollup ─────────────────────────────────────────────────────────

class TokenTracker:
    """
    Persisted-rollup incrementer. Owns the `token_stats` subdoc on the
    verification_reviews document.

    Usage pattern:
        tracker = TokenTracker(db)
        # after each LLM call or deterministic verdict:
        await tracker.record_call(review_id=..., record=call_record)

    Concurrency safety
    ------------------
    All mutations use `$inc` on nested fields (e.g.
    `token_stats.by_question.F-1_3.tokens_in`). MongoDB `$inc` is atomic
    per-field, so concurrent question/row evaluation cannot race. The
    only failure mode is transient MongoDB unavailability, which the
    tracker logs and continues past — observability failures must not
    break evaluation.

    Reset semantics
    ---------------
    The rollup is cumulative from review creation. A re-run of the same
    review adds to the existing totals. If a fresh baseline is needed,
    delete the token_stats subdoc explicitly before the run.
    """

    def __init__(self, db: AsyncIOMotorDatabase):
        self.db = db

    async def record_call(
        self,
        *,
        review_id: str,
        record:    CallRecord,
        emit_log:  bool = True,
    ) -> Dict[str, int]:
        """
        Increment rollup counters for one completed call AND (optionally)
        emit the log line. Returns the review-level running totals after
        the increment so the caller can pass them through to log_call.

        On persistence failure (network hiccup, invalid review_id, etc.)
        logs the exception and returns an empty dict — the running total
        just won't appear in the log line for this one call. Evaluation
        continues.

        Args:
            review_id: The review's Mongo _id as a string.
            record:    The CallRecord for this call.
            emit_log:  If True (default), also emit the log line via
                       log_call() with the updated running total.
        """
        # Guard: skip persistence if review_id isn't a valid ObjectId. We
        # still emit the log line — observability is best-effort.
        if not ObjectId.is_valid(review_id):
            log.warning(
                "TokenTracker: invalid review_id %r; skipping persist",
                review_id,
            )
            if emit_log:
                log_call(review_id=review_id, record=record, running_total=None)
            return {}

        if record.call_type not in CALL_TYPES:
            # Warn but keep going — this is an observability layer, we
            # do not want to raise into the evaluator.
            log.warning(
                "TokenTracker: unknown call_type %r; recording under 'other'",
                record.call_type,
            )
            call_type_key = "other"
        else:
            call_type_key = record.call_type

        # Build the $inc document. Top-level totals + per-call-type +
        # per-question. Using dotted keys directly is the standard idiom
        # for nested $inc in MongoDB.
        inc: Dict[str, int] = {
            "token_stats.total_calls":         1,
            "token_stats.total_tokens_in":     record.tokens_in,
            "token_stats.total_tokens_out":    record.tokens_out,
            "token_stats.total_llm_latency_ms": record.latency_ms,

            f"token_stats.by_call_type.{call_type_key}.calls":       1,
            f"token_stats.by_call_type.{call_type_key}.tokens_in":   record.tokens_in,
            f"token_stats.by_call_type.{call_type_key}.tokens_out":  record.tokens_out,
            f"token_stats.by_call_type.{call_type_key}.latency_ms":  record.latency_ms,
        }

        # Per-question rollup. For multi_question calls, EVERY question
        # in the call is credited with a "call" — that reflects the fact
        # that N verdicts were produced. Tokens are ALREADY split
        # proportionally at the call site (see _persist_verdict_from_*
        # in service.py), so the tokens_in / tokens_out on the CallRecord
        # here represent the CALL total. For per-question rollup, we
        # split those totals evenly across the N questions — same
        # split logic the persist path uses, so per-question rollup
        # sums back to the call total.
        n_qids = max(1, len(record.question_ids))
        per_q_in     = record.tokens_in  // n_qids
        per_q_out    = record.tokens_out // n_qids
        per_q_lat_ms = record.latency_ms

        # Remainder attribution — last qid gets the leftover so
        # sum(by_question[qid].tokens_in for qid in call.qids) equals
        # call.tokens_in exactly.
        remainder_in  = record.tokens_in  - per_q_in  * n_qids
        remainder_out = record.tokens_out - per_q_out * n_qids

        for i, qid in enumerate(record.question_ids):
            is_last = (i == n_qids - 1)
            add_in  = per_q_in  + (remainder_in  if is_last else 0)
            add_out = per_q_out + (remainder_out if is_last else 0)

            # Encode the question ID so MongoDB doesn't parse the '.'
            # inside it as a sub-object separator. See module docstring
            # and _encode_qid_for_storage() above.
            qkey = _encode_qid_for_storage(qid)

            inc[f"token_stats.by_question.{qkey}.calls"]      = 1
            inc[f"token_stats.by_question.{qkey}.tokens_in"]  = add_in
            inc[f"token_stats.by_question.{qkey}.tokens_out"] = add_out
            inc[f"token_stats.by_question.{qkey}.latency_ms"] = per_q_lat_ms

        running_total: Dict[str, int] = {}
        try:
            # Use find_one_and_update with return_document=AFTER-equivalent
            # (projection={'token_stats': 1}) so we get the post-increment
            # totals in a single round-trip.
            from pymongo import ReturnDocument
            updated = await self.db[REVIEWS_COLLECTION].find_one_and_update(
                {"_id": ObjectId(review_id)},
                {"$inc": inc},
                projection={"token_stats.total_calls":         1,
                            "token_stats.total_tokens_in":     1,
                            "token_stats.total_tokens_out":    1,
                            "token_stats.total_llm_latency_ms": 1},
                return_document=ReturnDocument.AFTER,
            )
            if updated:
                ts = updated.get("token_stats") or {}
                running_total = {
                    "total_calls":          ts.get("total_calls", 0),
                    "total_tokens_in":      ts.get("total_tokens_in", 0),
                    "total_tokens_out":     ts.get("total_tokens_out", 0),
                    "total_llm_latency_ms": ts.get("total_llm_latency_ms", 0),
                }
        except Exception:
            # Observability failures MUST NOT break evaluation. Log and
            # move on; the log line for this call will lack the running
            # total but the call itself was fine.
            log.exception(
                "TokenTracker: failed to persist rollup for review %s",
                review_id,
            )

        if emit_log:
            log_call(
                review_id=review_id,
                record=record,
                running_total=running_total or None,
            )

        return running_total

    # ── Read helpers ──────────────────────────────────────────────────────────

    async def get_stats(self, review_id: str) -> Dict[str, Any]:
        """
        Read the token_stats subdoc for a review. Returns an empty dict
        if the review or subdoc doesn't exist.

        Used by dashboards / cost-analysis endpoints. Not used inside
        the eval hot path.
        """
        if not ObjectId.is_valid(review_id):
            return {}
        doc = await self.db[REVIEWS_COLLECTION].find_one(
            {"_id": ObjectId(review_id)},
            projection={"token_stats": 1},
        )
        if not doc:
            return {}
        return doc.get("token_stats") or {}

    async def reset_stats(self, review_id: str) -> None:
        """
        Delete the token_stats subdoc for a review. Called before
        re-running a review from scratch if a fresh cost baseline is
        wanted. Safe to call even if token_stats doesn't exist.

        Rare operation — most reviews should keep their cumulative
        stats.
        """
        if not ObjectId.is_valid(review_id):
            return
        await self.db[REVIEWS_COLLECTION].update_one(
            {"_id": ObjectId(review_id)},
            {"$unset": {"token_stats": ""}},
        )