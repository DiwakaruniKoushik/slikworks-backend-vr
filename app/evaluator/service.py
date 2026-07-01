# app/evaluator/service.py

"""
EvaluatorService — orchestrates verification evaluation.

Given a verification review + a question, this service:
    1. Looks up the question's scope from the review doc
    2. Loads the right analysis data slice via the per-analysis data loader
    3. Builds per-row prompts via the dispatched prompt builder (when needed)
    4. Calls the configured LLMClient for each row, in parallel
       (capped by EVAL_MAX_CONCURRENCY)
    5. Persists each result via VerificationResultService

For bulk evaluation, `evaluate_review_bulk` evaluates multiple questions
IN PARALLEL (capped by EVAL_MAX_QUESTION_CONCURRENCY), and within each
question every row also runs in parallel (capped by EVAL_MAX_CONCURRENCY).
Peak in-flight LLM calls = EVAL_MAX_QUESTION_CONCURRENCY × EVAL_MAX_CONCURRENCY.
Defaults: 3 × 10 = 30 in-flight, which is balanced for Qwen3 via OpenRouter.

`manual_only` scope is SKIPPED by both single-question and bulk
evaluation. The question remains pending until a reviewer answers it
via the override endpoint.

Concurrency knobs:
    EVAL_MAX_CONCURRENCY            — in-flight LLM calls per question (default 10)
    EVAL_MAX_QUESTION_CONCURRENCY   — concurrent questions in bulk eval (default 3)
    EVAL_BATCH_SIZE                 — rows per batched LLM call (default 1 = disabled)

Batching (EVAL_BATCH_SIZE)
--------------------------
When EVAL_BATCH_SIZE > 1 AND the (analysis_type, scope) pair has a
batched prompt builder registered AND the question has a single-row
LLM builder (i.e. it's not a deterministic-only question), the
evaluator chunks the row list into batches of size EVAL_BATCH_SIZE
and dispatches each batch to a SINGLE LLM call that returns an array
of verdicts.

For FMEA per_row this batches F-1.3, F-2.2, F-3.1, F-3.2 (the four LLM
per_row questions). Deterministic per_row questions (F-1.2, F-2.4, F-3.3,
F-3.5) are unaffected — they never enter the LLM path and are handled
by the deterministic fast path inside _evaluate_one_row.

Batch failure handling
----------------------
If a batch returns fewer verdicts than rows sent (LLM truncated, malformed
JSON, hallucinated row_ids), the missing rows retry INDIVIDUALLY via
_evaluate_one_row. This preserves correctness at the cost of an extra
retry call for the missing subset. The single-row path is preserved
verbatim for exactly this reason — it's both the pre-batching behavior
AND the fallback path for partial batch failures.

Rollback
--------
Setting EVAL_BATCH_SIZE=1 (or unsetting the env var) reverts to the
pre-Stage-2 single-row behavior for every question. No code redeploy.

Analysis dispatch
-----------------
Data loader + prompt builder selection both key off `review.analysis_type`.
At chunk 3b the only registered analysis_type is "hara"; chunk 3c adds the
FMEA branch in `get_loader_for_analysis` and chunk 3d registers the FMEA
prompt builders. Unknown analysis types raise HTTP 500.

`get_loader_for_analysis` is public (no leading underscore) because the
Option-C backfill script imports it directly — see
scripts/backfill_staleness_flags.py.

Deterministic-only scopes
-------------------------
Some (analysis_type, scope) combinations have NO registered LLM prompt
builder by design — every question at that scope is deterministic. The
canonical example is ("fmea", "per_component"): F-2.1 is the sole
per_component question and is fully deterministic, so registering an LLM
builder for it would be dead code.

For those scopes the builder lookup may return None. The deterministic
fast path in _evaluate_one_row handles every row; if a row ever falls
through to the LLM path with builder=None, that's a configuration error
(question is neither in the deterministic registry nor has an LLM
builder) and we log + count as failure rather than crashing the whole
evaluation.

Persisted staleness (Option C)
------------------------------
Both upsert paths (deterministic + LLM) write `analysis_type` and
`analysis_id` so the bulk staleness-recompute path can find all results
for an analysis in a single indexed query. Without these denormalized
pointers, recompute would need to join via review_id → review collection,
which doesn't scale.
"""

from __future__ import annotations

import asyncio
import logging
import os
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

from bson import ObjectId
from fastapi import HTTPException
from motor.motor_asyncio import AsyncIOMotorDatabase

from app.evaluator import row_key as rowkey
from app.evaluator.data_loaders import (
    HaraDataLoader,
    HaraNotFoundError,
    FmeaDataLoader,
    FmeaNotFoundError,
)
from app.evaluator.deterministic_checks import try_deterministic_verdict
from app.evaluator.fmea_deterministic_checks import try_fmea_deterministic_verdict
from app.evaluator.prompts import SYSTEM_PROMPT, get_builder, get_batch_builder
from app.evaluator.verdict_schema import VERDICT_SCHEMA, BATCH_VERDICT_SCHEMA
from app.llm import LLMClient, LLMError, LLMMessage, get_llm_client
from app.services.verification_job_service import VerificationJobService
from app.services.verification_result_service import VerificationResultService


log = logging.getLogger(__name__)


# ── Data loader dispatch ─────────────────────────────────────────────────────

def get_loader_for_analysis(
    analysis_type: str,
    db: AsyncIOMotorDatabase,
    analysis_id: str,
):
    """
    Return the right data loader for the analysis type.

    Currently registered:
        - "hara" → HaraDataLoader (HARA's hara_studies + related collections)
        - "fmea" → FmeaDataLoader (FMEA's analyses collection)

    All loaders share the same public interface: `load_whole_document_row()`
    plus optionally `load_per_<scope>_rows()` for analyses that support
    per-entity scopes. HARA exposes all five HARA scopes;
    FMEA exposes whole_document, per_row, per_component.

    Public (no leading underscore) so the Option-C backfill script can
    import this dispatch helper directly. Raises ValueError for unknown
    analysis types — callers convert to HTTP 500.
    """
    if analysis_type == "hara":
        return HaraDataLoader(db, analysis_id)
    if analysis_type == "fmea":
        return FmeaDataLoader(db, analysis_id)
    raise ValueError(
        f"No data loader registered for analysis_type={analysis_type!r}"
    )


# ── Configuration ─────────────────────────────────────────────────────────────

DEFAULT_MAX_CONCURRENCY          = 10   # per-question (row-level)
DEFAULT_MAX_QUESTION_CONCURRENCY = 3    # bulk-eval (question-level)
DEFAULT_BATCH_SIZE               = 1    # 1 = batching disabled

# Per-call output token cap for SINGLE-ROW LLM calls. Each single-row verdict
# fits comfortably in 1024 tokens (short rationale + up to 5 references).
MAX_TOKENS = 1024

# Per-call output token cap for BATCHED LLM calls. Sized to fit
# EVAL_BATCH_SIZE verdicts × ~150 tokens per verdict, with headroom.
# At the recommended batch size of 15, budget is ~2250; we set 4096
# so Qwen has room to produce full-length rationales for a full batch
# plus a safety margin without ever truncating mid-array.
BATCH_MAX_TOKENS = 4096


def _max_concurrency() -> int:
    """Per-question row-level concurrency. Caps in-flight LLM calls per question."""
    raw = os.getenv("EVAL_MAX_CONCURRENCY")
    if not raw:
        return DEFAULT_MAX_CONCURRENCY
    try:
        return max(1, int(raw))
    except ValueError:
        return DEFAULT_MAX_CONCURRENCY


def _max_question_concurrency() -> int:
    """Bulk-eval question-level concurrency. Caps simultaneously-evaluated questions."""
    raw = os.getenv("EVAL_MAX_QUESTION_CONCURRENCY")
    if not raw:
        return DEFAULT_MAX_QUESTION_CONCURRENCY
    try:
        return max(1, int(raw))
    except ValueError:
        return DEFAULT_MAX_QUESTION_CONCURRENCY


def _batch_size() -> int:
    """
    Per-batch row count for the batched LLM path.

    - EVAL_BATCH_SIZE=1 (default) or unset → batching disabled;
      evaluator uses the single-row LLM path for every row.
    - EVAL_BATCH_SIZE>1 → rows are chunked into groups of this size and
      dispatched to the batched LLM call, ONE call per batch.

    Set to 15 for recommended cost/quality tradeoff after Stage 1 verification.
    Set to 1 to instantly revert to Stage 1 behavior (no code redeploy).
    """
    raw = os.getenv("EVAL_BATCH_SIZE")
    if not raw:
        return DEFAULT_BATCH_SIZE
    try:
        return max(1, int(raw))
    except ValueError:
        return DEFAULT_BATCH_SIZE


# ── Result shapes ─────────────────────────────────────────────────────────────

@dataclass
class QuestionEvaluationResult:
    """Summary of evaluating one question across all its rows."""
    question_id:    str
    scope:          str
    rows_total:     int
    rows_succeeded: int
    rows_failed:    int
    skipped_reason: Optional[str] = None     # "manual_only" | "no_rows" | None


@dataclass
class BulkEvaluationResult:
    """Summary of evaluating all LLM-evaluable questions in a review."""
    review_id:        str
    questions_total:  int
    rows_total:       int
    rows_succeeded:   int
    rows_failed:      int
    questions_skipped: int


# ── Service ──────────────────────────────────────────────────────────────────

class EvaluatorService:
    """
    Orchestrates verification evaluation. Stateless — safe to instantiate
    per request. The underlying LLM client is a module-level singleton.
    """

    def __init__(self, db: AsyncIOMotorDatabase):
        self.db = db
        self.result_service = VerificationResultService(db)
        self.job_service    = VerificationJobService(db)

    # ── Public API ────────────────────────────────────────────────────────────

    async def evaluate_question(
        self,
        *,
        review_id:   str,
        question_id: str,
        evaluated_by: str,
        job_id:      Optional[str] = None,
    ) -> QuestionEvaluationResult:
        """
        Evaluate one question across all its rows, persisting each result.

        If the question has scope=manual_only, skips entirely and returns
        a result with skipped_reason="manual_only".

        Job tracking: if `job_id` is provided, increments job progress as
        rows complete. Caller is responsible for marking the job
        completed/failed at the end.

        Dispatch model
        --------------
        Deterministic fast path is invoked per-row inside _evaluate_one_row
        for every question — its cost is one function call per row and it
        returns None quickly for questions that aren't in the deterministic
        registry.

        For rows that fall through to the LLM path, the dispatch is:
            - Batched: if (analysis_type, scope) has a batched builder,
              scope is per_row, single-row builder exists, and
              EVAL_BATCH_SIZE > 1 → batch rows and dispatch to
              _evaluate_row_batch.
            - Single-row: otherwise → dispatch each row to _evaluate_one_row.

        The single-row path is preserved verbatim; it's both the pre-Stage-2
        behavior AND the fallback for partial batch failures inside
        _evaluate_row_batch.
        """
        review, criterion, question = await self._lookup_question(review_id, question_id)
        scope = question.get("scope")

        # manual_only is a current-config skip, not a permanent classification.
        # If the template later moves a question to a non-manual scope, this
        # branch will no longer fire and the question will get evaluated.
        if scope == "manual_only":
            log.info(
                "Skipping question %s (manual_only)", question_id,
            )
            return QuestionEvaluationResult(
                question_id=question_id,
                scope=scope,
                rows_total=0,
                rows_succeeded=0,
                rows_failed=0,
                skipped_reason="manual_only",
            )

        # Analysis-type-aware dispatch. Both the prompt builder and the
        # data loader are picked based on review.analysis_type.
        analysis_type = review.get("analysis_type")
        if not analysis_type:
            raise HTTPException(
                status_code=500,
                detail=f"Review {review_id} has no analysis_type",
            )

        # Builder lookup is deferred / optional — deterministic-only scopes
        # (e.g. FMEA per_component, where F-2.1 is the sole question and is
        # fully deterministic) have no registered LLM builder, and we must
        # not crash here. _evaluate_one_row uses the deterministic fast
        # path first; only if it declines a row do we need a builder.
        # If a row needs the LLM path with builder=None, _evaluate_one_row
        # surfaces a clear configuration error per-row.
        builder: Optional[Callable[..., str]] = None
        try:
            builder = get_builder(analysis_type, scope)
        except KeyError:
            # No LLM builder for this scope — that's acceptable for
            # deterministic-only scopes. Per-row LLM-path crashes are
            # handled inside _evaluate_one_row.
            log.info(
                "No LLM builder for analysis_type=%s scope=%s — relying on "
                "deterministic fast path for question %s.",
                analysis_type, scope, question_id,
            )

        # Stage 2: batched builder lookup. Returns None if no batched
        # builder is registered for this (analysis_type, scope) — safe,
        # we fall back to the single-row path.
        batch_builder: Optional[Callable[..., str]] = get_batch_builder(
            analysis_type, scope,
        )

        analysis_id = review.get("analysis_id")
        if not analysis_id:
            raise HTTPException(
                status_code=500,
                detail=f"Review {review_id} has no analysis_id",
            )

        try:
            loader = get_loader_for_analysis(analysis_type, self.db, analysis_id)
        except ValueError as e:
            raise HTTPException(status_code=500, detail=str(e))

        try:
            rows, document_updated_at = await self._load_rows_for_scope(loader, scope)
        except (HaraNotFoundError, FmeaNotFoundError) as e:
            # Either loader raises its own NotFound when the source analysis
            # doc is missing. Both surface as HTTP 404.
            raise HTTPException(status_code=404, detail=str(e))

        if not rows:
            log.info(
                "Question %s has no rows in scope %s — skipping",
                question_id, scope,
            )
            return QuestionEvaluationResult(
                question_id=question_id,
                scope=scope,
                rows_total=0,
                rows_succeeded=0,
                rows_failed=0,
                skipped_reason="no_rows",
            )

        # Common evaluation context — shared by both single-row and batched paths
        criterion_id       = criterion["criterion_id"]
        question_text      = question["text"]
        judgement_criteria = question.get("judgement_criteria") or []

        llm = get_llm_client()
        evaluated_by_label = f"llm:{llm.provider}:{llm.model}"

        # ── Dispatch: batched vs single-row ─────────────────────────────────
        #
        # Batch eligibility (all must be true):
        #   1. Scope has a batched builder registered
        #   2. Scope has a single-row LLM builder (so it's LLM-evaluable,
        #      not deterministic-only)
        #   3. EVAL_BATCH_SIZE > 1
        #   4. Scope is per_row (batching only applies to per-row today —
        #      whole_document is already one call; per_component is
        #      deterministic and doesn't reach the LLM path)
        #
        # If any is false, use the single-row path unchanged.

        batch_size = _batch_size()
        should_batch = (
            batch_builder is not None
            and builder is not None
            and batch_size > 1
            and scope == "per_row"
        )

        if should_batch:
            log.info(
                "Evaluating question %s with batching: %d rows, batch_size=%d, "
                "expected batches=%d",
                question_id, len(rows), batch_size,
                (len(rows) + batch_size - 1) // batch_size,
            )
            succeeded, failed = await self._evaluate_question_batched(
                llm=llm,
                review_id=review_id,
                criterion_id=criterion_id,
                question_id=question_id,
                question_text=question_text,
                scope=scope,
                single_row_builder=builder,
                batch_builder=batch_builder,
                rows=rows,
                document_updated_at=document_updated_at,
                evaluated_by_label=evaluated_by_label,
                job_id=job_id,
                judgement_criteria=judgement_criteria,
                analysis_type=analysis_type,
                analysis_id=analysis_id,
                batch_size=batch_size,
            )
        else:
            # Single-row path — unchanged from Stage 1
            sem = asyncio.Semaphore(_max_concurrency())
            tasks = [
                self._evaluate_one_row(
                    sem=sem,
                    llm=llm,
                    review_id=review_id,
                    criterion_id=criterion_id,
                    question_id=question_id,
                    question_text=question_text,
                    scope=scope,
                    builder=builder,
                    row=row,
                    document_updated_at=document_updated_at,
                    evaluated_by_label=evaluated_by_label,
                    job_id=job_id,
                    judgement_criteria=judgement_criteria,
                    analysis_type=analysis_type,
                    analysis_id=analysis_id,
                )
                for row in rows
            ]
            results = await asyncio.gather(*tasks, return_exceptions=False)
            succeeded = sum(1 for ok in results if ok)
            failed    = len(results) - succeeded

        return QuestionEvaluationResult(
            question_id=question_id,
            scope=scope,
            rows_total=len(rows),
            rows_succeeded=succeeded,
            rows_failed=failed,
            skipped_reason=None,
        )

    async def evaluate_review_bulk(
        self,
        *,
        review_id:    str,
        evaluated_by: str,
        job_id:       str,
    ) -> BulkEvaluationResult:
        """
        Evaluate every LLM-evaluable question in the review. Skips
        manual_only questions automatically.

        Concurrency model
        -----------------
        Questions are evaluated in parallel, capped by
        EVAL_MAX_QUESTION_CONCURRENCY (default 3). Within each question
        every row is also evaluated in parallel, capped by
        EVAL_MAX_CONCURRENCY (default 10). Peak in-flight LLM calls is
        the product: 3 × 10 = 30 by default.

        Progress tracking
        -----------------
        Each question increments `completed` on the job when its row
        evaluation finishes. The job's `total` is set once at the start
        to the total number of evaluable questions. Because questions
        finish out of order, progress will jitter rather than march in
        question_id order — that's fine for the UI which shows
        "X of Y questions complete" not a per-question state.
        """
        review = await self._lookup_review(review_id)

        # Collect every (criterion, question) pair for counting
        all_questions: List[Tuple[dict, dict]] = []
        for criterion in review.get("criteria", []):
            for q in criterion.get("questions", []):
                all_questions.append((criterion, q))

        evaluable = [
            (c, q) for (c, q) in all_questions
            if q.get("scope") != "manual_only"
        ]
        skipped = len(all_questions) - len(evaluable)

        q_concurrency = _max_question_concurrency()
        log.info(
            "Bulk eval starting: review=%s, %d questions total, %d to evaluate "
            "(question-concurrency=%d, row-concurrency=%d, batch_size=%d), %d skipped (manual)",
            review_id, len(all_questions), len(evaluable),
            q_concurrency, _max_concurrency(), _batch_size(), skipped,
        )

        # Set the job's total to the count of evaluable questions
        await self.job_service.update_progress(
            job_id=job_id,
            total=len(evaluable),
            completed=0,
        )

        # Counters need a lock since multiple question tasks finish in parallel
        counter_lock = asyncio.Lock()
        rows_total = rows_succeeded = rows_failed = 0
        questions_done = 0

        # Question-level semaphore — caps how many questions run concurrently
        question_sem = asyncio.Semaphore(q_concurrency)

        async def _run_question(criterion: dict, question: dict) -> None:
            nonlocal rows_total, rows_succeeded, rows_failed, questions_done
            qid   = question["question_id"]
            scope = question.get("scope")

            async with question_sem:
                # Surface the question in progress for the UI. With parallel
                # questions there will be multiple "running" at once; we show
                # the most-recently-started one (last write wins).
                try:
                    await self.job_service.update_progress(
                        job_id=job_id,
                        current_stage=f"Evaluating {qid} ({scope})",
                    )
                except Exception:
                    pass  # progress updates are advisory

                try:
                    res = await self.evaluate_question(
                        review_id=review_id,
                        question_id=qid,
                        evaluated_by=evaluated_by,
                        job_id=job_id,
                    )
                    async with counter_lock:
                        rows_total     += res.rows_total
                        rows_succeeded += res.rows_succeeded
                        rows_failed    += res.rows_failed
                except Exception:
                    log.exception("Question %s evaluation failed", qid)
                    async with counter_lock:
                        rows_failed += 1

                # Update the question-level progress counter
                async with counter_lock:
                    questions_done += 1
                    done_snapshot = questions_done
                try:
                    await self.job_service.update_progress(
                        job_id=job_id,
                        completed=done_snapshot,
                    )
                except Exception:
                    pass

        # Fire all questions; the semaphore throttles them
        await asyncio.gather(
            *[_run_question(c, q) for (c, q) in evaluable],
            return_exceptions=False,
        )

        return BulkEvaluationResult(
            review_id=review_id,
            questions_total=len(all_questions),
            rows_total=rows_total,
            rows_succeeded=rows_succeeded,
            rows_failed=rows_failed,
            questions_skipped=skipped,
        )

    # ── Batched-question orchestrator ────────────────────────────────────────

    async def _evaluate_question_batched(
        self,
        *,
        llm:                 LLMClient,
        review_id:           str,
        criterion_id:        str,
        question_id:         str,
        question_text:       str,
        scope:               str,
        single_row_builder:  Callable[..., str],
        batch_builder:       Callable[..., str],
        rows:                List[Dict[str, Any]],
        document_updated_at: Optional[Any],
        evaluated_by_label:  str,
        job_id:              Optional[str],
        judgement_criteria:  List[str],
        analysis_type:       str,
        analysis_id:         str,
        batch_size:          int,
    ) -> Tuple[int, int]:
        """
        Evaluate all rows of a question via batched LLM calls.

        Splits rows into chunks of `batch_size`, dispatches each chunk to
        _evaluate_row_batch, and aggregates the succeeded/failed counts.

        Deterministic fast-path handling
        --------------------------------
        Rows that resolve deterministically (via try_deterministic_verdict
        or try_fmea_deterministic_verdict) are pulled OUT of the row list
        and evaluated individually via _evaluate_one_row BEFORE batching.
        This is defensive — the batched builder is registered for per_row
        scope where none of the deterministic questions live today, so in
        practice this branch never fires. But if a deterministic question
        is ever added to a scope that also has an LLM builder, this keeps
        the deterministic fast path from being batched (which would send
        deterministic rows to the LLM and defeat the purpose).

        Concurrency: the row-level semaphore caps in-flight BATCHES, not
        in-flight rows. With batch_size=15 and semaphore=10, peak
        in-flight rows is 150. That's fine for OpenRouter capacity, and
        each batch is one HTTP request, so provider rate limits count
        batches, not rows.

        Returns:
            (succeeded, failed) row counts across all batches.
        """
        # Split off deterministic rows for individual evaluation. In current
        # config this list is always empty (deterministic per_row questions
        # aren't registered in BATCH_BUILDERS), but keeping the branch
        # future-proofs the orchestrator.
        deterministic_rows: List[Dict[str, Any]] = []
        llm_rows: List[Dict[str, Any]] = []
        for row in rows:
            det = try_deterministic_verdict(question_id, scope, row)
            if det is None:
                det = try_fmea_deterministic_verdict(question_id, scope, row)
            if det is not None:
                deterministic_rows.append(row)
            else:
                llm_rows.append(row)

        # Wrap concurrency around the batched dispatch. Semaphore caps
        # concurrent BATCH calls; each batch is one LLM call.
        sem = asyncio.Semaphore(_max_concurrency())

        # Individual-row tasks for deterministic rows (typically none, see
        # docstring). These share the single-row path so they get logged
        # with evaluator_label="deterministic:..." like normal.
        det_tasks = [
            self._evaluate_one_row(
                sem=sem,
                llm=llm,
                review_id=review_id,
                criterion_id=criterion_id,
                question_id=question_id,
                question_text=question_text,
                scope=scope,
                builder=single_row_builder,
                row=row,
                document_updated_at=document_updated_at,
                evaluated_by_label=evaluated_by_label,
                job_id=job_id,
                judgement_criteria=judgement_criteria,
                analysis_type=analysis_type,
                analysis_id=analysis_id,
            )
            for row in deterministic_rows
        ]

        # Chunk LLM rows into batches
        batches: List[List[Dict[str, Any]]] = [
            llm_rows[i : i + batch_size]
            for i in range(0, len(llm_rows), batch_size)
        ]

        batch_tasks = [
            self._evaluate_row_batch(
                sem=sem,
                llm=llm,
                review_id=review_id,
                criterion_id=criterion_id,
                question_id=question_id,
                question_text=question_text,
                scope=scope,
                batch_builder=batch_builder,
                single_row_builder=single_row_builder,
                batch=batch,
                document_updated_at=document_updated_at,
                evaluated_by_label=evaluated_by_label,
                job_id=job_id,
                judgement_criteria=judgement_criteria,
                analysis_type=analysis_type,
                analysis_id=analysis_id,
            )
            for batch in batches
        ]

        # Gather everything. Batch tasks return (succeeded, failed) tuples;
        # deterministic tasks return bools like _evaluate_one_row.
        det_results, batch_results = await asyncio.gather(
            asyncio.gather(*det_tasks, return_exceptions=False),
            asyncio.gather(*batch_tasks, return_exceptions=False),
        )

        det_succeeded = sum(1 for ok in det_results if ok)
        det_failed    = len(det_results) - det_succeeded

        batch_succeeded = sum(s for (s, _) in batch_results)
        batch_failed    = sum(f for (_, f) in batch_results)

        return det_succeeded + batch_succeeded, det_failed + batch_failed

    # ── Per-batch execution ──────────────────────────────────────────────────

    async def _evaluate_row_batch(
        self,
        *,
        sem:                 asyncio.Semaphore,
        llm:                 LLMClient,
        review_id:           str,
        criterion_id:        str,
        question_id:         str,
        question_text:       str,
        scope:               str,
        batch_builder:       Callable[..., str],
        single_row_builder:  Callable[..., str],
        batch:               List[Dict[str, Any]],
        document_updated_at: Optional[Any],
        evaluated_by_label:  str,
        job_id:              Optional[str],
        judgement_criteria:  List[str],
        analysis_type:       str,
        analysis_id:         str,
    ) -> Tuple[int, int]:
        """
        Evaluate one batch of rows via a single LLM call.

        Returns (succeeded, failed) counts for the batch.

        Failure modes handled:
            - LLM error / timeout / rate-limit → every row in the batch
              retries individually via _evaluate_one_row (full fallback).
              This preserves correctness if a batch call is unrecoverable
              — the rows still get evaluated, just at Stage 1 cost.
            - Structured output parsing failed (parsed_json is None) →
              same fallback as LLM error.
            - LLM returned FEWER verdicts than rows sent → matched rows
              get persisted normally; UNMATCHED rows retry individually.
              This handles output truncation and hallucinated row_ids.
            - LLM returned EXTRA verdicts (unknown row_id) → extras are
              discarded with a warning. Legitimate matched verdicts are
              still persisted.
            - Individual verdict parsing failed (missing verdict field,
              invalid enum, etc.) → that row retries individually.
        """
        async with sem:
            # Build a row_id → row lookup for post-response matching.
            # For FMEA per_row, row_id == detection_control_id.
            rows_by_id: Dict[str, Dict[str, Any]] = {}
            for r in batch:
                row_id = r.get("detection_control_id")
                if row_id:
                    rows_by_id[row_id] = r

            # Defensive: if any row lacks a stable row_id, we can't match
            # verdicts back. Fall back to single-row evaluation for the
            # whole batch — the single-row path doesn't depend on row_id
            # matching. This should never happen for FMEA per_row (every
            # DC has a UUID) but the guard costs nothing.
            if len(rows_by_id) != len(batch):
                log.warning(
                    "Batch for question %s has rows missing detection_control_id "
                    "(%d ids for %d rows). Falling back to single-row evaluation.",
                    question_id, len(rows_by_id), len(batch),
                )
                return await self._fallback_batch_to_single(
                    llm=llm,
                    review_id=review_id,
                    criterion_id=criterion_id,
                    question_id=question_id,
                    question_text=question_text,
                    scope=scope,
                    single_row_builder=single_row_builder,
                    rows=batch,
                    document_updated_at=document_updated_at,
                    evaluated_by_label=evaluated_by_label,
                    job_id=job_id,
                    judgement_criteria=judgement_criteria,
                    analysis_type=analysis_type,
                    analysis_id=analysis_id,
                    reason="missing_row_ids",
                )

            # Attempt the batched LLM call.
            try:
                user_prompt = batch_builder(
                    question_id=question_id,
                    question_text=question_text,
                    rows=batch,
                    judgement_criteria=judgement_criteria,
                )

                response = await llm.complete(
                    messages=[
                        LLMMessage(role="system", content=SYSTEM_PROMPT),
                        LLMMessage(role="user",   content=user_prompt),
                    ],
                    max_tokens=BATCH_MAX_TOKENS,
                    temperature=0.0,
                    response_schema=BATCH_VERDICT_SCHEMA,
                )

                if response.parsed_json is None:
                    log.warning(
                        "Batch for question %s: LLM returned no structured output. "
                        "Falling back to single-row for all %d rows.",
                        question_id, len(batch),
                    )
                    return await self._fallback_batch_to_single(
                        llm=llm,
                        review_id=review_id,
                        criterion_id=criterion_id,
                        question_id=question_id,
                        question_text=question_text,
                        scope=scope,
                        single_row_builder=single_row_builder,
                        rows=batch,
                        document_updated_at=document_updated_at,
                        evaluated_by_label=evaluated_by_label,
                        job_id=job_id,
                        judgement_criteria=judgement_criteria,
                        analysis_type=analysis_type,
                        analysis_id=analysis_id,
                        reason="no_structured_output",
                    )

            except LLMError as e:
                log.warning(
                    "Batch for question %s: LLM error: %s. "
                    "Falling back to single-row for all %d rows.",
                    question_id, e, len(batch),
                )
                return await self._fallback_batch_to_single(
                    llm=llm,
                    review_id=review_id,
                    criterion_id=criterion_id,
                    question_id=question_id,
                    question_text=question_text,
                    scope=scope,
                    single_row_builder=single_row_builder,
                    rows=batch,
                    document_updated_at=document_updated_at,
                    evaluated_by_label=evaluated_by_label,
                    job_id=job_id,
                    judgement_criteria=judgement_criteria,
                    analysis_type=analysis_type,
                    analysis_id=analysis_id,
                    reason="llm_error",
                )
            except Exception:
                log.exception(
                    "Batch for question %s: unexpected error. "
                    "Falling back to single-row for all %d rows.",
                    question_id, len(batch),
                )
                return await self._fallback_batch_to_single(
                    llm=llm,
                    review_id=review_id,
                    criterion_id=criterion_id,
                    question_id=question_id,
                    question_text=question_text,
                    scope=scope,
                    single_row_builder=single_row_builder,
                    rows=batch,
                    document_updated_at=document_updated_at,
                    evaluated_by_label=evaluated_by_label,
                    job_id=job_id,
                    judgement_criteria=judgement_criteria,
                    analysis_type=analysis_type,
                    analysis_id=analysis_id,
                    reason="unexpected_error",
                )

            # ── Match verdicts to rows ──────────────────────────────────────
            verdicts_array = response.parsed_json.get("verdicts", []) or []

            # Persist each verdict against its matched row. Track which row
            # ids got a verdict so we can identify unmatched rows.
            matched_row_ids: set = set()
            succeeded = 0
            failed = 0

            # Token accounting: the batch's total tokens_in/tokens_out are
            # allocated across matched rows proportionally so per-row token
            # aggregates stay meaningful. Rounding: floor divide + remainder
            # to the last row so totals still sum to the batch total.
            n_matched = 0  # counted below during first pass
            for v in verdicts_array:
                rid = v.get("row_id")
                if rid and rid in rows_by_id and rid not in matched_row_ids:
                    n_matched += 1

            if n_matched > 0:
                per_row_tokens_in  = response.tokens_in  // n_matched
                per_row_tokens_out = response.tokens_out // n_matched
                # Remainder tokens go on the last matched row so batch total
                # is preserved. Assigned when we persist the last matched row.
                remainder_in  = response.tokens_in  - per_row_tokens_in  * n_matched
                remainder_out = response.tokens_out - per_row_tokens_out * n_matched
                # latency_ms is per-batch; splitting it per-row would be
                # misleading (each row's LLM latency isn't really 1/N of
                # the batch). Attribute the full batch latency to every
                # matched row instead — the cost report interprets latency
                # as "time to first-usable-verdict", not "compute time".
                per_row_latency_ms = response.latency_ms
            else:
                per_row_tokens_in = per_row_tokens_out = 0
                remainder_in = remainder_out = 0
                per_row_latency_ms = 0

            # Persist matched verdicts. We track `remaining_to_persist` so we
            # know when to attach the remainder to the last row.
            remaining_to_persist = n_matched
            for v in verdicts_array:
                rid = v.get("row_id")
                if not rid or rid not in rows_by_id:
                    log.warning(
                        "Batch for question %s: unknown row_id %r in verdict; "
                        "discarding.",
                        question_id, rid,
                    )
                    continue
                if rid in matched_row_ids:
                    log.warning(
                        "Batch for question %s: duplicate row_id %r in verdicts; "
                        "keeping first.",
                        question_id, rid,
                    )
                    continue

                row = rows_by_id[rid]
                is_last = remaining_to_persist == 1

                ok = await self._persist_verdict_from_batch(
                    review_id=review_id,
                    criterion_id=criterion_id,
                    question_id=question_id,
                    scope=scope,
                    row=row,
                    verdict_dict=v,
                    document_updated_at=document_updated_at,
                    evaluated_by_label=evaluated_by_label,
                    analysis_type=analysis_type,
                    analysis_id=analysis_id,
                    tokens_in=per_row_tokens_in + (remainder_in if is_last else 0),
                    tokens_out=per_row_tokens_out + (remainder_out if is_last else 0),
                    latency_ms=per_row_latency_ms,
                    job_id=job_id,
                )
                if ok:
                    succeeded += 1
                    matched_row_ids.add(rid)
                    remaining_to_persist -= 1
                else:
                    failed += 1
                    # Don't add to matched_row_ids — the row will retry
                    # individually as unmatched below.

            # ── Handle unmatched rows via single-row retry ──────────────────
            unmatched = [
                r for rid, r in rows_by_id.items()
                if rid not in matched_row_ids
            ]
            if unmatched:
                log.warning(
                    "Batch for question %s: %d of %d rows unmatched after "
                    "batch response; retrying individually.",
                    question_id, len(unmatched), len(batch),
                )
                retry_succeeded, retry_failed = await self._fallback_batch_to_single(
                    llm=llm,
                    review_id=review_id,
                    criterion_id=criterion_id,
                    question_id=question_id,
                    question_text=question_text,
                    scope=scope,
                    single_row_builder=single_row_builder,
                    rows=unmatched,
                    document_updated_at=document_updated_at,
                    evaluated_by_label=evaluated_by_label,
                    job_id=job_id,
                    judgement_criteria=judgement_criteria,
                    analysis_type=analysis_type,
                    analysis_id=analysis_id,
                    reason="unmatched_in_batch_response",
                )
                succeeded += retry_succeeded
                failed    += retry_failed

            return succeeded, failed

    async def _fallback_batch_to_single(
        self,
        *,
        llm:                 LLMClient,
        review_id:           str,
        criterion_id:        str,
        question_id:         str,
        question_text:       str,
        scope:               str,
        single_row_builder:  Callable[..., str],
        rows:                List[Dict[str, Any]],
        document_updated_at: Optional[Any],
        evaluated_by_label:  str,
        job_id:              Optional[str],
        judgement_criteria:  List[str],
        analysis_type:       str,
        analysis_id:         str,
        reason:              str,
    ) -> Tuple[int, int]:
        """
        Retry a batch (or its unmatched subset) via the single-row path.

        Fresh semaphore = the fallback runs at full row-level concurrency
        without blocking on the batch semaphore (we're already inside a
        semaphore hold in the caller). Cost of fallback: N single-row LLM
        calls, same as Stage 1 for these rows.
        """
        log.info(
            "Falling back to single-row evaluation for question %s (%d rows, reason=%s)",
            question_id, len(rows), reason,
        )
        sem = asyncio.Semaphore(_max_concurrency())
        tasks = [
            self._evaluate_one_row(
                sem=sem,
                llm=llm,
                review_id=review_id,
                criterion_id=criterion_id,
                question_id=question_id,
                question_text=question_text,
                scope=scope,
                builder=single_row_builder,
                row=row,
                document_updated_at=document_updated_at,
                evaluated_by_label=evaluated_by_label,
                job_id=job_id,
                judgement_criteria=judgement_criteria,
                analysis_type=analysis_type,
                analysis_id=analysis_id,
            )
            for row in rows
        ]
        results = await asyncio.gather(*tasks, return_exceptions=False)
        succeeded = sum(1 for ok in results if ok)
        failed    = len(results) - succeeded
        return succeeded, failed

    async def _persist_verdict_from_batch(
        self,
        *,
        review_id:           str,
        criterion_id:        str,
        question_id:         str,
        scope:               str,
        row:                 Dict[str, Any],
        verdict_dict:        Dict[str, Any],
        document_updated_at: Optional[Any],
        evaluated_by_label:  str,
        analysis_type:       str,
        analysis_id:         str,
        tokens_in:           int,
        tokens_out:          int,
        latency_ms:          int,
        job_id:              Optional[str],
    ) -> bool:
        """
        Persist one verdict from a batch response.

        Returns True on success, False on failure. Failures don't raise —
        the caller retries the row individually via the single-row path.

        Verdict validation: schema enforcement at the LLM boundary already
        guarantees the shape, but we defensively check verdict + rationale
        presence and log any surprises rather than crashing.
        """
        row_key_str = self._build_row_key(scope, row)

        verdict   = verdict_dict.get("verdict")
        rationale = verdict_dict.get("rationale", "")
        refs_raw  = verdict_dict.get("references", []) or []

        if not verdict:
            log.warning(
                "Batch verdict for row %s (question %s) missing verdict field",
                row_key_str, question_id,
            )
            if job_id:
                await self.job_service.increment_progress(job_id, failed=1)
            return False

        # Normalize references — frontend wants snake_case in storage,
        # but the schema emits camelCase (entityType/entityId).
        refs = [
            {
                "entity_type": r.get("entityType") or r.get("entity_type"),
                "entity_id":   r.get("entityId")   or r.get("entity_id"),
            }
            for r in refs_raw
            if r.get("entityType") or r.get("entity_type")
        ]

        # Whole_document rows carry content_hash. per_row rows don't —
        # staleness uses snapshot-field comparison for per_row.
        content_hash = row.get("content_hash") if scope == "whole_document" else None

        try:
            await self.result_service.upsert_result(
                review_id=review_id,
                criterion_id=criterion_id,
                question_id=question_id,
                row_key=row_key_str,
                verdict=verdict,
                rationale=rationale,
                references=refs,
                snapshot=row.get("snapshot", {}) or {},
                document_updated_at=document_updated_at if scope == "whole_document" else None,
                content_hash=content_hash,
                evaluated_by=evaluated_by_label,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                latency_ms=latency_ms,
                analysis_type=analysis_type,
                analysis_id=analysis_id,
            )
            return True
        except Exception:
            log.exception(
                "Row %s for question %s: persist failed for batched verdict",
                row_key_str, question_id,
            )
            if job_id:
                await self.job_service.increment_progress(job_id, failed=1)
            return False

    # ── Per-row execution (unchanged from Stage 1) ───────────────────────────

    async def _evaluate_one_row(
        self,
        *,
        sem:                 asyncio.Semaphore,
        llm:                 LLMClient,
        review_id:           str,
        criterion_id:        str,
        question_id:         str,
        question_text:       str,
        scope:               str,
        builder:             Any,
        row:                 Dict[str, Any],
        document_updated_at: Optional[Any],
        evaluated_by_label:  str,
        job_id:              Optional[str],
        judgement_criteria:  Optional[List[str]] = None,
        analysis_type:       Optional[str] = None,
        analysis_id:         Optional[str] = None,
    ) -> bool:
        """
        Evaluate one row. Returns True on success, False on failure.
        Persists the result on success. Errors are logged and counted
        but never raised (a single row failure shouldn't abort the
        whole question).

        Builder may be None for deterministic-only scopes (see class
        docstring). The deterministic fast path runs first; if it
        declines AND builder is None, the row fails with a clear
        configuration-error log.

        Preserved verbatim as both the pre-Stage-2 evaluation path AND
        the fallback for partial batch failures in _evaluate_row_batch.
        Do not restructure without updating both call sites.
        """
        async with sem:
            row_key_str = self._build_row_key(scope, row)

            # ── Deterministic fast path ─────────────────────────────────────
            # Some questions are pure table or presence checks rather than
            # LLM judgments. Compute the verdict in Python and skip the
            # LLM entirely. Saves output tokens, eliminates LLM hallucination
            # on numeric/lookup comparisons, faster (no round-trip), auditable
            # (rationale cites the exact rule applied).
            #
            # HARA deterministic questions: C-3.1, C-4.1, C-4.3
            #     — ISO 26262-3 Table 4 ASIL consistency and presence checks
            # FMEA deterministic questions: F-1.2, F-2.1, F-2.4, F-3.3, F-3.5
            #     — RPN/action_priority, per-component failure modes,
            #       rationale presence
            #
            # We try HARA first, then FMEA. Question-ID prefixes (C-* vs F-*)
            # are disjoint so the two checks never both match.
            deterministic = try_deterministic_verdict(question_id, scope, row)
            if deterministic is None:
                deterministic = try_fmea_deterministic_verdict(question_id, scope, row)

            if deterministic is not None:
                verdict, rationale, refs = deterministic
                # Identify the source so the UI can show which rule fired.
                # Audit reports use this to separate deterministic vs LLM-judged rows.
                if question_id.startswith("F-"):
                    evaluator_label = "deterministic:fmea-builtin"
                else:
                    evaluator_label = "deterministic:iso26262-table-4"

                try:
                    await self.result_service.upsert_result(
                        review_id=review_id,
                        criterion_id=criterion_id,
                        question_id=question_id,
                        row_key=row_key_str,
                        verdict=verdict,
                        rationale=rationale,
                        references=refs,
                        snapshot=row.get("snapshot", {}) or {},
                        # No deterministic FMEA/HARA question is whole_document scope,
                        # so document_updated_at and content_hash are always None here.
                        document_updated_at=None,
                        content_hash=None,
                        # Audit label identifies the deterministic rule that fired,
                        # NOT the LLM model (no LLM was called on this path).
                        evaluated_by=evaluator_label,
                        # No LLM call = zero tokens, zero latency.
                        tokens_in=0,
                        tokens_out=0,
                        latency_ms=0,
                        # Option C: denormalized pointers so recompute_for_analysis
                        # can find this doc via the (analysis_type, analysis_id) index.
                        analysis_type=analysis_type,
                        analysis_id=analysis_id,
                    )
                    return True
                except Exception:
                    log.exception(
                        "Row %s for deterministic question %s: persist failed",
                        row_key_str, question_id,
                    )
                    if job_id:
                        await self.job_service.increment_progress(job_id, failed=1)
                    return False

            # ── LLM path ────────────────────────────────────────────────────
            # Builder may be None if the (analysis_type, scope) pair has no
            # registered LLM builder. That's only valid if every row was
            # handled by the deterministic fast path above. If we reach here
            # with builder=None, the question is misconfigured — either
            # register an LLM builder for this scope OR add the question to
            # the deterministic registry.
            if builder is None:
                log.error(
                    "Row %s for question %s: no LLM builder registered for "
                    "analysis_type/scope, and deterministic fast path declined "
                    "this row. Configuration error — either register an LLM "
                    "builder or add %s to the deterministic registry.",
                    row_key_str, question_id, question_id,
                )
                if job_id:
                    await self.job_service.increment_progress(job_id, failed=1)
                return False

            try:
                user_prompt = builder(
                    question_id=question_id,
                    question_text=question_text,
                    row=row,
                    judgement_criteria=judgement_criteria,
                )

                response = await llm.complete(
                    messages=[
                        LLMMessage(role="system", content=SYSTEM_PROMPT),
                        LLMMessage(role="user",   content=user_prompt),
                    ],
                    max_tokens=MAX_TOKENS,
                    temperature=0.0,
                    response_schema=VERDICT_SCHEMA,
                )

                if response.parsed_json is None:
                    log.warning(
                        "Row %s for question %s: LLM returned no structured output",
                        row_key_str, question_id,
                    )
                    if job_id:
                        await self.job_service.increment_progress(job_id, failed=1)
                    return False

                verdict    = response.parsed_json.get("verdict")
                rationale  = response.parsed_json.get("rationale", "")
                refs_raw   = response.parsed_json.get("references", []) or []

                # Normalize references — frontend wants snake_case in storage,
                # but the schema emits camelCase (entityType/entityId).
                refs = [
                    {
                        "entity_type": r.get("entityType") or r.get("entity_type"),
                        "entity_id":   r.get("entityId")   or r.get("entity_id"),
                    }
                    for r in refs_raw
                    if r.get("entityType") or r.get("entity_type")
                ]

                # Whole_document rows carry content_hash on the row dict
                # (set by load_whole_document_row). For other scopes the
                # hash is None — staleness uses snapshot-field comparison.
                content_hash = row.get("content_hash") if scope == "whole_document" else None

                await self.result_service.upsert_result(
                    review_id=review_id,
                    criterion_id=criterion_id,
                    question_id=question_id,
                    row_key=row_key_str,
                    verdict=verdict,
                    rationale=rationale,
                    references=refs,
                    snapshot=row.get("snapshot", {}) or {},
                    document_updated_at=document_updated_at if scope == "whole_document" else None,
                    content_hash=content_hash,
                    evaluated_by=evaluated_by_label,
                    tokens_in=response.tokens_in,
                    tokens_out=response.tokens_out,
                    latency_ms=response.latency_ms,
                    # Option C: denormalized pointers (same as deterministic path)
                    analysis_type=analysis_type,
                    analysis_id=analysis_id,
                )
                return True

            except LLMError as e:
                log.warning(
                    "Row %s for question %s: LLM error: %s",
                    row_key_str, question_id, e,
                )
                if job_id:
                    await self.job_service.increment_progress(job_id, failed=1)
                return False
            except Exception:
                log.exception(
                    "Row %s for question %s: unexpected error",
                    row_key_str, question_id,
                )
                if job_id:
                    await self.job_service.increment_progress(job_id, failed=1)
                return False

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _build_row_key(scope: str, row: Dict[str, Any]) -> str:
        """Build the canonical row_key string for a loaded row."""
        if scope == "per_hazard":
            return rowkey.hazard_key(row["row_key_id"])
        if scope == "per_scenario":
            return rowkey.scenario_key(row["row_key_id"])
        if scope == "per_risk_assessment":
            return rowkey.assessment_key(row["row_key_id_a"], row["row_key_id_b"])
        if scope == "per_safety_goal":
            return rowkey.safety_goal_key(row["row_key_id"])
        # FMEA scopes
        if scope == "per_row":
            return rowkey.per_row_key(row["row_key_id"])
        if scope == "per_component":
            return rowkey.component_key(row["row_key_id"])
        if scope == "whole_document":
            return rowkey.whole_document_key()
        raise ValueError(f"Cannot build row_key for unknown scope: {scope!r}")

    @staticmethod
    async def _load_rows_for_scope(
        loader,                              # HaraDataLoader | FmeaDataLoader
        scope:  str,
    ) -> Tuple[List[Dict[str, Any]], Optional[Any]]:
        """
        Load the row list for one scope. For `whole_document` we wrap the
        single row in a list and return the analysis's updated_at as the
        document_updated_at snapshot value.

        Each loader implements only the scope methods relevant to its
        analysis type. HARA loader exposes hazard/scenario/assessment/
        safety_goal/whole_document. FMEA loader exposes
        row/component/whole_document. Calling a missing method for a scope
        the loader doesn't support raises AttributeError, which surfaces
        as HTTP 500 — correct, since trying to evaluate a per_hazard
        question on an FMEA review is a configuration error.
        """
        # HARA scopes
        if scope == "per_hazard":
            return await loader.load_per_hazard_rows(), None
        if scope == "per_scenario":
            return await loader.load_per_scenario_rows(), None
        if scope == "per_risk_assessment":
            return await loader.load_per_risk_assessment_rows(), None
        if scope == "per_safety_goal":
            return await loader.load_per_safety_goal_rows(), None
        # FMEA scopes
        if scope == "per_row":
            return await loader.load_per_row_rows(), None
        if scope == "per_component":
            return await loader.load_per_component_rows(), None
        # Cross-analysis
        if scope == "whole_document":
            row = await loader.load_whole_document_row()
            return [row], row.get("hara_updated_at") or row.get("document_updated_at")
        raise ValueError(f"Unknown scope: {scope!r}")

    # ── Review lookup helpers ────────────────────────────────────────────────

    async def _lookup_review(self, review_id: str) -> dict:
        if not ObjectId.is_valid(review_id):
            raise HTTPException(status_code=400, detail="Invalid review id")
        review = await self.db["verification_reviews"].find_one({"_id": ObjectId(review_id)})
        if not review:
            raise HTTPException(status_code=404, detail="Verification review not found")
        return review

    async def _lookup_question(
        self,
        review_id:   str,
        question_id: str,
    ) -> Tuple[dict, dict, dict]:
        """Returns (review_doc, criterion_doc, question_doc)."""
        review = await self._lookup_review(review_id)
        for c in review.get("criteria", []):
            for q in c.get("questions", []):
                if q.get("question_id") == question_id:
                    return review, c, q
        raise HTTPException(
            status_code=404,
            detail=f"Question {question_id} not found in review {review_id}",
        )