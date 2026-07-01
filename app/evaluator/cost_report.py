# app/evaluator/cost_report.py

"""
Cost report formatter.

Reads the review's persisted `token_stats` rollup (populated by
TokenTracker.record_call) plus the per-verdict docs in
`verification_question_results`, and produces a human-readable ASCII
report of the review's LLM cost + latency.

Called from:
  - EvaluatorService.evaluate_review_bulk on completion (success or
    partial failure — a `finally` block ensures the report prints
    regardless of how the eval finished).
  - GET /reviews/{review_id}/cost-report endpoint (on-demand for any
    review at any time).

The report is emitted TWICE:
  1. Via log.info() with each report line as a separate log call —
     matches the VR_CALL streaming log style; picked up by log
     aggregation.
  2. Via print() to stdout — bypasses the logging framework so the
     report is always visible even if log level is filtered.

Both destinations show the same text.

by_question shape handling
--------------------------
The `token_stats.by_question` subdoc may be in one of two shapes:

  NEW (post-bugfix):
    Flat keys with '_' substituted for '.' on write:
      { "F-1_3": { calls, tokens_in, ... } }
    See token_tracker._encode_qid_for_storage.

  LEGACY (pre-bugfix):
    Nested by MongoDB dot-parsing of the raw question_id:
      { "F-1": { "3": { calls, tokens_in, ... } } }
    Written by earlier versions of token_tracker before the '.'
    substitution was added.

Both are supported on read so pre-bugfix reviews stay readable without
a migration; post-bugfix reviews render normally. The transform inverts
the storage encoding for display: users see "F-1.3" in reports.

Design note — per-row breakdown
-------------------------------
The report includes a per-row breakdown (one line per row_key)
sorted by total tokens_out descending, so the most-expensive row
appears first. For a 44-row FMEA this is 44 lines; for a 400-row
review it would be 400 lines. If that becomes noisy, add a
top-N filter — for now, "everything" per the caller's request.

Row identity in the breakdown is pulled from the snapshot dict
(componentName + failureMode for FMEA per_row; hazard IDs for HARA
scopes). If the snapshot is empty (whole_document rows) the row_key
itself is shown.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from bson import ObjectId
from motor.motor_asyncio import AsyncIOMotorDatabase


log = logging.getLogger(__name__)


REVIEWS_COLLECTION = "verification_reviews"
RESULTS_COLLECTION = "verification_question_results"


# ── Public entrypoints ───────────────────────────────────────────────────────

async def build_cost_report(
    db:        AsyncIOMotorDatabase,
    review_id: str,
) -> str:
    """
    Build the full formatted cost report for one review. Returns the
    complete report as a single string (multi-line).

    Empty string if the review has no token_stats subdoc yet (i.e. no
    calls have been recorded for it).
    """
    if not ObjectId.is_valid(review_id):
        return f"[cost-report] invalid review_id: {review_id}"

    review = await db[REVIEWS_COLLECTION].find_one(
        {"_id": ObjectId(review_id)},
        projection={
            "name":           1,
            "analysis_type":  1,
            "analysis_id":    1,
            "token_stats":    1,
        },
    )
    if not review:
        return f"[cost-report] review not found: {review_id}"

    stats = review.get("token_stats") or {}
    review_name   = review.get("name") or "(unnamed)"
    analysis_type = review.get("analysis_type") or "?"

    if not stats or not stats.get("total_calls"):
        # No calls recorded yet.
        return _render_empty(review_id, review_name, analysis_type)

    # Per-row data from the results collection (not in token_stats).
    per_row_data = await _load_per_row_costs(db, review_id)

    return _render(
        review_id     = review_id,
        review_name   = review_name,
        analysis_type = analysis_type,
        stats         = stats,
        per_row_data  = per_row_data,
    )


async def print_and_log_cost_report(
    db:        AsyncIOMotorDatabase,
    review_id: str,
) -> None:
    """
    Emit the cost report to BOTH the logging framework AND stdout.

    Every line of the report is emitted as a separate log.info() call
    so aggregators (Railway, Papertrail, etc.) capture each line
    cleanly and the report doesn't get truncated by any single-message
    length caps. The same text is then printed to stdout in one block
    so terminals see it as a coherent report.

    Never raises. If Mongo is unavailable or the report can't be built,
    an error is logged and the caller continues.
    """
    try:
        report = await build_cost_report(db, review_id)
    except Exception:
        log.exception("Cost report generation failed for review %s", review_id)
        return

    # Logging framework — one log call per line for clean aggregation.
    for line in report.split("\n"):
        log.info(line)

    # Stdout — one big block so a human running the backend sees it
    # as a formatted report even if their log level filters INFO.
    print(report, flush=True)


# ── Rendering ────────────────────────────────────────────────────────────────

_WIDTH = 78  # ASCII table width; wide enough for numbers, fits standard terminals.


def _render_empty(review_id: str, review_name: str, analysis_type: str) -> str:
    return (
        "\n"
        f"{'═' * _WIDTH}\n"
        f"COST REPORT — {review_name}\n"
        f"review_id={review_id}  analysis_type={analysis_type}\n"
        f"{'═' * _WIDTH}\n"
        "No LLM calls recorded yet for this review.\n"
        f"{'═' * _WIDTH}\n"
    )


def _render(
    *,
    review_id:     str,
    review_name:   str,
    analysis_type: str,
    stats:         Dict[str, Any],
    per_row_data:  List[Dict[str, Any]],
) -> str:
    parts: List[str] = []

    # ── Header ──────────────────────────────────────────────────────────────
    parts.append("")
    parts.append("═" * _WIDTH)
    parts.append(f"COST REPORT — {review_name}")
    parts.append(f"review_id={review_id}  analysis_type={analysis_type}")
    parts.append("═" * _WIDTH)

    # ── Totals ──────────────────────────────────────────────────────────────
    total_calls  = int(stats.get("total_calls", 0) or 0)
    total_in     = int(stats.get("total_tokens_in", 0) or 0)
    total_out    = int(stats.get("total_tokens_out", 0) or 0)
    total_lat_ms = int(stats.get("total_llm_latency_ms", 0) or 0)

    parts.append("TOTALS")
    parts.append("-" * _WIDTH)
    parts.append(f"  calls                : {total_calls}")
    parts.append(f"  tokens in            : {total_in:,}")
    parts.append(f"  tokens out           : {total_out:,}")
    parts.append(f"  llm latency (total)  : {_fmt_ms(total_lat_ms)}")
    if total_calls > 0:
        avg_lat = total_lat_ms // total_calls
        parts.append(f"  llm latency (avg/call): {_fmt_ms(avg_lat)}")
        parts.append(f"  avg tokens_in/call   : {total_in // total_calls}")
        parts.append(f"  avg tokens_out/call  : {total_out // total_calls}")
    parts.append("")

    # ── By call type ────────────────────────────────────────────────────────
    by_call_type = stats.get("by_call_type") or {}
    if by_call_type:
        parts.append("BY CALL TYPE")
        parts.append("-" * _WIDTH)
        parts.append(_fmt_header(
            ["call_type", "calls", "tok_in", "tok_out", "lat_ms_total", "lat_ms_avg"]
        ))
        # Sort by tokens_out desc so most-expensive path first
        sorted_types = sorted(
            by_call_type.items(),
            key=lambda kv: -int((kv[1] or {}).get("tokens_out", 0) or 0),
        )
        for ctype, sub in sorted_types:
            sub = sub or {}
            calls_n = int(sub.get("calls", 0) or 0)
            tin     = int(sub.get("tokens_in", 0) or 0)
            tout    = int(sub.get("tokens_out", 0) or 0)
            lat     = int(sub.get("latency_ms", 0) or 0)
            avg_lat = (lat // calls_n) if calls_n else 0
            parts.append(_fmt_row(
                [ctype, calls_n, tin, tout, lat, avg_lat]
            ))
        parts.append("")

    # ── By question ─────────────────────────────────────────────────────────
    by_question = stats.get("by_question") or {}
    if by_question:
        parts.append("BY QUESTION")
        parts.append("-" * _WIDTH)
        parts.append(_fmt_header(
            ["question_id", "calls", "tok_in", "tok_out", "lat_ms_total", "lat_ms_avg"]
        ))

        # Flatten by_question into a single {display_qid: accumulator} dict.
        # Handles both storage shapes — see module docstring for details.
        flat = _flatten_by_question(by_question)

        for qid in sorted(flat.keys(), key=_qid_sort_key):
            sub = flat[qid] or {}
            calls_n = int(sub.get("calls", 0) or 0)
            tin     = int(sub.get("tokens_in", 0) or 0)
            tout    = int(sub.get("tokens_out", 0) or 0)
            lat     = int(sub.get("latency_ms", 0) or 0)
            avg_lat = (lat // calls_n) if calls_n else 0
            parts.append(_fmt_row(
                [qid, calls_n, tin, tout, lat, avg_lat]
            ))
        parts.append("")

    # ── Anomalies ───────────────────────────────────────────────────────────
    anomalies = _collect_anomalies(by_call_type)
    if anomalies:
        parts.append("ANOMALIES")
        parts.append("-" * _WIDTH)
        for a in anomalies:
            parts.append(f"  ⚠ {a}")
        parts.append("")

    # ── Per row breakdown ───────────────────────────────────────────────────
    if per_row_data:
        parts.append(f"BY ROW (sorted by tokens_out desc, {len(per_row_data)} rows)")
        parts.append("-" * _WIDTH)
        parts.append(_fmt_header(
            ["row_identity", "verdicts", "tok_in", "tok_out", "lat_ms"],
            widths=[36, 10, 10, 10, 10],
        ))
        for row in per_row_data:
            identity = row["identity"]
            if len(identity) > 34:
                identity = identity[:33] + "…"
            parts.append(_fmt_row(
                [identity, row["verdicts"], row["tokens_in"], row["tokens_out"], row["latency_ms"]],
                widths=[36, 10, 10, 10, 10],
            ))
        parts.append("")

    parts.append("═" * _WIDTH)

    return "\n".join(parts)


# ── by_question shape normalization ──────────────────────────────────────────

def _flatten_by_question(by_question: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """
    Normalize the by_question subdoc into a flat {display_qid: accumulator}
    dict. Handles both storage shapes:

      NEW (post-bugfix): flat keys with '_' substituted for '.':
        { "F-1_3": {calls, tokens_in, ...} }
        → returns { "F-1.3": {calls, tokens_in, ...} }

      LEGACY (pre-bugfix): nested by MongoDB dot-parsing:
        { "F-1": { "3": {calls, tokens_in, ...} } }
        → returns { "F-1.3": {calls, tokens_in, ...} }

    Detection: presence of accumulator keys ("calls", "tokens_in",
    "tokens_out") directly under the top-level key means NEW shape.
    Absence + a sub-dict means LEGACY shape.
    """
    flat: Dict[str, Dict[str, Any]] = {}

    for k, v in by_question.items():
        if not isinstance(v, dict):
            continue

        # NEW shape detection: v looks like an accumulator dict.
        if "calls" in v or "tokens_in" in v or "tokens_out" in v:
            display_qid = k.replace("_", ".")
            flat[display_qid] = v
            continue

        # LEGACY shape: v is a sub-object whose keys are the post-dot
        # portion of the question_id.
        for subkey, subv in v.items():
            if isinstance(subv, dict):
                display_qid = f"{k}.{subkey}"
                flat[display_qid] = subv

    return flat


def _qid_sort_key(qid: str) -> tuple:
    """
    Natural sort for question IDs of the form "X-N.M" (e.g. "F-1.3").
    Ensures F-1.2 < F-1.10 < F-2.1 rather than a naive string sort.

    Falls back to string comparison if the qid doesn't match the
    expected shape.
    """
    try:
        prefix, rest = qid.split("-", 1)
        major, minor = rest.split(".", 1)
        return (prefix, int(major), int(minor))
    except (ValueError, IndexError):
        return (qid, 0, 0)


# ── Anomaly detection ────────────────────────────────────────────────────────

def _collect_anomalies(by_call_type: Dict[str, Any]) -> List[str]:
    """
    Surface any pattern that deserves a callout at the top of the report.
    Kept intentionally narrow — noise here defeats the purpose.
    """
    anomalies: List[str] = []

    # Fallback counts — any non-zero means a batched call failed
    for ct_key in ("multi_question_fallback", "row_batch_fallback"):
        sub = (by_call_type.get(ct_key) or {})
        calls_n = int(sub.get("calls", 0) or 0)
        if calls_n > 0:
            batched_kind = "multi-question" if "multi" in ct_key else "row-batch"
            anomalies.append(
                f"{calls_n} {ct_key} call(s) — a {batched_kind} batch failed and "
                f"was retried single-row. Check backend logs for the cause."
            )

    return anomalies


# ── Per-row data loader ──────────────────────────────────────────────────────

async def _load_per_row_costs(
    db:        AsyncIOMotorDatabase,
    review_id: str,
) -> List[Dict[str, Any]]:
    """
    Aggregate per-verdict cost by (row_key), pulling identity from the
    snapshot dict so the report shows human-readable row names rather
    than opaque UUIDs.

    Sorted by tokens_out desc (most-expensive first).
    """
    pipeline = [
        {"$match": {"review_id": review_id}},
        {"$group": {
            "_id":              "$row_key",
            "verdicts":         {"$sum": 1},
            "tokens_in":        {"$sum": "$tokens_in"},
            "tokens_out":       {"$sum": "$tokens_out"},
            "latency_ms":       {"$sum": "$latency_ms"},
            "sample_snapshot":  {"$first": "$snapshot"},
            "sample_qid":       {"$first": "$question_id"},
        }},
        {"$sort": {"tokens_out": -1, "_id": 1}},
    ]

    try:
        rows = await db[RESULTS_COLLECTION].aggregate(pipeline).to_list(length=None)
    except Exception:
        log.exception("Cost report per-row aggregation failed for review %s", review_id)
        return []

    formatted: List[Dict[str, Any]] = []
    for r in rows:
        formatted.append({
            "row_key":    r["_id"],
            "identity":   _row_identity(r["_id"], r.get("sample_snapshot") or {}),
            "verdicts":   int(r.get("verdicts", 0) or 0),
            "tokens_in":  int(r.get("tokens_in", 0) or 0),
            "tokens_out": int(r.get("tokens_out", 0) or 0),
            "latency_ms": int(r.get("latency_ms", 0) or 0),
        })
    return formatted


def _row_identity(row_key: str, snapshot: Dict[str, Any]) -> str:
    """
    Build a short human-readable identity for a row from its snapshot.

    Priority order:
      - FMEA per_row: componentName + failureMode
      - HARA per_risk_assessment: hazardId + operatingScenarioId
      - HARA per_hazard: hazardId
      - HARA per_safety_goal: safetyGoalId
      - whole_document: "whole_document"
      - anything else: the raw row_key
    """
    if not snapshot:
        # Detect whole_document by row_key convention (no better source
        # without a fresh lookup)
        if row_key == "whole_document" or "whole" in row_key.lower():
            return "whole_document"
        return row_key

    # FMEA per_row
    comp = snapshot.get("componentName")
    fm   = snapshot.get("failureMode")
    if comp or fm:
        return f"{comp or '?'} / {fm or '?'}"

    # HARA per_risk_assessment
    hid = snapshot.get("hazardId")
    osi = snapshot.get("operatingScenarioId")
    if hid and osi:
        return f"{hid}:{osi}"
    if hid:
        return hid

    # HARA per_safety_goal
    sgid = snapshot.get("safetyGoalId")
    if sgid:
        return sgid

    # FMEA per_component fallback
    ctype = snapshot.get("componentType")
    if comp is not None or ctype:
        return f"{comp or '?'} ({ctype or 'component'})"

    return row_key


# ── Formatting helpers ───────────────────────────────────────────────────────

_DEFAULT_WIDTHS = [24, 8, 10, 10, 14, 10]


def _fmt_header(labels: List[str], widths: Optional[List[int]] = None) -> str:
    widths = widths or _DEFAULT_WIDTHS
    padded = [str(l).ljust(w) for l, w in zip(labels, widths)]
    return "  " + "".join(padded)


def _fmt_row(values: List[Any], widths: Optional[List[int]] = None) -> str:
    widths = widths or _DEFAULT_WIDTHS
    cells: List[str] = []
    for v, w in zip(values, widths):
        if isinstance(v, int):
            cells.append(f"{v:,}".ljust(w))
        else:
            cells.append(str(v).ljust(w))
    return "  " + "".join(cells)


def _fmt_ms(ms: int) -> str:
    """Format milliseconds as N,NNN ms (Xs) or N,NNN ms (Xm Ys) for large values."""
    if ms < 1000:
        return f"{ms:,} ms"
    seconds = ms / 1000
    if seconds < 60:
        return f"{ms:,} ms ({seconds:.1f}s)"
    minutes = int(seconds // 60)
    secs    = seconds - minutes * 60
    return f"{ms:,} ms ({minutes}m {secs:.1f}s)"