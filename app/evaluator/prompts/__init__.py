# app/evaluator/prompts/__init__.py

"""
Prompt builders dispatched by (analysis_type, scope).

Three parallel registries exist:

  BUILDERS
    One builder per (analysis_type, scope). Evaluates ONE row against ONE
    question. Always used when EVAL_BATCH_SIZE=1 AND EVAL_QUESTION_BATCH=0
    (default). Also used as the fallback path when either batching mode
    fails partially.

  BATCH_BUILDERS   (Stage 2 — row-batching, currently parked)
    One builder per (analysis_type, scope). Evaluates N rows against ONE
    question in a single call. Activated by EVAL_BATCH_SIZE > 1.
    Currently parked because our provider (StreamLake via OpenRouter) is
    too slow to sustain the higher per-call output token count — batches
    time out. See docs on Stage 2 for context.

  MULTI_QUESTION_BUILDERS   (Stage 3 — question-batching)
    One builder per analysis_type (no scope in the key — question-batching
    only applies to per_row today). Evaluates ONE row against N questions
    in a single call. Activated by EVAL_QUESTION_BATCH=1. Amortizes the
    expensive row context across multiple questions.

Why (analysis_type, scope) and not just scope for BUILDERS/BATCH_BUILDERS:
    Some scopes are shared by multiple analysis types — `whole_document`
    is one of them (HARA uses it, FMEA uses it, and the evaluation
    context for each is completely different). Keying on scope alone
    would force one whole_document builder to know about both HARA and
    FMEA payload shapes, mixing concerns.

Why (analysis_type,) alone for MULTI_QUESTION_BUILDERS:
    Question-batching is only meaningful when multiple LLM questions
    share the same scope AND the same row grain. That's only true for
    per_row today. If HARA gets a similar treatment later (e.g.
    per_risk_assessment × 4 LLM questions), the key would become
    (analysis_type, scope), matching the other two registries. Kept
    simpler for now — YAGNI.

Currently registered:

  BUILDERS:
    ("hara", "per_hazard")
    ("hara", "per_scenario")
    ("hara", "per_risk_assessment")
    ("hara", "per_safety_goal")
    ("hara", "whole_document")
    ("fmea", "whole_document")
    ("fmea", "per_row")

  BATCH_BUILDERS:
    ("fmea", "per_row")

  MULTI_QUESTION_BUILDERS:
    "fmea"  → covers F-1.3, F-2.2, F-3.2 (see MULTI_QUESTION_IDS_BY_ANALYSIS)

Dispatch precedence (see service.py):
    1. If EVAL_QUESTION_BATCH=1 AND the question is in MULTI_QUESTION_IDS
       for this analysis_type → multi-question path.
    2. Else if EVAL_BATCH_SIZE>1 AND the scope has a batched builder AND
       the question has a single-row builder → row-batching path.
    3. Else → single-row BUILDERS path.

If both env flags are set (EVAL_QUESTION_BATCH=1 AND EVAL_BATCH_SIZE>1),
question-batching wins. The service layer emits a warning at startup so
the misconfiguration is visible.

The single-row builder in BUILDERS is preserved for four reasons:
    1. It remains active when both batching modes are off (rollback path).
    2. It is the fallback for partial row-batching failures.
    3. It is the fallback for partial multi-question failures.
    4. It handles per_row LLM questions NOT in the multi-question set
       (e.g. F-3.1, which is excluded from multi-question because of its
       fmea_type guard).
"""

from typing import Any, Callable, Dict, List, Optional, Tuple

from app.evaluator.prompts.base import SYSTEM_PROMPT
from app.evaluator.prompts.hara import (
    per_hazard,
    per_scenario,
    per_risk_assessment,
    per_safety_goal,
    whole_document as hara_whole_document,
)
from app.evaluator.prompts.fmea import (
    whole_document as fmea_whole_document,
    per_row        as fmea_per_row,
)
from app.evaluator.prompts.fmea.per_row_batch import (
    build_batch_user_prompt as fmea_per_row_batch_builder,
)
from app.evaluator.prompts.fmea.per_row_multi_question import (
    build_multi_question_user_prompt as fmea_per_row_multi_question_builder,
    MULTI_QUESTION_IDS as _FMEA_MULTI_QUESTION_IDS,
)


# ── Single-row builders ──────────────────────────────────────────────────────
#
# (analysis_type, scope) → builder callable
#
# Notes on registry coverage:
#   - HARA registers all four per-entity scopes plus whole_document.
#   - FMEA registers whole_document and per_row. per_component is NOT
#     registered because F-2.1 (the only per_component question) is
#     deterministic; it never reaches the LLM dispatch.
#   - manual_only scope is never registered — the evaluator skips
#     manual_only questions before reaching get_builder.
BUILDERS: Dict[Tuple[str, str], Callable[..., str]] = {
    ("hara", "per_hazard"):          per_hazard.build_user_prompt,
    ("hara", "per_scenario"):        per_scenario.build_user_prompt,
    ("hara", "per_risk_assessment"): per_risk_assessment.build_user_prompt,
    ("hara", "per_safety_goal"):     per_safety_goal.build_user_prompt,
    ("hara", "whole_document"):      hara_whole_document.build_user_prompt,
    ("fmea", "whole_document"):      fmea_whole_document.build_user_prompt,
    ("fmea", "per_row"):             fmea_per_row.build_user_prompt,
}


# ── Batched builders (Stage 2 row-batching) ──────────────────────────────────
#
# (analysis_type, scope) → batched builder callable.
#
# Batched builders take a `rows` list (List[Dict[str, Any]]) instead of the
# single-row `row` dict, and return a prompt asking for an array of verdicts
# under a `verdicts` key. See verdict_schema.BATCH_VERDICT_SCHEMA for the
# response shape.
#
# Registry coverage:
#   - ("fmea", "per_row"): batches F-1.3, F-2.2, F-3.1, F-3.2 across rows.
#     Batching does NOT apply to F-1.2, F-2.4, F-3.3, F-3.5 (deterministic —
#     no LLM call to batch) or F-2.1 (per_component, also deterministic).
#   - HARA scopes are NOT batched currently. HARA row counts per scope tend
#     to be small (a handful of hazards / scenarios / safety goals), so the
#     fixed-overhead amortization gain is minimal.
#   - whole_document is not batched — it's already one call per question.
BATCH_BUILDERS: Dict[Tuple[str, str], Callable[..., str]] = {
    ("fmea", "per_row"): fmea_per_row_batch_builder,
}


# ── Multi-question builders (Stage 3 question-batching) ──────────────────────
#
# analysis_type → multi-question builder callable.
#
# Multi-question builders take a single `row` dict AND a `questions` list,
# and return a prompt asking for an array of verdicts under a `verdicts`
# key. Each verdict carries a `question_id` field. See
# verdict_schema.MULTI_QUESTION_VERDICT_SCHEMA for the response shape.
#
# Key shape note:
#   The other two registries are keyed by (analysis_type, scope) because
#   they support multiple scopes. Multi-question batching only applies to
#   per_row today, so we key on analysis_type alone. If a second scope is
#   ever added (e.g. HARA per_risk_assessment × 4 LLM questions), the key
#   would become (analysis_type, scope) to match.
#
# Registry coverage:
#   - "fmea": batches F-1.3, F-2.2, F-3.2 for a single row per call.
#     F-3.1 is EXCLUDED — see per_row_multi_question.py module docstring
#     for reasoning (fmea_type guard doesn't fit cleanly in a batched
#     prompt).
#   - HARA is not multi-question batched today.
MULTI_QUESTION_BUILDERS: Dict[str, Callable[..., str]] = {
    "fmea": fmea_per_row_multi_question_builder,
}


# ── Per-analysis question ID lists for multi-question batching ───────────────
#
# analysis_type → list of question IDs that get grouped into the
# multi-question batch. Question IDs NOT in this list stay on the
# single-row BUILDERS path even when EVAL_QUESTION_BATCH=1.
#
# For FMEA: F-1.3, F-2.2, F-3.2 (imported from per_row_multi_question.py
# as the single source of truth for the FMEA multi-question set).
# F-3.1 is intentionally not in the list — see that module's docstring.

MULTI_QUESTION_IDS_BY_ANALYSIS: Dict[str, List[str]] = {
    "fmea": list(_FMEA_MULTI_QUESTION_IDS),
}


# ── Lookup helpers ────────────────────────────────────────────────────────────

def get_builder(analysis_type: str, scope: str) -> Callable[..., str]:
    """
    Look up the single-row prompt builder for (analysis_type, scope).

    Raises KeyError with a helpful message if no builder is registered.
    Service-level callers should catch this and convert to HTTP 500
    since a missing builder is a configuration error, not a user error.
    """
    key = (analysis_type, scope)
    if key not in BUILDERS:
        raise KeyError(
            f"No prompt builder for analysis_type={analysis_type!r}, scope={scope!r}. "
            f"Registered: {sorted(BUILDERS.keys())}"
        )
    return BUILDERS[key]


def get_batch_builder(analysis_type: str, scope: str) -> Optional[Callable[..., str]]:
    """
    Look up the batched (row-batching) prompt builder for (analysis_type,
    scope).

    Returns None if no batched builder is registered — this is a normal
    outcome for scopes that don't support batching (whole_document, HARA
    scopes today). Callers should fall back to the single-row builder
    via get_builder() when None is returned.

    Unlike get_builder(), this does NOT raise on miss. Batching is
    opt-in per (analysis_type, scope), and "no batch builder registered"
    is a valid configuration, not a bug.
    """
    return BATCH_BUILDERS.get((analysis_type, scope))


def get_multi_question_builder(analysis_type: str) -> Optional[Callable[..., str]]:
    """
    Look up the multi-question (question-batching) prompt builder for an
    analysis type.

    Returns None if no multi-question builder is registered — this is a
    normal outcome for analysis types that don't support question-
    batching (HARA today). Callers should fall back to the single-row
    BUILDERS path when None is returned.

    Unlike get_builder(), this does NOT raise on miss. Question-batching
    is opt-in per analysis_type, and "no multi-question builder
    registered" is a valid configuration.
    """
    return MULTI_QUESTION_BUILDERS.get(analysis_type)


def get_multi_question_ids(analysis_type: str) -> List[str]:
    """
    Return the list of question IDs that participate in multi-question
    batching for a given analysis_type.

    Returns an empty list if the analysis_type has no multi-question
    grouping — safe to use as a membership check.

    Used by the orchestrator to decide which per_row LLM questions get
    grouped for a row and which stay on the single-row path. See
    MULTI_QUESTION_IDS_BY_ANALYSIS for the current coverage.
    """
    return list(MULTI_QUESTION_IDS_BY_ANALYSIS.get(analysis_type, []))


__all__ = [
    "BUILDERS",
    "BATCH_BUILDERS",
    "MULTI_QUESTION_BUILDERS",
    "MULTI_QUESTION_IDS_BY_ANALYSIS",
    "SYSTEM_PROMPT",
    "get_builder",
    "get_batch_builder",
    "get_multi_question_builder",
    "get_multi_question_ids",
]