# app/evaluator/prompts/__init__.py

"""
Prompt builders dispatched by (analysis_type, scope).

Each registered builder takes the standard kwargs (question_id,
question_text, row, judgement_criteria) and returns the user-prompt
string. The BUILDERS dict maps (analysis_type, scope) → builder.

Why (analysis_type, scope) and not just scope:
    Some scopes are shared by multiple analysis types — `whole_document`
    is one of them (HARA uses it, FMEA uses it, and the evaluation
    context for each is completely different). Keying on scope alone
    would force one whole_document builder to know about both HARA and
    FMEA payload shapes, mixing concerns. Keying on (analysis_type,
    scope) keeps each analysis's prompts in its own module.

Currently registered:
    ("hara", "per_hazard")
    ("hara", "per_scenario")
    ("hara", "per_risk_assessment")
    ("hara", "per_safety_goal")
    ("hara", "whole_document")
    ("fmea", "whole_document")
    ("fmea", "per_row")

Batched builders (Stage 2)
--------------------------
BATCH_BUILDERS is a parallel registry for scopes where the evaluator
can send N rows in ONE LLM call and get back N verdicts, amortizing the
fixed prompt overhead (system prompt, question text, criteria, rubric)
across many rows.

Batched builders take a DIFFERENT signature — a list of rows instead of
a single row — so they cannot be registered in BUILDERS. The service
layer dispatches to the batch path only when:
    - The scope has a batch builder registered here, AND
    - The question has a non-None single-row builder in BUILDERS
      (deterministic-only questions are not batched — they never touch
      the LLM), AND
    - EVAL_BATCH_SIZE env var is > 1

If any of those is false, the service falls back to the single-row
BUILDERS path unchanged.

The single-row builder in BUILDERS is preserved for two reasons:
    1. It remains active when EVAL_BATCH_SIZE == 1 (rollback path).
    2. It's the fallback for partial batch failures — when a batch call
       returns fewer verdicts than rows sent, the missing rows retry
       individually through the single-row path.

Currently registered batched builders:
    ("fmea", "per_row")
"""

from typing import Any, Callable, Dict, Tuple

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


# ── Single-row builders (unchanged) ──────────────────────────────────────────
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


# ── Batched builders (Stage 2) ────────────────────────────────────────────────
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
#     fixed-overhead amortization gain is minimal. Can be added later if
#     HARA reviews grow large enough to justify it.
#   - whole_document is not batched — it's already one call per question.
BATCH_BUILDERS: Dict[Tuple[str, str], Callable[..., str]] = {
    ("fmea", "per_row"): fmea_per_row_batch_builder,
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


def get_batch_builder(analysis_type: str, scope: str) -> Callable[..., str] | None:
    """
    Look up the batched prompt builder for (analysis_type, scope).

    Returns None if no batched builder is registered — this is a normal
    outcome for scopes that don't support batching (whole_document, HARA
    scopes today). Callers should fall back to the single-row builder
    via get_builder() when None is returned.

    Unlike get_builder(), this does NOT raise on miss. Batching is
    opt-in per (analysis_type, scope), and "no batch builder registered"
    is a valid configuration, not a bug.
    """
    return BATCH_BUILDERS.get((analysis_type, scope))


__all__ = [
    "BUILDERS",
    "BATCH_BUILDERS",
    "SYSTEM_PROMPT",
    "get_builder",
    "get_batch_builder",
]