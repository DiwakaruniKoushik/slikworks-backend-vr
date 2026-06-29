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
    ("fmea", "per_row")          — chunk D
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

def get_builder(analysis_type: str, scope: str) -> Callable[..., str]:
    """
    Look up the prompt builder for (analysis_type, scope).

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


__all__ = ["BUILDERS", "SYSTEM_PROMPT", "get_builder"]