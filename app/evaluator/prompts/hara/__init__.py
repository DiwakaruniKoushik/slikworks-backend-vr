# app/evaluator/prompts/hara/__init__.py

"""
HARA-scope prompt builders.

Each module here owns one scope (per_hazard, per_scenario, etc.) and
exports a `build_user_prompt` callable with the standard signature:

    build_user_prompt(
        *,
        question_id:        str,
        question_text:      str,
        row:                Dict[str, Any],
        judgement_criteria: Optional[List[str]] = None,
    ) -> str

The top-level prompts/__init__.py registers these under
(analysis_type="hara", scope=<scope>) in the BUILDERS dispatch (chunk 3b).
For now (chunk 3a) the top-level prompts/__init__.py still uses the
flat scope-keyed dispatch, importing builders from this folder.
"""

from . import (
    per_hazard,
    per_scenario,
    per_risk_assessment,
    per_safety_goal,
    whole_document,
)

__all__ = [
    "per_hazard",
    "per_scenario",
    "per_risk_assessment",
    "per_safety_goal",
    "whole_document",
]