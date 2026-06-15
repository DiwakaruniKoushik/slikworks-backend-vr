# app/evaluator/prompts/__init__.py

"""
Per-scope prompt builders.

Each builder exposes:
    build_user_prompt(question_id: str, question_text: str, row: dict) -> str

The `BUILDERS` dispatch dict maps scope literals to their builder function
so the orchestrator can pick the right one without an if/elif chain.

`manual_only` is NOT in the dispatch dict — by design. The orchestrator
checks for it explicitly and skips evaluation entirely. To later enable
LLM evaluation for one of the currently-manual questions, just change
its `scope` in `verification_templates/iso26262/hara.py` to a non-manual
scope value. No orchestrator change needed.
"""

from typing import Callable, Dict

from app.evaluator.prompts.base import SYSTEM_PROMPT, wrap_user_prompt

# Import each submodule by its absolute path. Using `from app.evaluator.prompts
# import per_scenario` would re-enter THIS module while it's still loading
# (Python hasn't finished binding submodules to the parent package yet),
# causing a circular ImportError. Direct submodule imports sidestep that.
from app.evaluator.prompts.per_hazard          import build_user_prompt as _per_hazard_build
from app.evaluator.prompts.per_scenario        import build_user_prompt as _per_scenario_build
from app.evaluator.prompts.per_risk_assessment import build_user_prompt as _per_risk_assessment_build
from app.evaluator.prompts.per_safety_goal     import build_user_prompt as _per_safety_goal_build
from app.evaluator.prompts.whole_document      import build_user_prompt as _whole_document_build


# Dispatch by scope literal — orchestrator picks the right builder.
# `manual_only` and any unknown scope NOT being in this dict is intentional.
BUILDERS: Dict[str, Callable] = {
    "per_hazard":          _per_hazard_build,
    "per_scenario":        _per_scenario_build,
    "per_risk_assessment": _per_risk_assessment_build,
    "per_safety_goal":     _per_safety_goal_build,
    "whole_document":      _whole_document_build,
}


__all__ = [
    "SYSTEM_PROMPT",
    "wrap_user_prompt",
    "BUILDERS",
]