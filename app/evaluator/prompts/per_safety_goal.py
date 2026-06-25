# app/evaluator/prompts/per_safety_goal.py

"""
Prompt builder for `per_safety_goal` scope.

One LLM call per UNIQUE safety_goal_id across the HARA. Covers:
    7.4.4.4 — ASILs assigned to corresponding safety goals correctly
              (highest ASIL of constituent assessments)
    7.4.4.5 — safe state specified IF the goal is achieved by
              transitioning to one

Note: safety goals are derived from risk assessments by dedup on
safety_goal_id. The `derived_from` list shows which (hazard, scenario)
pairs roll up into this safety goal — important context for the LLM
evaluating ASIL combination rules.

Per-question guidance
---------------------
7.4.4.5 specifically is conditional. Without targeted framing the LLM
fails every safety goal that doesn't list a safe_state, including
goals about preventing (where no safe state may apply). The guidance
makes that conditional explicit.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from app.evaluator.prompts.base import wrap_user_prompt


# ── Per-question evaluation focus ────────────────────────────────────────────

QUESTION_GUIDANCE: Dict[str, str] = {

    "7.4.4.4": """\
EVALUATION FOCUS for 7.4.4.4:
Per ISO 26262 7.4.4.4: when multiple hazardous events derive the same
safety goal, the combined goal MUST be assigned the HIGHEST ASIL of
its constituents.

Cross-check the safety goal's assigned ASIL against the maximum ASIL
present in the `derived_from` list:
  - Assigned ASIL = max(derived ASILs) → pass
  - Assigned ASIL > max → conditionally_pass (over-classification is
    safer but inconsistent with the rule)
  - Assigned ASIL < max → fail
""",

    "7.4.4.5": """\
EVALUATION FOCUS for 7.4.4.5:
This question is CONDITIONAL. Read carefully:

  "If a safety goal can be achieved by transitioning to, or by
   maintaining, one or more safe states, then the corresponding
   safe state(s) shall be specified."

So:
  - The safety goal is about PREVENTING something (e.g. "Prevent loss
    of deceleration capability"). A safe state may or may not apply.
    Empty safe_state → n/a (not applicable, not a failure).

  - The safety goal is about ACHIEVING/MAINTAINING a state (e.g. "Maintain
    minimum deceleration"). Safe state must be specified.
    Empty safe_state → fail.
    safe_state specified → pass.

Use your judgement on the safety goal text to decide which case applies.
DO NOT default to failing just because safe_state is empty.
""",
}


# ── Builder ──────────────────────────────────────────────────────────────────

def build_user_prompt(
    *,
    question_id:        str,
    question_text:      str,
    row:                Dict[str, Any],
    judgement_criteria: Optional[List[str]] = None,
) -> str:
    """
    Build the user prompt for one safety goal.

    `row` shape (from HaraDataLoader.load_per_safety_goal_rows):
        {
          "safety_goal_id": "SG-002",
          "safety_goal":    "The braking system shall brake properly",
          "safe_state":     "Speed <150 km/hr",
          "asil":           "ASIL B",
          "derived_from": [
            { "hazard_id": "H001", "operating_scenario_id": "OS1", "asil": "ASIL B" },
            ...
          ],
        }
    """
    derived_lines = [
        f"  - hazard {d.get('hazard_id', '?')} × scenario {d.get('operating_scenario_id', '?')} "
        f"(ASIL {d.get('asil') or '—'})"
        for d in (row.get("derived_from") or [])
    ]
    derived_block = "\n".join(derived_lines) if derived_lines else "  (none recorded)"

    data_block = f"""\
SAFETY GOAL {row['safety_goal_id']}:
  Statement:      {row.get('safety_goal') or '—'}
  Assigned ASIL:  {row.get('asil') or '—'}
  Safe state:     {row.get('safe_state') or '—'}

Derived from risk assessments:
{derived_block}
"""

    guidance = QUESTION_GUIDANCE.get(question_id, "")
    if guidance:
        data_block = data_block + "\n" + guidance

    return wrap_user_prompt(
        question_id=question_id,
        question_text=question_text,
        data_block=data_block,
        judgement_criteria=judgement_criteria,
    )