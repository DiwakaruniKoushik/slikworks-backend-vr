# app/evaluator/prompts/per_scenario.py

"""
Prompt builder for `per_scenario` scope.

One LLM call per operating scenario. Covers questions:
    C-1.1 — operational situations described (ISO 26262 §7.4.2.1.1)
    C-3.3 — probability of exposure estimated correctly (ISO §7.4.3.4)
    C-3.4 — vehicle count not used in exposure rationale (ISO §7.4.3.5)

Per-question guidance keys use the SLIKWORKS internal IDs (C-N.N).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from app.evaluator.prompts.base import wrap_user_prompt


# ── Per-question evaluation focus ────────────────────────────────────────────

QUESTION_GUIDANCE: Dict[str, str] = {

    "C-1.1": """\
EVALUATION FOCUS for C-1.1 (LENIENT BY DESIGN):
Judge ONLY whether the scenario has a meaningful textual description.
A meaningful description is one that a reviewer could read and picture
the operational situation, even at a high level.

PASS the scenario if its `Description` field is present and non-empty
and conveys an operational situation. That alone is sufficient.

DO NOT fail or downgrade just because:
  - Operating mode is "—" or missing
  - Correct use is "—" or missing
  - Incorrect use is "—" or missing
  - Description is brief or could be more specific

These secondary fields are NOT required by this question — they are
nice-to-have. Missing them is acceptable.

ONLY fail if:
  - The Description field is empty/missing entirely
  - The Description is generic boilerplate that doesn't describe any
    actual situation (e.g. literally "TBD", "placeholder", "todo")

DO NOT evaluate exposure (covered by C-3.3) or linkage to hazards
(covered by C-2.3).
""",

    "C-3.3": """\
EVALUATION FOCUS for C-3.3:
Judge whether the probability of exposure is:
  - Estimated (a value is present, not null)
  - Assigned to one of E0/E1/E2/E3/E4 (ISO 26262-3 Table 2)
  - Backed by a sensible rationale that justifies the chosen class

A missing or null exposure value → fail.
A value present with no rationale → conditionally_pass with a note.
""",

    "C-3.4": """\
EVALUATION FOCUS for C-3.4:
ISO 26262 explicitly states: the number of vehicles equipped with the
item shall NOT be considered when estimating probability of exposure.

Read the exposure rationale and judge whether it appeals to fleet size,
vehicle count, market share, or installed base. Any such appeal → fail.
Rationales based on driving conditions, frequency of situation, etc. →
pass.

If the rationale is empty/missing, return n/a — we can't judge what's
not there for this specific rule.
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
    """Build the user prompt for one operating scenario."""
    data_block = f"""\
OPERATING SCENARIO {row['operating_scenario_id']}:
  Type:                {row.get('type') or '—'}
  Description:         {row.get('scenario') or '—'}
  Operating mode:      {row.get('operating_mode') or '—'}
  Correct use:         {row.get('correct_use') or '—'}
  Incorrect use:       {row.get('incorrect_use') or '—'}
  Probability of exposure:  {row.get('exposure') or '—'}
  Exposure rationale:  {row.get('exposure_rationale') or '—'}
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