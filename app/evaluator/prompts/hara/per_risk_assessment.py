# app/evaluator/prompts/per_risk_assessment.py

"""
Prompt builder for `per_risk_assessment` scope.

One LLM call per (hazard × scenario) risk assessment row. Covers:
    C-2.3 — hazardous events determined for relevant combinations (ISO §7.4.2.2.3)
    C-2.4 — consequences identified                                (ISO §7.4.2.2.4)
    C-3.2 — severity estimated                                     (ISO §7.4.3.2)
    C-3.5 — controllability estimated                              (ISO §7.4.3.7)
    C-4.3 — safety goal determined for each hazardous event        (ISO §7.4.4.3)

Per-question guidance keys use the SLIKWORKS internal IDs (C-N.N).

DETERMINISTIC EXCLUSIONS:
    C-3.1 (S/E/C presence)        — handled in deterministic_checks.py
    C-4.1 (ASIL × Table 4 lookup) — handled in deterministic_checks.py
These never reach the LLM. They're persisted with evaluated_by=
"deterministic:iso26262-table-4". See app/evaluator/deterministic_checks.py.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from app.evaluator.prompts.base import wrap_user_prompt


# ── Per-question evaluation focus ────────────────────────────────────────────

QUESTION_GUIDANCE: Dict[str, str] = {

    "C-2.3": """\
EVALUATION FOCUS for C-2.3:
Judge ONLY whether the hazardous_event description below is well-formed:
  - Does it describe a coherent event that connects the hazard to the
    operational situation?
  - Is it specific (not generic "loss of function" boilerplate)?
  - Is it observable at the vehicle level (not internal component-speak)?

DO NOT evaluate:
  - Whether other (hazard × scenario) combinations are missing — coverage
    is out of scope for this per-row check
  - Whether S/E/C/ASIL are correct (covered by C-3.* questions)
  - Whether the safety goal addresses the event (covered by C-4.3)
""",

    "C-2.4": """\
EVALUATION FOCUS for C-2.4:
Judge whether the hazardous_event description identifies the
CONSEQUENCES of the event (e.g. collision, injury, loss of control),
not just the event itself.

A description that names the event but stops short of consequence →
fail. A description that includes likely outcomes → pass.
""",

    "C-3.2": """\
EVALUATION FOCUS for C-3.2:
Judge severity specifically:
  - Is a value assigned (S0/S1/S2/S3)?
  - Does the rationale justify the chosen class against ISO 26262-3 Table 1?
""",

    "C-3.5": """\
EVALUATION FOCUS for C-3.5:
Judge controllability specifically:
  - Is a value assigned (C0/C1/C2/C3)?
  - Does the rationale justify the chosen class against ISO 26262-3 Table 3?
""",

    "C-4.3": """\
EVALUATION FOCUS for C-4.3:
Judge whether a safety goal is determined for this hazardous event AND
whether the goal addresses the hazardous event (i.e. preventing the event
or mitigating its consequences).

  - safety_goal field empty → fail
  - safety_goal present but unrelated to the event → conditionally_pass
  - safety_goal present and addresses the event → pass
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
    """Build the user prompt for one risk assessment row."""
    data_block = f"""\
RISK ASSESSMENT (hazard {row['hazard_id']} × scenario {row['operating_scenario_id']}):

  Hazard:
    {row['hazard_id']} — {row.get('hazard_name') or '—'}
    {row.get('hazard_description') or '—'}

  Scenario ({row.get('scenario_type') or '—'}):
    {row.get('scenario_description') or '—'}

  Hazardous event:
    {row.get('hazardous_event') or '—'}

  Classification:
    Severity:        {row.get('severity') or '—'}
      Rationale:     {row.get('severity_rationale') or '—'}
    Exposure:        {row.get('exposure') or '—'}
      Rationale:     {row.get('exposure_rationale') or '—'}
    Controllability: {row.get('controllability') or '—'}
      Rationale:     {row.get('controllability_rationale') or '—'}
    ASIL:            {row.get('asil') or '—'}

  Safety goal:
    {row.get('safety_goal_id') or '—'}: {row.get('safety_goal') or '—'}
    Safe state:     {row.get('safe_state') or '—'}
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