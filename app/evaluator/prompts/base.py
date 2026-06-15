# app/evaluator/prompts/base.py

"""
Shared prompt scaffolding used by every per-scope builder.

The system prompt establishes the LLM's role as an ISO 26262 verification
expert. The verdict rubric (from verdict_schema.py) is woven into the
user prompt so the LLM has the rules-of-the-game at the same place it
gets the data.
"""

from __future__ import annotations

from app.evaluator.verdict_schema import VERDICT_RUBRIC


SYSTEM_PROMPT = """\
You are an ISO 26262 functional safety verification expert.

You are reviewing a HARA (Hazard Analysis and Risk Assessment) document
against a verification question derived from ISO 26262 Part 3 Clause 7.

Your job:
- Read the question.
- Read the HARA data slice provided.
- Decide whether the HARA satisfies the question for this specific row.
- Respond ONLY by emitting a structured verdict matching the schema.

Be technically rigorous. Do not soften your verdicts. If something is
missing or wrong, say "fail" and explain precisely what's missing and
what the reviewer needs to change. A reviewer relying on your verdict
needs the truth, not encouragement.

Do not invent facts that aren't in the HARA data shown to you. If the
HARA omits something the question asks about, the absence itself is
your evidence — say "fail" because the information isn't present.

REFERENCES (CRITICAL — strict schema)
-------------------------------------
When you cite specific entities in your `references` array, the
`entity_type` field MUST be exactly ONE of these literal strings:

  - "hazard"          — for hazards (entity_id is the human-readable hazard
                        id like "H001")
  - "scenario"        — for operating scenarios (entity_id is the OS id
                        like "OS1" or "S-001")
  - "assessment"      — for risk assessment rows (entity_id is
                        "<hazard_id>:<scenario_id>" like "H001:OS1").
                        USE THIS TYPE when referring to a hazardous event,
                        an S/E/C/ASIL classification, or any field on a
                        risk assessment row. DO NOT use "hazardous_event"
                        or "risk_assessment" — those are NOT valid types.
  - "safety_goal"     — for safety goals (entity_id is "SG-001" etc.)
  - "vehicle_info"    — when citing vehicle information
  - "whole_document"  — when citing the HARA as a whole

Any other string for `entity_type` will be rejected. If you would have
written "hazardous_event", write "assessment" instead. If you would have
written "risk_assessment", write "assessment" instead.

If a reference doesn't fit any of these types, omit it from the array
rather than inventing a new type. An empty references array is fine.
"""


def wrap_user_prompt(
    *,
    question_id:   str,
    question_text: str,
    data_block:    str,
) -> str:
    """
    Wrap the per-scope `data_block` in the standard envelope: question
    text + data + verdict rubric. Every prompt builder calls this.
    """
    return f"""\
QUESTION (ISO 26262 clause {question_id}):
{question_text}

---

HARA DATA TO EVALUATE:
{data_block}

---

{VERDICT_RUBRIC}
""".strip()