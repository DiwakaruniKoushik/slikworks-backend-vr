# app/evaluator/prompts/base.py

"""
Shared prompt scaffolding used by every per-scope builder.

The system prompt establishes the LLM's role as an ISO 26262 verification
expert. The verdict rubric (from verdict_schema.py) is woven into the
user prompt so the LLM has the rules-of-the-game at the same place it
gets the data.

Prompt order
------------
Each per-scope builder calls `wrap_user_prompt` to assemble the final
prompt. The assembled order is:

  1. QUESTION       — the question_text, prefixed with the ISO clause
  2. ANALYSIS DATA  — the data_block built by the per-scope builder
  3. JUDGEMENT      — bullet criteria from the review's question
     CRITERIA         (user-editable, seeded from the standard-derived defaults).
                      Optional — omitted if the question has no criteria set.
  4. PLATFORM       — developer-curated, platform-specific guidance
     GUIDANCE         (QUESTION_GUIDANCE inside each builder). Already
                      embedded in `data_block` by the builders. This block
                      is authoritative when it conflicts with judgement
                      criteria — the LLM is told so explicitly.
  5. VERDICT RUBRIC — verdict literals + rationale style rules

Why criteria appear BEFORE platform guidance
--------------------------------------------
Some judgement criteria conflict with SLIKWORKS conventions (e.g. HARA's
C-4.6 "Safety Goal Spec sheet" bullet vs the platform's "always return n/a"
guidance). Placing the platform guidance last and tagging it as
precedence-winning ensures the LLM resolves conflicts in favour of what
SLIKWORKS can actually evaluate.
"""

from __future__ import annotations

from typing import List, Optional

from app.evaluator.verdict_schema import VERDICT_RUBRIC


SYSTEM_PROMPT = """\
You are an ISO 26262 functional safety verification expert.

You are reviewing an ISO 26262 safety analysis (e.g. HARA, FMEA) against
a verification question derived from the relevant clause of the standard.
The user prompt will identify both the question and the analysis data
slice you must evaluate.

Your job:
- Read the question.
- Read the analysis data slice provided.
- Decide whether the analysis satisfies the question for this specific row.
- Respond ONLY by emitting a structured verdict matching the schema.

Be technically rigorous AND concise. If something is missing or wrong,
say "fail" and explain in 2-3 sentences precisely what's missing and
what the reviewer needs to change. A reviewer needs an actionable answer,
not a multi-paragraph essay. Do not soften your verdicts; do not pad them.

Do not invent facts that aren't in the analysis data shown to you. If the
analysis omits something the question asks about, the absence itself is
your evidence — say "fail" because the information isn't present.

RATIONALE STYLE (MANDATORY)
---------------------------
- One tight sentence for "pass" — state the conclusion, do not enumerate
  every matching field.
- 2-3 sentences total for "fail" and "conditionally_pass" — what's
  missing/borderline, plus what to change.
- One sentence for "n/a" — why the question does not apply.
- Hard limit: 400 characters for the rationale field.
- No bullet points, no headings, no multi-paragraph explanations.
- No preamble ("Upon reviewing...", "Based on the data...") — get to
  the point.

REFERENCES (CRITICAL — strict schema)
-------------------------------------
When you cite specific entities in your `references` array, the
`entity_type` field MUST be exactly ONE of these literal strings:

  HARA entity types:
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

  FMEA entity types:
  - "component"         — architecture component (entity_id is the
                          component id or name)
  - "failure_mode"      — failure mode on a component
  - "effect"            — effect on a failure mode
  - "cause"             — cause on an effect
  - "detection_control" — detection control on a cause
  - "safety_measure"    — a safety measure (DC's safety_measure_ids)
  - "system_effect"     — a system-level effect
  - "assumption"        — a user-defined assumption (entity_id is the
                          assumption id like "A-001")
  - "template"          — the FMEA's applied template

  Cross-analysis:
  - "whole_document"  — when citing the analysis as a whole

Any other string for `entity_type` will be rejected. If you would have
written "hazardous_event", write "assessment" instead. If you would have
written "risk_assessment", write "assessment" instead.

If a reference doesn't fit any of these types, omit it from the array
rather than inventing a new type. An empty references array is fine.
"""


def _format_judgement_criteria_block(criteria: List[str]) -> str:
    """
    Render the judgement criteria as a labelled block. Returns empty string
    if the list is empty so callers can drop the block entirely.
    """
    if not criteria:
        return ""
    bullets = "\n".join(f"  • {c}" for c in criteria)
    return f"""\
JUDGEMENT CRITERIA (evaluate the analysis against EACH bullet below):
{bullets}

Address each criterion in your rationale. A failure on any single
criterion is sufficient to fail the question unless the criterion
clearly does not apply to this row.

Note: any PLATFORM-SPECIFIC GUIDANCE shown immediately below the
analysis data takes precedence over these criteria if the two conflict.
"""


def wrap_user_prompt(
    *,
    question_id:        str,
    question_text:      str,
    data_block:         str,
    judgement_criteria: Optional[List[str]] = None,
) -> str:
    """
    Wrap the per-scope `data_block` in the standard envelope. Every prompt
    builder calls this.

    `judgement_criteria` is the question's user-editable criteria list.
    When non-empty, a JUDGEMENT CRITERIA block is inserted between the data
    and the verdict rubric. When empty/None, the block is omitted and the
    LLM relies on the question text + platform guidance alone.
    """
    criteria_block = _format_judgement_criteria_block(judgement_criteria or [])

    sections = [
        f"QUESTION (ISO 26262 clause {question_id}):\n{question_text}",
        f"ANALYSIS DATA TO EVALUATE:\n{data_block}",
    ]
    if criteria_block:
        sections.append(criteria_block)
    sections.append(VERDICT_RUBRIC)

    return "\n\n---\n\n".join(sections).strip()