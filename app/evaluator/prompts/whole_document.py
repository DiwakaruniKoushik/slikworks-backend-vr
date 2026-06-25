# app/evaluator/prompts/whole_document.py

"""
Prompt builder for `whole_document` scope.

ONE LLM call for the entire HARA. Covers:
    C-2.1 — hazards determined systematically                (ISO §7.4.2.2.1)
    C-4.2 — scenario detail level vs ASIL                    (ISO §7.4.4.2)
    C-4.6 — safety goals per ISO 26262-8 Clause 6            (ISO §7.4.4.6)
    C-5.1 — completeness/compliance/consistency              (ISO §7.4.5.1)
    C-6.1..4 — document quality (precise, structured, etc.)  (ISO §10.4.3-a..d)
    C-7.1..5 — document metadata (title, author, etc.)       (ISO §10.4.5-a..e)

Per-question guidance keys use the SLIKWORKS internal IDs (C-N.N).
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from app.evaluator.prompts.base import wrap_user_prompt


# ── SLIKWORKS platform conventions ───────────────────────────────────────────

SLIKWORKS_CONVENTIONS = """\
SLIKWORKS PLATFORM CONVENTIONS (read first):

1. ITEM DEFINITION
   In SLIKWORKS, the "item definition" required by ISO 26262 is captured
   as the HARA's vehicle information (vehicle type, automation type,
   max acceleration, max deceleration, max speed) PLUS its assumptions
   block. There is no separate "item definition document" referenced
   from outside the HARA. If vehicle_info has the expected fields and
   assumptions are listed, the item definition IS provided.

2. HAZARD DERIVATION
   Hazards in SLIKWORKS are ALWAYS derived from a HAZOP analysis. The
   `source_hazop_study_id` field on each hazard records this linkage.
   This IS the systematic technique referenced by C-2.1. If every
   hazard has a source_hazop_study_id, the systematic-technique
   requirement is met by design.

3. CROSS-HARA CONSISTENCY
   SLIKWORKS does not track relationships between separate HARAs. ISO
   26262 mentions "consistency with related hazard analyses" but in
   SLIKWORKS each HARA is self-contained. DO NOT penalise the HARA for
   not referencing other HARAs.

4. SAFETY GOALS
   Safety goals are NOT stored as a separate entity. They are derived
   from risk assessments by deduplicating on safety_goal_id. So if you
   see N risk assessments referencing M unique safety_goal_ids, that's
   M safety goals. Each safe_state value lives on the risk assessment
   that produced the safety goal; the safety_goals[] list in this
   prompt has already aggregated them.

5. EXTERNAL DOCUMENTS
   Some ISO 26262 clauses (notably C-4.6 / §7.4.4.6) reference external
   work products like the Safety Goal Specification sheet per ISO
   26262-8 Clause 6. SLIKWORKS does NOT store these external documents.
   For questions that reference external documents you cannot see,
   return verdict "n/a" with a rationale explaining the external
   dependency. The reviewer will override inline once they have
   verified the external document themselves.
"""


# ── Per-question evaluation focus ────────────────────────────────────────────

QUESTION_GUIDANCE: Dict[str, str] = {

    # ─── C-2.1 — systematic hazard derivation ───────────────────────────────
    "C-2.1": """\
EVALUATION FOCUS for C-2.1:
Judge whether hazards were determined systematically using adequate
techniques. In SLIKWORKS, the systematic technique IS HAZOP by design.

Use hazop_summary to evaluate:
  - hazards_with_hazop == total hazards AND unique_hazop_studies >= 1
    → pass (every hazard is HAZOP-derived)
  - Some hazards missing source_hazop_study_id → conditionally_pass
    (mention which) or fail if all are missing
  - Zero hazards at all → fail (nothing to evaluate)

DO NOT ask for separate methodology documentation. The HAZOP linkage IS
the methodology.
""",

    # ─── C-4.2 — scenario detail level vs ASIL ──────────────────────────────
    "C-4.2": """\
EVALUATION FOCUS for C-4.2:
Judge whether the chosen level of detail of operational situations is
appropriate, i.e. it does NOT lead to inappropriately LOW ASILs.

Heuristics for failure:
  - A scenario is so broad it should be split (e.g. one "Highway" scenario
    covering 30-130 km/h ranges where exposure & severity differ greatly)
  - A scenario is so narrow it dilutes exposure inappropriately
  - ASILs cluster at QM/ASIL A when severity values suggest higher

Pass when granularity supports ASILs that make sense. Fail when
granularity appears to be suppressing ASILs.
""",

    # ─── C-4.6 — safety goal spec (external document) ───────────────────────
    "C-4.6": """\
EVALUATION FOCUS for C-4.6:
This question references the Safety Goal Specification sheet per ISO
26262-8 Clause 6, which is an EXTERNAL work product not stored in
SLIKWORKS. You cannot verify the contents of that sheet from the data
shown to you.

ALWAYS return verdict "n/a" for this question.

Rationale to write: "ISO 26262-8 Clause 6 references an external Safety
Goal Specification work product which is not stored in SLIKWORKS. The
reviewer should verify the external Safety Goal Spec sheet exists and
contains the safety goals + ASILs listed in this HARA, then override
this verdict inline."
""",

    # ─── C-5.1 — verification of the HARA ───────────────────────────────────
    "C-5.1": """\
EVALUATION FOCUS for C-5.1:
This is a multi-part question. Evaluate each part:

  (a) COMPLETENESS w.r.t. situations and hazards:
      Are there enough scenarios to cover the item's operating envelope?
      Are there enough hazards to cover the functions implied by the
      vehicle type and automation type?
      Use counts and content — not strict numbers.

  (b) COMPLIANCE with item definition:
      Per SLIKWORKS convention, the item is defined by vehicle_info
      (vehicle type, automation type) + assumptions. Are hazards /
      scenarios consistent with those?

  (c) CONSISTENCY with related hazard analyses:
      Per SLIKWORKS convention, this is N/A. Do not penalise.

  (d) CONSISTENCY of assigned ASILs with HAZARDOUS EVENTS:
      Per ISO 26262, a "hazardous event" is one row of risk_assessments
      — a specific (hazard × operating_scenario) pairing. Each row has
      its own hazardous_event description, S, E, C, and ASIL.

      The check here is: for each hazardous event, does the assigned
      ASIL plausibly reflect the severity of the described event in
      that specific scenario?

      Use the hazardous_event text + severity_rationale + scenario
      description to judge plausibility. Examples:
      - "Loss of braking at highway speed" rated ASIL QM → implausibly
        low, fail with rationale.
      - "Brief audio glitch in infotainment while parked" rated ASIL D
        → implausibly high, fail with rationale.
      - "Unintended acceleration on highway" rated ASIL D with S3/E4
        severity rationale citing collision risk → plausible, pass.

      ALSO check: is an ASIL present on every risk_assessment row?
      Null/missing → fail.

      DO NOT recompute ASIL from S/E/C numerically. That arithmetic
      check is performed deterministically by C-4.1 and is not your
      job here. You are judging whether the hazardous event AS
      DESCRIBED justifies the ASIL AS ASSIGNED.

      DO NOT flag as "inconsistent":
      - The same hazard having different ASILs across different
        scenarios. This is EXPECTED — different operational situations
        have different exposure (E) and often different controllability
        (C), so the resulting ASILs naturally differ. A hazard with
        ASIL D on the highway and ASIL B in parking is CORRECT.
      - A safety goal having a higher ASIL than some of its contributing
        hazardous events. Safety goals MUST take the highest ASIL of
        their contributors (ISO §7.4.4.4) — that's a C-4.4 concern.

Single verdict, combine the four parts. Cite which parts pass/fail
in your rationale. If parts (a), (b), and (d) all pass and (c) is
n/a, the overall verdict is pass.
""",

    # ─── C-6.1 — precise and concise ────────────────────────────────────────
    "C-6.1": """\
EVALUATION FOCUS for C-6.1:
Judge whether the HARA's text content is precise and concise. Sample
the hazard descriptions, hazardous events, S/E/C rationales, and
safety goal statements. Evaluate:
  - Are descriptions specific (named systems, conditions, values)
    rather than generic boilerplate?
  - Are they appropriately brief — neither padded with fluff nor so
    terse that meaning is lost?

Pass when text is consistently specific and economical. Fail when you
find substantial vague/padded content. Conditionally_pass for mixed
quality (mention which entities need tightening).
""",

    # ─── C-6.2 — clearly structured ─────────────────────────────────────────
    "C-6.2": """\
EVALUATION FOCUS for C-6.2:
Judge whether the HARA is structured in a clear manner:
  - Are entities (hazards, scenarios, assessments, safety goals)
    organised into stable categories?
  - Are the same fields present and populated across like entities?
    (e.g. every assessment has severity, exposure, controllability,
    ASIL — no missing slots in the structure)
  - Are IDs (H001, OS1, SG-001) consistent across the document?

Pass when the structure is uniform and easy to navigate. Fail when
fields are missing inconsistently or IDs are ad-hoc.
""",

    # ─── C-6.3 — easy to understand ─────────────────────────────────────────
    "C-6.3": """\
EVALUATION FOCUS for C-6.3:
Judge whether a functional-safety engineer not previously involved
with this HARA could read it and understand:
  - What item is being analysed (clear from vehicle_info + assumptions)
  - What hazards apply
  - What operational situations they apply in
  - What the resulting safety goals are

Sample the hazard descriptions and assumptions. Are domain terms used
consistently? Are abbreviations expanded somewhere? Pass when the HARA
self-explains; fail when significant jargon or unexplained acronyms
would block comprehension.
""",

    # ─── C-6.4 — maintainable ───────────────────────────────────────────────
    "C-6.4": """\
EVALUATION FOCUS for C-6.4:
Judge whether the HARA is maintainable — i.e. could be updated
incrementally without rewriting from scratch:
  - Entities are identified by stable IDs (H001, OS1, SG-001 patterns)
  - Risk assessments reference hazards + scenarios by ID, not by
    duplicated text
  - Safety goals are derived (not hand-copied per assessment) so a
    change in one place propagates

Pass when the structure supports incremental edits. Fail when text is
duplicated in a way that would force fan-out edits.
""",

    # ─── C-7.1 — has title ──────────────────────────────────────────────────
    "C-7.1": """\
EVALUATION FOCUS for C-7.1:
The HARA must have a title that refers to the scope of the content.

Check the `HARA:` name at the top of this prompt:
  - Empty or generic ("Untitled", "HARA", "Test") → fail
  - Present and describes the item being analysed → pass
  - Present but vague (just a project code with no description) →
    conditionally_pass
""",

    # ─── C-7.2 — identifies author and approver ─────────────────────────────
    "C-7.2": """\
EVALUATION FOCUS for C-7.2:
The HARA must identify both an author and an approver.

Check the metadata block:
  - `created_by` is the author. If present → author is identified.
  - `updated_by` is the most recent editor. If different from
    created_by and a reviewer has touched the doc → approver implied.
  - No formal approver field exists in SLIKWORKS metadata yet.

Pass when both created_by and updated_by are present. Conditionally_pass
when only one is present (mention which). Fail when both are missing.

If a formal approver workflow is missing entirely, mention it in the
rationale — the reviewer can override based on whether they consider
the updated_by sufficient.
""",

    # ─── C-7.3 — unique revision identification ─────────────────────────────
    "C-7.3": """\
EVALUATION FOCUS for C-7.3:
The HARA must have unique identification per revision.

SLIKWORKS does not currently track formal revision numbers. The
`updated_at` timestamp provides an implicit revision marker but is
not a versioned identifier in the ISO 26262 sense.

Return verdict "conditionally_pass" with rationale: "SLIKWORKS tracks
updated_at timestamps which uniquely identify the document state at
read time. There is no formal revision number field. Reviewer should
confirm whether timestamp-based versioning satisfies their process,
or override to fail if a numeric revision is required."
""",

    # ─── C-7.4 — change history ─────────────────────────────────────────────
    "C-7.4": """\
EVALUATION FOCUS for C-7.4:
The HARA must have a change history.

SLIKWORKS records updated_at and updated_by on the HARA document. It
also records per-assessment change logs (not shown in this prompt
slice). Both qualify as change history at the entity level.

Return "pass" when both `created_at` and `updated_at` are populated
and updated_at != created_at (indicating edits have been logged).
Return "conditionally_pass" when only created_at is present (no
edits yet — change history is empty but the infrastructure exists).
Return "fail" only when no timestamps are present at all.
""",

    # ─── C-7.5 — has status ─────────────────────────────────────────────────
    "C-7.5": """\
EVALUATION FOCUS for C-7.5:
The HARA must have a status.

Check the `Status:` field in the metadata block:
  - Present (e.g. "draft", "in_progress", "completed") → pass
  - Missing/empty → fail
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
    """Build the user prompt for the whole document."""
    counts = row.get("counts") or {}
    hazop  = row.get("hazop_summary") or {}
    vi     = row.get("vehicle_info") or {}
    assumptions = row.get("assumptions") or []

    vi_block = "\n".join([
        f"  Vehicle type:       {vi.get('vehicle_type') or '—'}",
        f"  Automation:         {vi.get('automation_type') or '—'}",
    ])

    asm_lines = [
        f"  - {a.get('assumption_id', '?')}: {a.get('description', '')}"
        for a in assumptions
    ]
    asm_block = "\n".join(asm_lines) if asm_lines else "  (no assumptions defined)"

    hazards_json     = json.dumps(row.get("hazards") or [], default=str, indent=2)
    scenarios_json   = json.dumps(row.get("scenarios") or [], default=str, indent=2)
    ra_json          = json.dumps(row.get("risk_assessments") or [], default=str, indent=2)
    sg_json          = json.dumps(row.get("safety_goals") or [], default=str, indent=2)

    data_block = f"""\
{SLIKWORKS_CONVENTIONS}

────────────────────────────────────────────────────────────────────
HARA: {row.get('hara_name') or '—'}
  Study type: {row.get('study_type') or 'iso26262'}
  Status:     {row.get('status') or 'draft'}

Document metadata:
  Project id:  {row.get('project_id') or '—'}
  Created by:  {row.get('created_by') or '—'}
  Created at:  {row.get('created_at') or '—'}
  Updated by:  {row.get('updated_by') or '—'}
  Updated at:  {row.get('updated_at') or '—'}

Entity counts:
  Hazards:          {counts.get('hazards', 0)}
  Scenarios:        {counts.get('scenarios', 0)}
  Risk assessments: {counts.get('risk_assessments', 0)}
  Safety goals:     {counts.get('safety_goals', 0)}

HAZOP derivation summary:
  Unique HAZOP studies referenced:  {hazop.get('unique_hazop_studies', 0)}
  Hazards with source_hazop_study_id:    {hazop.get('hazards_with_hazop', 0)}
  Hazards without source_hazop_study_id: {hazop.get('hazards_without_hazop', 0)}

Vehicle information:
{vi_block}

Assumptions:
{asm_block}

────────────────────────────────────────────────────────────────────
HAZARDS (full list):
{hazards_json}

────────────────────────────────────────────────────────────────────
OPERATING SCENARIOS (full list):
{scenarios_json}

────────────────────────────────────────────────────────────────────
RISK ASSESSMENTS (full list, not_applicable=true rows excluded):
{ra_json}

────────────────────────────────────────────────────────────────────
SAFETY GOALS (aggregated from risk assessments):
{sg_json}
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