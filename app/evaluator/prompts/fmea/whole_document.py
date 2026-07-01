# app/evaluator/prompts/fmea/whole_document.py

"""
Prompt builder for FMEA `whole_document` scope.

ONE LLM call per FMEA verification question. Covers all 26 questions in
the SLIKWORKS FMEA verification template that use whole_document scope:
    F-1.1, F-1.6, F-1.7           — General requirements
    F-2.3                          — Qualitative analyses
    F-3.6                          — Rating consistency (SLIKWORKS-specific)
    F-4.1 .. F-4.4                 — Formal aspects — document quality
    F-5.1 .. F-5.5                 — Formal aspects — document metadata

Per-question guidance keys use the SLIKWORKS internal IDs (F-N.N).
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from app.evaluator.prompts.base import wrap_user_prompt


# ── SLIKWORKS platform conventions ───────────────────────────────────────────

SLIKWORKS_CONVENTIONS = """\
SLIKWORKS PLATFORM CONVENTIONS (read first):

1. FMEA TYPES
   SLIKWORKS distinguishes three FMEA types (System / HW / SW) via the
   `FMEA Type` field on the document. The same ISO §8.4 questions apply
   to all three, but the JUDGEMENT CRITERIA shown below the data block
   are already type-specific (built-in seed criteria from the canonical
   ISO 26262 FMEA verification template). Trust the criteria — they
   encode what differs between System / HW / SW for this question.

2. ITEM DEFINITION
   In SLIKWORKS, the "item definition" required by ISO 26262 is captured
   in the FMEA's assumptions list plus the architecture's component
   structure. There is no separate "item definition document". If
   assumptions are listed AND architecture has components, the item IS
   defined.

3. ARCHITECTURE & ELEMENT INTERACTIONS
   SLIKWORKS captures the system architecture as a list of components
   with inputs / outputs. Element interactions (a core focus of System
   FMEA) ARE represented by these inputs/outputs. Each component's
   declared signals constitute its interface to the rest of the system.

4. FORM SHEET ROW STRUCTURE
   Form sheet rows in this prompt are flattened to per-detection-control
   granularity. One row carries the full chain
   Component → Failure Mode → Effect → Cause → Detection Control,
   so a 50-component FMEA may have 500+ rows. Each row carries severity,
   occurrence, detectability, RPN, and a list of safety_measure_ids
   linking back to the safety measures defined at the top of the prompt.

5. SAFETY MECHANISMS
   "Safety measures" in SLIKWORKS terminology corresponds to the safety
   mechanisms ISO 26262 references. A detection control with
   has_safety_measures=true has at least one mechanism linked; one with
   has_safety_measures=false has none. The counts block summarises this
   for quick aggregate reasoning.

6. EXTERNAL DOCUMENTS
   Some ISO 26262 clauses reference external work products SLIKWORKS
   does NOT store (e.g. FMEDA results referenced by F-3.x for HW FMEA,
   technical safety concept referenced by F-1.4). For questions that
   require those externals to verify, return verdict "n/a" with a
   rationale explaining the external dependency. The reviewer overrides
   inline once they have verified the external work product themselves.

7. NO CROSS-FMEA CONSISTENCY
   SLIKWORKS does not track relationships between separate FMEAs (or
   between FMEAs and HARAs). Each FMEA is self-contained. DO NOT
   penalise an FMEA for not referencing other FMEAs / the HARA.

8. CITING SPECIFIC ENTITIES (IMPORTANT)
   When your rationale references specific entities from the FMEA, also
   emit them in the `references` array of your JSON response. This lets
   the reviewer click directly through to the entity in the SLIKWORKS UI.

   Valid entity types and their IDs come from the data above:
       - "component"         → architecture_components[].id
       - "failure_mode"      → form_sheet_rows[].failure_mode_id
       - "effect"            → form_sheet_rows[].effect_id
       - "cause"             → form_sheet_rows[].cause_id
       - "detection_control" → form_sheet_rows[].detection_control_id

   Examples:
       references: [
           {"entity_type": "detection_control", "entity_id": "DC-001"},
           {"entity_type": "component", "entity_id": "C-005"}
       ]

   Cite the MOST SPECIFIC entity available. If your verdict is driven by
   one detection control's rationale, cite that DC — don't just cite the
   parent component. Cite 1-5 entities, not the full list of everything
   you considered.
"""

# ── Per-question evaluation focus ────────────────────────────────────────────

QUESTION_GUIDANCE: Dict[str, str] = {

    # ─────────────────────────────────────────────────────────────────────────
    # F-1: General requirements (ISO §8.4.1.x)
    # ─────────────────────────────────────────────────────────────────────────

    "F-1.1": """\
EVALUATION FOCUS for F-1.1 (§8.4.1.1):
Judge whether the FMEA was performed per appropriate standards / guidelines.

This is largely a methodology / process question. SLIKWORKS' FMEA
infrastructure (template-driven columns, structured form sheet, ISO
26262-aligned ratings 1-10, FMEA type per System/HW/SW) IS the standards
adherence by construction.

  - Template present + form sheet populated + ratings present → pass
  - Form sheet ungenerated / empty → fail
  - Partial population (e.g. some components with no failure modes
    despite having outputs) → conditionally_pass with note

This question typically passes for any FMEA that has reached
production-ready state. Don't over-interpret; structural compliance is
the bar.
""",

    "F-1.2": """\
EVALUATION FOCUS for F-1.2 (§8.4.1.2):
Judge whether the FMEA shows compliance with each relevant safety goal
or safety requirement. Per the judgement criteria, this typically means
"final risk for each failure mode is acceptable".

In FMEA terms, "acceptable risk" = RPN below the project's threshold OR
RPN above the threshold WITH a recommended action AND the
detection_control status reflecting that action.

Sample the form sheet rows:
  - Are there any rows with rpn > 200 (criticalDetectionControls in
    counts) AND no recommended_action AND status in {None, "draft",
    "In Progress"}? → fail or conditionally_pass; cite specific row(s)
  - All high-RPN rows have recommended actions and progress → pass
  - No high-RPN rows at all → pass (trivially compliant)

DO NOT require zero high-RPN — high RPN with active mitigation IS the
expected workflow. The failure mode is high RPN that's been ignored.
""",

    "F-1.3": """\
EVALUATION FOCUS for F-1.3 (§8.4.1.3):
Judge whether prevention / detection / mitigation measures are derived
where risk is not low.

In SLIKWORKS form sheet terms:
  - "design_prevention_control" populates the prevention measure per cause
  - "safety_measure_ids" populates detection / mitigation per DC
  - "recommended_action" populates additional mitigation per DC

For rows with rpn > 100 (loosely "not low"):
  - design_prevention_control empty + safety_measure_ids empty → fail
    (no measures derived)
  - Either populated → pass (measure exists)
  - Mix across rows → conditionally_pass; cite specific rows missing measures

Apply the JUDGEMENT CRITERIA verbatim for the system/HW/SW distinction.
""",

    "F-1.4": """\
EVALUATION FOCUS for F-1.4 (§8.4.1.4):
Judge whether derived measures are implemented per ISO 26262-4 (system),
-5 (hardware), or -6 (software).

SLIKWORKS does NOT store the downstream technical safety concept (Part 4),
the hardware FMEDA / architectural metrics (Part 5), or the software
architecture / unit design (Part 6). These are external work products.

ALWAYS return verdict "n/a" for this question. Rationale: "ISO 26262
Parts 4/5/6 work products (technical safety concept, FMEDA,
software architecture) are external to SLIKWORKS. The reviewer should
verify measures derived in this FMEA are implemented in the relevant
downstream work product, then override this verdict inline."
""",

    "F-1.5": """\
EVALUATION FOCUS for F-1.5 (§8.4.1.5):
Judge whether newly identified hazards (those not already covered by an
existing safety goal) are fed back to the HARA under change management.

SLIKWORKS does NOT track this feedback path explicitly — there's no
"sent to HARA" flag on failure modes in the form sheet. The feedback
loop is a workflow concern handled outside the FMEA tool.

ALWAYS return verdict "n/a" for this question. Rationale: "SLIKWORKS
does not explicitly track HARA-feedback status for newly identified
vehicle-level hazards. The reviewer should verify any such hazards
identified in this FMEA have been fed back to the project's HARA, then
override this verdict inline."
""",

    "F-1.6": """\
EVALUATION FOCUS for F-1.6 (§8.4.1.6):
Judge whether fault models used are consistent with the FMEA type.

Look at the form sheet rows' failure_mode + cause_description fields
and compare against the JUDGEMENT CRITERIA for this FMEA type:
  - System FMEA: this clause is n/a per the seed criteria. Return n/a.
  - HW FMEA: failure modes should resemble physical part failures (open,
    short, drift, stuck-at). If they look like software fault types
    (corrupted data, wrong control flow) → fail with examples.
  - SW FMEA: failure modes should be software-shaped (corrupted/lost/
    delayed data, wrong control flow, timing/resource faults). If they
    look like physical HW failures → fail with examples.

Sample ~5 rows for the judgement. The bias is toward "fault models
look right" — fail only if the mismatch is systematic, not for one
ambiguous failure mode in 500.
""",

    "F-1.7": """\
EVALUATION FOCUS for F-1.7 (§8.4.1.7):
Judge whether safety-related test cases are determined using the fault
models + analysis results.

SLIKWORKS does NOT store test cases. Per the seed criteria this is n/a
across all three FMEA types.

ALWAYS return verdict "n/a". Rationale: "Test case derivation is not
tracked in SLIKWORKS. The reviewer should verify safety-related test
cases exist in the project's test plan and trace to failure modes
identified in this FMEA, then override this verdict inline."
""",

    # ─────────────────────────────────────────────────────────────────────────
    # F-2: Qualitative safety analyses (ISO §8.4.2.x)
    # ─────────────────────────────────────────────────────────────────────────

    "F-2.1": """\
EVALUATION FOCUS for F-2.1 (§8.4.2.1):
Judge whether faults are systematically identified across three sources:
  (a) the item/element itself (internal faults)
  (b) interaction with other items/elements (interface faults)
  (c) usage (operating-condition / environmental / misuse faults)

Use the JUDGEMENT CRITERIA to interpret "interaction" and "usage" for
the FMEA type. Check coverage by sampling rows:
  - (a) Are internal failure modes present for most architecture
        components? Cross-reference architecture_components with the
        component_name field in form_sheet_rows.
  - (b) Are interface/interaction failures present? For System FMEA
        these are explicit interaction failures. For HW: electrical
        interface failures. For SW: data/control coupling failures.
  - (c) Are usage / environmental / operating-condition failures
        present? Look for failure modes mentioning environmental
        triggers, voltage/temperature stressors, misuse conditions.

A clear gap in any source → fail. Mostly covered with minor gaps →
conditionally_pass. Comprehensive coverage → pass.
""",

    "F-2.2": """\
EVALUATION FOCUS for F-2.2 (§8.4.2.2):
Judge whether the consequence of each fault is evaluated against the
safety goals / requirements it could violate.

In SLIKWORKS form sheet terms:
  - "system_effect_id" on each row links the failure to a system-level
    effect (defined in system_effects list)
  - "severity" + "severity_rationale" capture the consequence judgement

Check:
  - Are rows linked to system effects (most rows have non-null
    system_effect_id)? Empty system_effect_id widely → fail.
  - Are severities present (severity 1-10) with rationale text?
    Pattern of missing rationale → conditionally_pass.
  - Do severities correlate with the linked system effect's
    description? Sample 3-5 rows; egregious mismatches → fail with
    examples.

DO NOT require referenced safety goal IDs — SLIKWORKS doesn't store
goal-to-row links on FMEA. The system_effect → severity → RPN chain
is the evaluation path.
""",

    "F-2.3": """\
EVALUATION FOCUS for F-2.3 (§8.4.2.3):
Judge whether causes are identified for each fault.

Check the form_sheet_rows: every row carries cause_description.
  - Empty cause_description on > 10% of rows → fail with count
  - Empty on a few rows → conditionally_pass; cite specific row(s)
  - All causes populated → pass

Apply the type-specific JUDGEMENT CRITERIA for what a "good" cause
looks like (physical mechanism for HW, systematic root cause for SW,
element / interface for System).
""",

    "F-2.4": """\
EVALUATION FOCUS for F-2.4 (§8.4.2.4):
Judge whether safety-concept weaknesses — particularly latent / MPF /
CCF / cascading failures — are identified or supported.

SLIKWORKS does NOT explicitly classify failures as latent / MPF / SPF
on the form sheet (no fault-class column). The platform-supported
proxies are:
  - Critical detection controls (rpn > 200) flagged for action
  - DCs without safety measures (detectionControlsWithoutSafetyMeasures
    count) — these are unmitigated risks
  - Architecture component interactions (inputs/outputs) which surface
    cascading paths

Evaluate:
  - Are critical DCs (rpn > 200) flagged with recommended_action?
    Many critical DCs ignored → fail.
  - Is the count of DCs without safety measures large vs total?
    > 30% without SMs → conditionally_pass (mitigation gap).
  - Does the FMEA mention CCF / cascading anywhere in cause text or
    recommended actions? Sample 5 rows — if zero mention of cascading
    despite high architectural coupling → conditionally_pass.

The bar is "concept weaknesses are surfaced somehow", not "every
clause met exhaustively". Apply the JUDGEMENT CRITERIA for the type.
""",

    # ─────────────────────────────────────────────────────────────────────────
    # F-3: Quantitative safety analyses (ISO §8.4.3.x + SLIKWORKS F-3.6)
    # ─────────────────────────────────────────────────────────────────────────

    "F-3.1": """\
EVALUATION FOCUS for F-3.1 (§8.4.3.1):
Judge whether quantitative data supports HW architectural metrics and
random HW failure evaluation per ISO 26262-5.

This question is HW-FMEA-centric:
  - System FMEA: aggregates quantitative inputs from HW analyses.
    Treat as conditionally_pass if RPNs are present and roughly
    consistent across components; full quantitative evaluation
    requires the FMEDA (external — see F-1.4).
  - HW FMEA: every row should have severity, occurrence, detectability.
    Sample rows — many missing values → fail; complete → pass.
  - SW FMEA: per the JUDGEMENT CRITERIA, this is generally n/a (SW
    faults are systematic, not rate-based). Return n/a with rationale.

Use the criteria block — it tells you which case applies.
""",

    "F-3.2": """\
EVALUATION FOCUS for F-3.2 (§8.4.3.2):
Judge whether faults leading to safety-goal violation are systematically
identified, quantitatively.

For HW FMEA: every detectionControl should have an RPN value (rpn field
populated). Check counts.detectionControls vs the count of rows with
non-null rpn — if a significant portion have rpn=null → fail.

For SW FMEA: per the JUDGEMENT CRITERIA this is n/a. Return n/a.

For System FMEA: aggregated identification — pass if rows have RPN
values across most components; fail if large portions are unrated.

Be lenient. The bar is "rated rows exist", not "every row is perfectly
quantified".
""",

    "F-3.3": """\
EVALUATION FOCUS for F-3.3 (§8.4.3.3):
Judge whether safety-concept weaknesses are ranked quantitatively.

In SLIKWORKS form sheet terms, the RPN + action_priority on each DC
IS the quantitative ranking. Check:
  - Are there critical DCs (rpn > 200, counts.criticalDetectionControls)?
  - Do those DCs have action_priority populated (e.g. "High", "Medium")?
  - Are they sorted / surfaced in some way?

For HW FMEA, this should pass when most critical DCs have priorities.
For SW FMEA, per the JUDGEMENT CRITERIA, quantitative ranking is N/A;
return n/a (or pass if qualitative ranking is evident in
recommended_action text).

Apply the type-specific criteria from the block above.
""",

    "F-3.4": """\
EVALUATION FOCUS for F-3.4 (§8.4.3.4):
Judge whether diagnostic test interval, emergency operation interval,
and fault-detection-to-repair time are accounted for.

SLIKWORKS does NOT store these timing parameters on the FMEA itself —
they're properties of the safety mechanism / FMEDA, which is external.

For HW FMEA: ALWAYS return n/a. Rationale: "Diagnostic test intervals,
emergency operation interval, and repair time are properties of the
HW safety mechanisms tracked in the FMEDA (external to SLIKWORKS).
The reviewer should verify these are accounted for in the FMEDA, then
override this verdict inline."

For System FMEA: same n/a treatment with rationale that this is
HW-FMEDA territory.

For SW FMEA: if software realises a safety mechanism with a test
interval, that's tracked elsewhere. n/a with rationale.
""",

    "F-3.5": """\
EVALUATION FOCUS for F-3.5 (§8.4.3.5):
Judge whether qualitative analyses supporting quantitative requirements
have appropriate level of detail.

In SLIKWORKS form sheet terms:
  - severity_rationale, design_prevention_control, detectability_rationale
    text fields ARE the qualitative analysis supporting the quantitative
    ratings.

Sample 5-10 rows:
  - Are these text fields populated with substantive content (not just
    "TBD" or one-word placeholders)?
  - Do they justify the numeric rating (severity 8 should have rationale
    explaining why, not just "high")?

> 50% rows with empty or placeholder rationales → fail.
Most rows well-justified, some thin → conditionally_pass with examples.
Consistent quality → pass.
""",

    # ── F-3.6 — SLIKWORKS rating consistency (whole_document) ────────────────
    #
    # Structurally a whole-FMEA question: are the numeric ratings
    # (severity / occurrence / detectability) applied consistently across
    # rows sharing the same driver? Previously scoped per_row (one call per
    # detection control, each seeing its own peers). That produced
    # near-duplicate verdicts and ~44× the token cost with no quality gain.
    #
    # Under whole_document scope the LLM sees every row in one call. It
    # groups rows by system_effect_id (for severity), by cause_id (for
    # occurrence), and by safety_measure_ids set (for detectability), then
    # flags every group where ratings differ without documented justification.
    # Output is one verdict citing the specific rows that drove it.
    "F-3.6": """\
EVALUATION FOCUS for F-3.6 (SLIKWORKS rating consistency):
Judge whether severity, occurrence, and detectability ratings are
applied consistently across the whole FMEA.

SLIKWORKS convention (this is HOW severity/occurrence/detectability are
supposed to be derived, and is the basis of the consistency check):
  - Severity is determined by the system_effect.
    → Rows sharing the same system_effect_id should carry the same
      severity.
  - Occurrence is determined by the cause.
    → Rows sharing the same cause_id should carry the same occurrence.
  - Detectability is determined by the safety_measure_ids set.
    → Rows sharing the same set of safety_measure_ids (equality is
      order-insensitive) should carry the same detectability. Rows with
      an empty set are peers of other rows with an empty set.

HOW TO EVALUATE:

STEP 1 — Group rows by each of the three drivers:
  - Group A: rows sharing system_effect_id (compare severity within group)
  - Group B: rows sharing cause_id           (compare occurrence within group)
  - Group C: rows sharing safety_measure_ids set (compare detectability
             within group)
Groups of size 1 (no peers) contribute nothing — skip them silently.

STEP 2 — For each multi-row group, check whether the relevant rating
is identical across all rows in the group:
  - All rows agree on the rating → group is consistent.
  - Rows disagree, AND the differing rows' rationales explain why the
    difference is legitimate (e.g. different operating context, different
    diagnostic coverage explicitly noted) → group is legitimate-inconsistency.
  - Rows disagree WITHOUT explanation in any of the rows' rationales →
    group is unjustified-inconsistency.

Relevant rationale fields per dimension:
  - Severity        → severity_rationale (on the effect)
  - Occurrence      → design_prevention_control on the cause
                      (SLIKWORKS has no separate occurrence_rationale field;
                      design_prevention_control serves this role)
  - Detectability   → detectability_rationale (on the detection control)

STEP 3 — Combine to a single verdict:
  - ANY unjustified-inconsistency across any group → verdict "fail"
  - No unjustified inconsistencies, but at least one legitimate-inconsistency
    → verdict "conditionally_pass"
  - All multi-row groups are consistent (or trivially all groups have
    size 1) → verdict "pass"

CITE THE ROWS THAT DROVE THE VERDICT:
For each disagreeing group you found, add up to 3 detection_control_ids
from that group to the references array. Overall reference count for the
whole verdict: at most 8 detection_control entities so the reviewer can
click through to the rows in question. Prefer citing the rows carrying
the OUTLIER rating in each group (not the majority) — that's the row
the reviewer needs to look at first.

RATIONALE SHAPE:
Write the rationale as a short list of specific inconsistencies, each
naming the group and the disagreeing rows. Example wording:

  "Two rating inconsistencies found:
   (1) Rows 5 and 12 share system_effect 'Uncontrolled acceleration' but
       carry severity 9 and 7 respectively. No rationale on either row
       explains the difference.
   (2) Rows 21, 22, 23, 24 share the safety measure set {Torque Monitor}
       and all carry detectability 5 with rationale citing silent failure
       modes; Row 10 shares the same set but carries detectability 8.
       Row 10's rationale does not address the divergence."

Do NOT enumerate every consistent group — those are the boring majority.
Focus the rationale on the disagreements.

IF NO MULTI-ROW GROUPS EXIST:
Return verdict "pass" with rationale "No two rows share a system_effect,
cause, or safety_measure_ids set in this FMEA, so no rating-consistency
comparison applies."
""",

    # ─────────────────────────────────────────────────────────────────────────
    # F-4: Document quality (ISO §10.4.3 a-d)
    # ─────────────────────────────────────────────────────────────────────────

    "F-4.1": """\
EVALUATION FOCUS for F-4.1 (§10.4.3-a, precise and concise):
Judge whether the FMEA's text content is precise and concise.

Sample failure_mode, cause_description, severity_rationale, and
recommended_action fields across 5-10 rows:
  - Precise: specific named components, conditions, values — not
    generic "loss of function" boilerplate
  - Concise: enough detail to act on, no padding

Pass when text is consistently specific and economical. Fail when
substantial vague / padded content. Conditionally_pass for mixed
quality (cite which fields need tightening).
""",

    "F-4.2": """\
EVALUATION FOCUS for F-4.2 (§10.4.3-b, structured clearly):
Judge whether the FMEA is structured in a clear manner.

Check structural consistency:
  - Same fields populated across like rows (e.g. every row has severity,
    occurrence, detectability — no missing slots in the form sheet
    structure)
  - IDs (component, failure_mode, effect, cause, DC) consistent and
    referenced uniformly
  - System effects and safety measures defined once and referenced by
    ID from form sheet rows

Pass when the structure is uniform. Conditionally_pass when minor gaps.
Fail when fields are missing inconsistently across rows.
""",

    "F-4.3": """\
EVALUATION FOCUS for F-4.3 (§10.4.3-c, easy to understand):
Judge whether a functional-safety engineer not previously involved
with this FMEA could read it and understand the analysis.

Check:
  - Domain terms used consistently
  - Abbreviations expanded somewhere (in assumptions, in component
    names, in rationales)
  - System effects and safety measures have descriptive titles +
    descriptions

Pass when the FMEA self-explains. Fail when significant jargon /
unexplained acronyms would block comprehension.
""",

    "F-4.4": """\
EVALUATION FOCUS for F-4.4 (§10.4.3-d, maintainable):
Judge whether the FMEA is maintainable — i.e. could be updated
incrementally without rewriting from scratch.

Check:
  - Entities have stable IDs (components, failure modes, effects,
    causes, DCs all have IDs in form sheet rows)
  - System effects and safety measures are referenced BY ID from rows,
    not duplicated as text
  - Architecture components referenced consistently

In SLIKWORKS this is largely true by construction — the form sheet is
ID-keyed. Default to pass unless you see clear duplication that would
force fan-out edits.
""",

    # ─────────────────────────────────────────────────────────────────────────
    # F-5: Document metadata (ISO §10.4.5 a-e)
    # ─────────────────────────────────────────────────────────────────────────

    "F-5.1": """\
EVALUATION FOCUS for F-5.1 (§10.4.5-a, has title):
The FMEA must have a title referring to the scope of the content.

Check the `FMEA name` field:
  - Empty / generic ("Untitled", "FMEA", "Test") → fail
  - Present + describes the item being analysed → pass
  - Present but vague (just a code with no description) →
    conditionally_pass

Also check template_name — a meaningful template name strengthens
the title context.
""",

    "F-5.2": """\
EVALUATION FOCUS for F-5.2 (§10.4.5-b, author and approver):
The FMEA must identify both an author and an approver.

SLIKWORKS does NOT track formal author / approver fields on the FMEA
document (no createdBy / updatedBy fields populated reliably). Check
created_by and updated_by — if BOTH are present and distinct → likely
pass; if absent → fail with note that this metadata is not captured
in SLIKWORKS.

If both fields are null (the typical case), return verdict "fail" with
rationale: "Author and approver are not tracked on this FMEA in
SLIKWORKS. Reviewer should ensure both are documented elsewhere
(version control, project register) and override this verdict inline."
""",

    "F-5.3": """\
EVALUATION FOCUS for F-5.3 (§10.4.5-c, unique revision identification):
Each revision must be uniquely identified.

SLIKWORKS tracks updated_at (timestamp) and version (integer). The
combination uniquely identifies the document state.

  - version field present + updated_at present → pass
  - Only updated_at → conditionally_pass (timestamp is unique, but no
    explicit version number)
  - Neither → fail
""",

    "F-5.4": """\
EVALUATION FOCUS for F-5.4 (§10.4.5-d, change history):
The FMEA must have a change history.

SLIKWORKS captures:
  - Document-level: created_at, updated_at
  - Per-DC: changeLog entries (verify pipeline, generate pipeline diffs)
    — but these aren't surfaced in this prompt slice

Per-DC change logs exist by construction (every DC has changeLog
populated during generation / verification). For the whole_document
question:
  - created_at + updated_at present + updated_at != created_at → pass
    (edits have been logged)
  - Only created_at → conditionally_pass (infrastructure exists, no
    edits yet)
  - Neither → fail
""",

    "F-5.5": """\
EVALUATION FOCUS for F-5.5 (§10.4.5-e, status):
The FMEA must have a status.

Check the `Status` field:
  - Present (one of "draft", "in_progress", "in_review", "completed") → pass
  - Missing → fail (shouldn't happen — backend enforces a default)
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
    """Build the user prompt for a whole-FMEA verification question."""
    counts = row.get("counts") or {}
    assumptions = row.get("assumptions") or []

    asm_lines = [
        f"  - {a.get('assumption_id', '?')}: {a.get('description', '')}"
        for a in assumptions
    ]
    asm_block = "\n".join(asm_lines) if asm_lines else "  (no assumptions defined)"

    arch_json   = json.dumps(row.get("architecture_components") or [], default=str, indent=2)
    se_json     = json.dumps(row.get("system_effects") or [], default=str, indent=2)
    sm_json     = json.dumps(row.get("safety_measures") or [], default=str, indent=2)
    rows_json   = json.dumps(row.get("form_sheet_rows") or [], default=str, indent=2)

    data_block = f"""\
{SLIKWORKS_CONVENTIONS}

────────────────────────────────────────────────────────────────────
FMEA: {row.get('fmea_name') or '—'}
  FMEA type:    {row.get('fmea_type') or '—'}
  Status:       {row.get('status') or 'draft'}
  Template:     {row.get('template_name') or '—'}

Document metadata:
  Project id:   {row.get('project_id') or '—'}
  Created by:   {row.get('created_by') or '—'}
  Created at:   {row.get('created_at') or '—'}
  Updated by:   {row.get('updated_by') or '—'}
  Updated at:   {row.get('updated_at') or '—'}
  Version:      {row.get('version') or '—'}
  Form sheet generated:    {row.get('form_sheet_generated', False)}
  Form sheet generated at: {row.get('form_sheet_generated_at') or '—'}
  Architecture diagram:    {'present' if row.get('has_architecture_diagram') else 'not provided'}

Aggregate counts:
  Architecture components:                 {counts.get('architectureComponents', 0)}
  System effects defined:                  {counts.get('systemEffects', 0)}
  Safety measures defined:                 {counts.get('safetyMeasures', 0)}
  Assumptions:                             {counts.get('assumptions', 0)}
  Form sheet components:                   {counts.get('formSheetComponents', 0)}
  Failure modes:                           {counts.get('failureModes', 0)}
  Effects:                                 {counts.get('effects', 0)}
  Causes:                                  {counts.get('causes', 0)}
  Detection controls (rows):               {counts.get('detectionControls', 0)}
  Detection controls with safety measures: {counts.get('detectionControlsWithSafetyMeasures', 0)}
  Detection controls without safety measures: {counts.get('detectionControlsWithoutSafetyMeasures', 0)}
  Highest RPN:                             {counts.get('highestRpn') if counts.get('highestRpn') is not None else '—'}
  Critical detection controls (RPN > 200): {counts.get('criticalDetectionControls', 0)}

Assumptions:
{asm_block}

────────────────────────────────────────────────────────────────────
ARCHITECTURE COMPONENTS:
{arch_json}

────────────────────────────────────────────────────────────────────
SYSTEM EFFECTS (referenced by form sheet rows via system_effect_id):
{se_json}

────────────────────────────────────────────────────────────────────
SAFETY MEASURES (referenced by form sheet rows via safety_measure_ids):
{sm_json}

────────────────────────────────────────────────────────────────────
FORM SHEET ROWS (one per detection control):
{rows_json}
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