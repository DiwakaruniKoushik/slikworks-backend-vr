# app/evaluator/prompts/fmea/per_row.py

"""
Prompt builder for FMEA `per_row` scope.

One LLM call per detection control row in the form sheet. Covers these
LLM-evaluated per-row questions (deterministic per-row questions —
F-1.2, F-2.4, F-3.3, F-3.5 — are handled by fmea_deterministic_checks
before this builder is invoked):

    F-1.3 — derivation of prevention/detection/mitigation measures
    F-2.2 — consequence evaluation
    F-3.1 — quantitative data for HW architectural metrics
            (System/SW: forced n/a via the fmea_type guard below)
    F-3.2 — systematic fault identification
    F-3.6 — rating consistency across rows (peer-row data attached
            by the data loader; rendered here for the F-3.6 prompt only)

Each row carries the full Component → FailureMode → Effect → Cause →
DetectionControl chain plus the row's ratings (severity, occurrence,
detectability, RPN, action_priority) and rationales. For F-3.6 the row
also carries a `peers` dict from the data loader with rows sharing the
current row's system_effect / cause / safety_measure_ids.

Snapshot fields are NOT included in the prompt — they're a staleness
implementation detail, not LLM-visible. The fields that matter to the
LLM are listed in the data block directly.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from app.evaluator.prompts.base import wrap_user_prompt


# ── Shared per-row conventions reminder ──────────────────────────────────────
#
# Shorter than the whole_document conventions block — the LLM only needs
# row-level context, not the full FMEA-shape primer. Kept aligned with
# what matters for one-row evaluation.

PER_ROW_CONVENTIONS = """\
PER-ROW EVALUATION CONVENTIONS:

1. SCOPE
   You are evaluating ONE form-sheet row in isolation. The row carries
   the full chain Component → Failure Mode → Effect → Cause →
   Detection Control. Make your verdict about THIS row only — do not
   speculate about other rows of the FMEA (the F-3.6 question is the
   one exception; for F-3.6 you compare against the supplied peer rows).

2. ENTITY IDS FOR REFERENCES
   When citing this row in your `references` array, use the most
   specific entity_type available. For per-row verdicts, the natural
   citation is the detection_control_id of the row itself. If a verdict
   is driven by the broader cause or component (e.g. F-2.2 about an
   effect's severity), also cite that entity_type with its id.

   Valid entity types for FMEA per-row verdicts:
       - "detection_control" → use detection_control_id from the row
       - "cause"             → use cause_id from the row
       - "effect"            → use effect_id from the row
       - "failure_mode"      → use failure_mode_id from the row
       - "component"         → use component_id from the row
       - "system_effect"     → use system_effect_id from the row
       - "safety_measure"    → use any id from safety_measure_ids on the row

   Cite 1-3 entities, not the full chain. Most specific first.

3. ROW IDENTIFICATION IN RATIONALE
   Refer to the row by its row_number for human readability
   (e.g. "Row 5: ..."). The row_number is the human-visible label in the
   form sheet UI; the detection_control_id is the machine identifier.

4. SLIKWORKS HAS NO EXTERNAL DEPENDENCIES VISIBLE HERE
   Don't reference HAZOPs, FMEDAs, technical safety concepts, or other
   external work products — they aren't in this row. If a question
   genuinely requires those externals (e.g. F-3.1 for SW FMEA), return
   n/a with a clear rationale.
"""


# ── Per-question evaluation focus ────────────────────────────────────────────

QUESTION_GUIDANCE: Dict[str, str] = {

    # ── F-1.3 ────────────────────────────────────────────────────────────────
    "F-1.3": """\
EVALUATION FOCUS for F-1.3 (§8.4.1.3):
Judge whether THIS row derives prevention / detection / mitigation
measures where risk is not low.

In SLIKWORKS form sheet terms:
  - "design_prevention_control" populates the prevention measure
    (associated with the Cause)
  - "safety_measure_ids" populates detection / mitigation measures
    (associated with the Detection Control)
  - "recommended_action" populates additional mitigation actions
    (associated with the Detection Control)

Verdict logic for this row:
  - If RPN < 120 / action_priority is "Low" → low risk, measures are
    not strictly required. Pass with rationale noting risk is already low.
  - If RPN >= 120 OR action_priority is "Medium" / "High":
      • At least one of design_prevention_control, safety_measure_ids,
        or recommended_action is populated → pass.
      • All three are empty/missing → fail, citing what to add.
      • Only one populated with weak content → conditionally_pass.

Apply the JUDGEMENT CRITERIA verbatim for the system/HW/SW distinction —
the criteria tell you what TYPE of measure (architectural change,
diagnostic, plausibility check, etc.) is expected for the FMEA type.
""",

    # ── F-2.2 ────────────────────────────────────────────────────────────────
    "F-2.2": """\
EVALUATION FOCUS for F-2.2 (§8.4.2.2):
Judge whether THIS row's consequence is evaluated against the safety
goal/requirement it could violate.

In SLIKWORKS form sheet terms:
  - "system_effect_id" + "system_effect_name" link the failure mode
    to a system-level effect
  - "severity" + "severity_rationale" capture the consequence judgement

Verdict logic for this row:
  - system_effect_id is null/empty → fail (no consequence link).
  - severity is null → fail (no rating).
  - severity_rationale is empty/placeholder ("TBD", "?", one word) →
    fail or conditionally_pass depending on severity value.
  - severity_rationale is substantive AND aligns with the system effect
    description → pass.
  - Severity numeric value seems wildly inconsistent with the system
    effect description (e.g. severity=2 for an effect described as
    "loss of vehicle control") → conditionally_pass with note that
    reviewer should sanity-check the rating.

Apply the type-specific JUDGEMENT CRITERIA. For HW the chain is
"part failure mode → component effect → system effect"; for SW it's
"unit fault → propagated effect → system/vehicle effect"; for System
it's "local → system → vehicle".
""",

    # ── F-3.1 (gated by fmea_type) ───────────────────────────────────────────
    # The fmea_type guard is handled INSIDE the builder (see the F-3.1 branch
    # in build_user_prompt). System/SW rows get a "return n/a" prompt that
    # short-circuits the LLM with a fixed rationale. HW rows get the full
    # evaluation prompt below.
    "F-3.1": """\
EVALUATION FOCUS for F-3.1 (§8.4.3.1) — HW FMEA only:
Judge whether THIS row provides the quantitative data needed for HW
architectural metrics and random HW failure evaluation per ISO 26262-5.

For HW FMEAs every row should have:
  - severity (1-10) with rationale
  - occurrence (1-10) — derived from the failure rate / part failure
    mode distribution
  - detectability (1-10) — derived from the diagnostic coverage of
    safety measures
  - rpn (severity × occurrence × detectability)
  - action_priority

Verdict logic:
  - All four numeric values populated AND rationale present → pass.
  - One or two missing → fail or conditionally_pass depending on which.
  - All numeric values present but rationale empty → conditionally_pass
    (the value is recorded but not justified — reviewer should add).
  - Multiple missing → fail with citation of which values.

DO NOT penalise for missing FMEDA — that's an external work product
SLIKWORKS doesn't track here. The bar is "the quantitative inputs are
populated and rationalised on the row".
""",

    # ── F-3.2 ────────────────────────────────────────────────────────────────
    "F-3.2": """\
EVALUATION FOCUS for F-3.2 (§8.4.3.2):
Judge whether THIS row systematically identifies the fault that could
lead to safety-goal violation, quantitatively.

In SLIKWORKS form sheet terms a row's "quantitative identification"
requires:
  - rpn is populated (severity × occurrence × detectability)
  - All three component ratings are present (severity, occurrence,
    detectability)
  - The cause_description is substantive (not "TBD", not blank)

Verdict logic for this row:
  - rpn null OR any of severity/occurrence/detectability null → fail
    (incomplete quantitative identification).
  - All four values present AND cause_description substantive → pass.
  - Values present but cause_description is a placeholder → conditionally_pass.

Apply the type-specific JUDGEMENT CRITERIA: for HW this is core
activity (every row should be rated); for SW this is generally n/a
(SW faults are systematic, not rate-based); for System this is an
aggregated check.

If this is a SW FMEA row (visible in the row's fmea_type field),
return n/a with rationale "SW FMEA: random failure quantification is
not applicable; software faults are systematic and identified
qualitatively instead."
""",

    # ── F-3.6 — rating consistency across peer rows ──────────────────────────
    "F-3.6": """\
EVALUATION FOCUS for F-3.6 (SLIKWORKS rating consistency):
Judge whether THIS row's severity, occurrence, and detectability ratings
are consistent with peer rows in the same FMEA that share its system
effect, cause, or safety measure set.

Per SLIKWORKS convention:
  - Severity is determined by the system_effect.
    Rows sharing the same system_effect_id should carry the same severity.
  - Occurrence is determined by the cause.
    Rows sharing the same cause_id should carry the same occurrence.
  - Detectability is determined by the safety_measure_ids set.
    Rows sharing the same set of safety measure ids should carry the
    same detectability.

The PEER ROWS sections below list the rows you must compare against,
grouped by dimension. Each peer carries only the rating relevant to its
dimension. For two rows to share a safety-measure set, the sets must be
EQUAL (order-insensitive). Rows with empty sets are peers of other rows
with empty sets.

VERDICT LOGIC (apply per dimension, then combine):

1. SEVERITY (compared against peers in `by_system_effect`):
   - No peers → this dimension passes (nothing to compare).
   - This row's severity is null → fail (cannot judge consistency without
     a rating; cite the missing rating).
   - All peers have the same severity as this row → this dimension passes.
   - Peers differ, AND the rationales (this row's and the peers') explain
     why the difference is legitimate → this dimension conditionally
     passes. Document the inconsistency.
   - Peers differ WITHOUT rationale explaining why → this dimension fails.

2. OCCURRENCE (compared against peers in `by_cause`):
   Same logic as severity. The relevant "rationale" field is
   design_prevention_control (which serves as the occurrence rationale
   in SLIKWORKS — Cause has no separate occurrence_rationale field).

3. DETECTABILITY (compared against peers in `by_safety_measures`):
   Same logic as severity. The relevant rationale is
   detectability_rationale.

OVERALL VERDICT (combine the three dimension verdicts):
  - All three dimensions pass → pass.
  - At least one dimension fails → fail. State which dimension(s) failed
    and which peer row(s) drove the disagreement.
  - No failures, but at least one conditional pass → conditionally pass.
    State which dimension is borderline and why.
  - No peers in ANY dimension → pass with rationale "no peer rows in this
    FMEA share the system effect, cause, or safety measures."

EVIDENCE CITATIONS:
When you cite a disagreement, reference the disagreeing peer's
detection_control_id in your `references` array. Most useful citation
order: this row's detection_control_id first, then 1-2 peers that drive
the verdict. Cite at most 3 entities total.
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
    Build the user prompt for a per-row FMEA verification question.

    Special-cased questions:
      - F-3.1 on System / SW FMEAs: returns a short prompt asking the LLM
        to confirm "n/a" with a fixed rationale. Random-HW-failure
        quantification doesn't apply to System or SW FMEA per ISO 26262.
        We still go through the LLM (rather than synthesising the row
        in the evaluator) so the response is uniformly schema-validated
        and the verdict_schema's "n/a" verdict is emitted normally.
      - F-3.6: peer rows attached by the data loader are rendered into
        the data block so the LLM can compare ratings across rows sharing
        the same system_effect, cause, or safety_measure_ids set.

    Anything else falls through to the standard data + question +
    judgement criteria envelope.
    """

    # ── F-3.1 fmea_type guard ──────────────────────────────────────────────
    # System and SW FMEAs always get n/a for F-3.1. We pass a stripped-down
    # prompt that tells the LLM exactly what the verdict should be, so the
    # structured response is uniform with the rest of the flow.
    if question_id == "F-3.1":
        fmea_type = (row.get("fmea_type") or "").lower()
        if fmea_type in ("system", "sw"):
            type_label = "System" if fmea_type == "system" else "Software"
            data_block = f"""\
THIS IS A FORCED n/a EVALUATION.

The current FMEA is a {type_label} FMEA. ISO 26262 §8.4.3.1 concerns
the quantitative data needed to support hardware architectural metrics
and random hardware failure evaluation per ISO 26262-5. This question
is HW-FMEA-specific:

  - System FMEAs aggregate quantitative inputs from the underlying HW
    FMEAs; quantitative HW-failure evaluation belongs in those HW FMEAs.
  - SW FMEAs concern systematic software faults, not random hardware
    failures, so rate-based quantitative evaluation does not apply.

Return the following verdict:

  verdict: "n/a"
  rationale: "Not applicable to {type_label} FMEA — random hardware
              failure quantification per ISO 26262-5 is HW-FMEA-specific."
  references: [{{"entity_type": "detection_control", "entity_id":
                  "<the row's detection_control_id>"}}]

Row identifier:
  detection_control_id: {row.get('detection_control_id') or ''}
  row_number:           {row.get('row_number') or '—'}
"""
            return wrap_user_prompt(
                question_id=question_id,
                question_text=question_text,
                data_block=data_block,
                judgement_criteria=None,  # n/a path skips criteria — irrelevant here
            )

    # ── Standard per-row evaluation path ───────────────────────────────────

    # Format the safety measures list inline since the names matter more
    # to the LLM than the IDs alone.
    sm_ids   = row.get("safety_measure_ids") or []
    sm_names = row.get("safety_measure_names") or []
    if sm_ids:
        sm_lines = [
            f"    - {sm_id}: {name}"
            for sm_id, name in zip(sm_ids, sm_names)
        ]
        sm_block = "\n".join(sm_lines)
    else:
        sm_block = "    (no safety measures linked to this detection control)"

    # Format rationales with a clear visual delimiter so empty rationales
    # are obvious to the LLM.
    def _show(v: Any) -> str:
        if v is None:
            return "(missing)"
        s = str(v).strip()
        return s if s else "(empty)"

    data_block = f"""\
{PER_ROW_CONVENTIONS}

────────────────────────────────────────────────────────────────────
FMEA CONTEXT:
  FMEA type:    {row.get('fmea_type') or '—'}
  Row number:   {row.get('row_number') or '—'}

────────────────────────────────────────────────────────────────────
COMPONENT:
  id:          {row.get('component_id') or '—'}
  name:        {row.get('component_name') or '—'}
  type:        {row.get('component_type') or '—'}

FAILURE MODE:
  id:          {row.get('failure_mode_id') or '—'}
  name:        {row.get('failure_mode') or '—'}
  description: {_show(row.get('failure_mode_description'))}

EFFECT (drives severity):
  id:                 {row.get('effect_id') or '—'}
  system_effect_id:   {row.get('system_effect_id') or '—'}
  system_effect_name: {row.get('system_effect_name') or '—'}
  severity:           {_show(row.get('severity'))}
  severity_rationale: {_show(row.get('severity_rationale'))}

CAUSE (drives occurrence):
  id:                          {row.get('cause_id') or '—'}
  description:                 {_show(row.get('cause_description'))}
  occurrence:                  {_show(row.get('occurrence'))}
  design_prevention_control:   {_show(row.get('design_prevention_control'))}
    (NOTE: design_prevention_control serves as the occurrence rationale
     in SLIKWORKS — Cause has no separate occurrence_rationale field.)

DETECTION CONTROL (drives detectability):
  id:                          {row.get('detection_control_id') or '—'}
  name:                        {_show(row.get('detection_control_name'))}
  safety_measures (by id and name):
{sm_block}
  detectability:               {_show(row.get('detectability'))}
  detectability_rationale:     {_show(row.get('detectability_rationale'))}

RISK:
  rpn:                  {_show(row.get('rpn'))}
  action_priority:      {_show(row.get('action_priority'))}
  status:               {_show(row.get('status'))}
  recommended_action:   {_show(row.get('recommended_action'))}
"""

    # ── F-3.6 peer-row data ────────────────────────────────────────────────
    # Peer rows are only relevant to F-3.6. Other LLM per-row questions
    # ignore the peers dict on the row even though the data loader populates
    # it; rendering peers for them would just waste tokens.
    if question_id == "F-3.6":
        data_block += _render_peer_rows(row)

    guidance = QUESTION_GUIDANCE.get(question_id, "")
    if guidance:
        data_block = data_block + "\n" + guidance

    return wrap_user_prompt(
        question_id=question_id,
        question_text=question_text,
        data_block=data_block,
        judgement_criteria=judgement_criteria,
    )


# ── F-3.6 peer rendering helper ──────────────────────────────────────────────

def _render_peer_rows(row: Dict[str, Any]) -> str:
    """
    Render the peers dict (attached by FmeaDataLoader.load_per_row_rows)
    as three text blocks: by_system_effect, by_cause, by_safety_measures.

    Empty peer lists are shown explicitly with "(no peers)" so the LLM
    doesn't second-guess whether the data is missing vs. genuinely empty.
    """
    peers = row.get("peers") or {}
    se_peers    = peers.get("by_system_effect")    or []
    cause_peers = peers.get("by_cause")            or []
    sm_peers    = peers.get("by_safety_measures")  or []

    def _fmt_severity_peer(p: Dict[str, Any]) -> str:
        return (
            f"    Row {p.get('row_number') or '—'} "
            f"[{p.get('component_name', '—')} / {p.get('failure_mode', '—')}]: "
            f"severity={p.get('severity')!s}, "
            f"rationale={p.get('severity_rationale') or '(empty)'}"
        )

    def _fmt_occurrence_peer(p: Dict[str, Any]) -> str:
        return (
            f"    Row {p.get('row_number') or '—'} "
            f"[{p.get('component_name', '—')} / {p.get('failure_mode', '—')}]: "
            f"occurrence={p.get('occurrence')!s}, "
            f"dpc={p.get('design_prevention_control') or '(empty)'}"
        )

    def _fmt_detectability_peer(p: Dict[str, Any]) -> str:
        return (
            f"    Row {p.get('row_number') or '—'} "
            f"[{p.get('component_name', '—')} / {p.get('failure_mode', '—')}]: "
            f"detectability={p.get('detectability')!s}, "
            f"rationale={p.get('detectability_rationale') or '(empty)'}"
        )

    se_block = (
        "\n".join(_fmt_severity_peer(p) for p in se_peers)
        if se_peers else "    (no peers — no other row shares this row's system_effect_id)"
    )
    cause_block = (
        "\n".join(_fmt_occurrence_peer(p) for p in cause_peers)
        if cause_peers else "    (no peers — no other row shares this row's cause_id)"
    )
    sm_block = (
        "\n".join(_fmt_detectability_peer(p) for p in sm_peers)
        if sm_peers else "    (no peers — no other row shares this row's safety_measure_ids set)"
    )

    return f"""

────────────────────────────────────────────────────────────────────
PEER ROWS FOR RATING CONSISTENCY (F-3.6 only):

This row's severity, occurrence, and detectability should each be
consistent with the peer rows below in their respective dimensions.

BY SYSTEM EFFECT (severity comparison):
  Peers sharing system_effect_id={row.get('system_effect_id') or '—'}:
{se_block}

BY CAUSE (occurrence comparison):
  Peers sharing cause_id={row.get('cause_id') or '—'}:
{cause_block}

BY SAFETY MEASURES (detectability comparison):
  Peers sharing safety_measure_ids={row.get('safety_measure_ids') or []}:
{sm_block}
"""