# app/services/verification_templates/iso26262/fmea/fmea.py

"""
Verification template for ISO 26262 FMEA.

Criterion + question numbering
------------------------------
SLIKWORKS uses its own numbering scheme rather than the raw ISO clause IDs:

    F-1, F-2, ... F-5         Criteria
    F-N.1, F-N.2, ...         Questions within criterion N

The ISO clause reference is preserved IN THE QUESTION TEXT (each question
starts with "ISO 26262 §X.Y.Z.W —") so reviewers can still trace verdicts
back to the standard during an audit. The internal IDs are easier to
remember and reference in code, prompts, and review reports.

Counts (chunk C):
  - F-1: 7 questions  (General requirements §8.4.1.1-7)
  - F-2: 4 questions  (Qualitative analyses §8.4.2.1-4)
  - F-3: 6 questions  (Quantitative analyses §8.4.3.1-5 + F-3.6 rating consistency)
  - F-4: 4 questions  (Formal aspects — document quality §10.4.3 a-d)
  - F-5: 5 questions  (Formal aspects — document metadata §10.4.5 a-e)
  - Total: 26 questions

Scope assignments (chunk C)
---------------------------
F-1.1 / F-1.6 / F-1.7   → whole_document (LLM)
F-1.2                    → per_row (deterministic: RPN<120 AND action_priority="Low")
F-1.3                    → per_row (LLM)
F-1.4 / F-1.5            → manual_only (reviewer-judged)
F-2.1                    → per_component (deterministic: ≥1 failure mode)
F-2.2                    → per_row (LLM)
F-2.3                    → whole_document (LLM)
F-2.4                    → per_row (deterministic: RPN<120 AND action_priority="Low")
F-3.1                    → per_row (LLM, n/a for System/SW via per-row builder)
F-3.2                    → per_row (LLM)
F-3.3                    → per_row (deterministic: RPN<120 AND action_priority="Low")
F-3.4                    → manual_only (n/a for all FMEA types in current SLIKWORKS scope)
F-3.5                    → per_row (deterministic: three rationales populated)
F-3.6 (NEW)              → per_row (LLM — rating consistency across rows)
F-4.* / F-5.*            → whole_document (LLM, formal aspects)

FMEA type parameter
-------------------
ISO 26262 prescribes the same questions for System FMEA, HW FMEA, and SW
FMEA, but the judgement criteria differ per FMEA type. `get_criteria(fmea_type)`
returns the appropriate seed for the FMEA being reviewed. The fmea_type
comes from the FMEA analysis document itself — the create-review route
fetches the FMEA by analysis_id and passes its fmeaType field to this
builder.

Judgement criteria
------------------
Each question is seeded with built-in judgement criteria from
`builtin_criteria_fmea.py`, keyed by (question_id, fmea_type). For
deterministic questions, the criteria bullets describe the deterministic
rule in plain English so reviewers see what the check does and can
recognize the LLM is NOT involved. For manual_only questions, the
criteria seed guides reviewers when judging manually.

Snapshot fields
---------------
Per-row and per-component questions declare the entity fields that drive
staleness detection. The actual snapshot values are populated by the
FmeaDataLoader's per_row/per_component row builders (see
app/evaluator/data_loaders/fmea.py); these declarations just record what
the template considers significant for the staleness diff in case the
evaluator ever needs to consult the template-side declaration.
"""

from typing import List

from app.models.verification_review import (
    TemplateCriterion,
    TemplateQuestion,
)
from app.services.verification_templates.iso26262.fmea.builtin_criteria_fmea import (
    get_builtin_criteria_fmea,
)


# ── Snapshot field declarations ──────────────────────────────────────────────
#
# These mirror the snapshot dicts the FmeaDataLoader writes onto each row.
# Field names are camelCase to match the Mongo storage convention; staleness
# diffs compare by these exact keys.

_PER_ROW_SNAPSHOT_FIELDS = [
    "componentName",
    "failureMode",
    "systemEffectId",
    "severity",
    "severityRationale",
    "causeId",
    "occurrence",
    "designPreventionControl",
    "safetyMeasureIds",
    "detectability",
    "detectabilityRationale",
    "rpn",
    "actionPriority",
]

_PER_COMPONENT_SNAPSHOT_FIELDS = [
    "componentName",
    "componentType",
    "failureModesCount",
]


def get_criteria(fmea_type: str) -> List[TemplateCriterion]:
    """
    Return the 5 criteria + 26 questions for ISO 26262 FMEA verification,
    with judgement criteria seeded from the (question_id, fmea_type) entry
    in builtin_criteria_fmea.

    Args:
        fmea_type: One of "system" | "hw" | "sw". Resolved from the FMEA
                   document's fmeaType field at review-create time.

    Raises ValueError (via get_builtin_criteria_fmea) if fmea_type is
    invalid.
    """
    # Local helper to keep the per-question call site short. Captures
    # fmea_type once for the whole template build.
    def _crit(qid: str) -> List[str]:
        return get_builtin_criteria_fmea(qid, fmea_type)

    return [

        # ── F-1: General requirements (ISO 26262 §8.4.1.x) ───────────────────
        TemplateCriterion(
            criterion_id="F-1",
            name="General Requirements",
            description="ISO 26262 §8.4.1 — overarching requirements on the "
                        "FMEA work product: standards used, compliance with "
                        "safety goals, derivation of measures, feedback to "
                        "HARA, fault models, test cases.",
            questions=[
                TemplateQuestion(
                    question_id="F-1.1",
                    text="ISO 26262 §8.4.1.1 — Are the safety analyses performed "
                         "in accordance with appropriate standards or guidelines?",
                    scope="whole_document",
                    snapshot_fields=[],
                    judgement_criteria=_crit("F-1.1"),
                ),
                # F-1.2 → per_row, DETERMINISTIC.
                # No LLM call — service.py routes this to fmea_deterministic_checks.
                # The criteria bullets describe what the check does.
                TemplateQuestion(
                    question_id="F-1.2",
                    text="ISO 26262 §8.4.1.2 — Do the results clearly indicate "
                         "whether each relevant safety goal or safety requirement "
                         "is complied with or not?",
                    scope="per_row",
                    snapshot_fields=list(_PER_ROW_SNAPSHOT_FIELDS),
                    judgement_criteria=_crit("F-1.2"),
                ),
                # F-1.3 → per_row, LLM-evaluated. The per_row prompt builder
                # (chunk D) gets called for every detection control row.
                TemplateQuestion(
                    question_id="F-1.3",
                    text="ISO 26262 §8.4.1.3 — Where a safety goal or requirement "
                         "is not complied with, are the results used to derive "
                         "prevention, detection, or effect-mitigation measures "
                         "for the faults/failures causing the violation?",
                    scope="per_row",
                    snapshot_fields=list(_PER_ROW_SNAPSHOT_FIELDS),
                    judgement_criteria=_crit("F-1.3"),
                ),
                # F-1.4 → manual_only. Reviewer judges whether measures are
                # implemented per Part 4/5/6. SLIKWORKS doesn't yet read those
                # external work products, so no auto-evaluation is possible.
                TemplateQuestion(
                    question_id="F-1.4",
                    text="ISO 26262 §8.4.1.4 — Are the derived measures "
                         "implemented as part of product development at the "
                         "system, hardware, or software level per ISO 26262-4, "
                         "-5, or -6 respectively?",
                    scope="manual_only",
                    snapshot_fields=[],
                    judgement_criteria=_crit("F-1.4"),
                ),
                # F-1.5 → manual_only. Future enhancement: link System Effects
                # to HAZOP-mapped hazards once SLIKWORKS supports HAZOP-from-FMEA
                # uploads. Until then reviewers judge manually.
                TemplateQuestion(
                    question_id="F-1.5",
                    text="ISO 26262 §8.4.1.5 — Are newly identified hazards "
                         "(found during the analyses) not covered by an existing "
                         "safety goal fed back into the HARA and evaluated under "
                         "change management per ISO 26262-8?",
                    scope="manual_only",
                    snapshot_fields=[],
                    judgement_criteria=_crit("F-1.5"),
                ),
                TemplateQuestion(
                    question_id="F-1.6",
                    text="ISO 26262 §8.4.1.6 — Are the fault models used "
                         "consistent with the relevant development subphase "
                         "(e.g. HW design, evaluation of architectural metrics, "
                         "evaluation of safety-goal violations due to random HW "
                         "failures per ISO 26262-5)?",
                    scope="whole_document",
                    snapshot_fields=[],
                    judgement_criteria=_crit("F-1.6"),
                ),
                TemplateQuestion(
                    question_id="F-1.7",
                    text="ISO 26262 §8.4.1.7 — Is the need for additional "
                         "safety-related test cases determined using the fault "
                         "models and the results of the safety analyses?",
                    scope="whole_document",
                    snapshot_fields=[],
                    judgement_criteria=_crit("F-1.7"),
                ),
            ],
        ),

        # ── F-2: Qualitative safety analyses (§8.4.2.x) ──────────────────────
        TemplateCriterion(
            criterion_id="F-2",
            name="Qualitative Safety Analyses",
            description="ISO 26262 §8.4.2 — systematic identification of "
                        "faults, consequence evaluation, cause identification, "
                        "and surfacing of safety-concept weaknesses including "
                        "latent / multiple-point / common-cause / cascading "
                        "failures.",
            questions=[
                # F-2.1 → per_component, DETERMINISTIC.
                # Pass iff every architecture component has ≥1 failure mode
                # in the form sheet.
                TemplateQuestion(
                    question_id="F-2.1",
                    text="ISO 26262 §8.4.2.1 — Do the qualitative analyses "
                         "systematically identify faults/failures that could "
                         "violate safety goals or requirements, originating in "
                         "(a) the item/element itself, (b) its interaction "
                         "with other items/elements, and (c) its usage?",
                    scope="per_component",
                    snapshot_fields=list(_PER_COMPONENT_SNAPSHOT_FIELDS),
                    judgement_criteria=_crit("F-2.1"),
                ),
                # F-2.2 → per_row, LLM-evaluated.
                TemplateQuestion(
                    question_id="F-2.2",
                    text="ISO 26262 §8.4.2.2 — Is the consequence of each "
                         "identified fault evaluated to determine its potential "
                         "to violate a safety goal or safety requirement?",
                    scope="per_row",
                    snapshot_fields=list(_PER_ROW_SNAPSHOT_FIELDS),
                    judgement_criteria=_crit("F-2.2"),
                ),
                TemplateQuestion(
                    question_id="F-2.3",
                    text="ISO 26262 §8.4.2.3 — Are the causes of each "
                         "identified fault identified?",
                    scope="whole_document",
                    snapshot_fields=[],
                    judgement_criteria=_crit("F-2.3"),
                ),
                # F-2.4 → per_row, DETERMINISTIC.
                # Shares the RPN<120 AND action_priority="Low" rule with F-1.2
                # and F-3.3. fmea_deterministic_checks dispatches all three
                # through the same helper.
                TemplateQuestion(
                    question_id="F-2.4",
                    text="ISO 26262 §8.4.2.4 — Do the analyses identify "
                         "(or support identification of) potential "
                         "safety-concept weaknesses, including ineffective "
                         "safety mechanisms and the handling of latent faults, "
                         "multiple-point faults, common-cause failures and "
                         "cascading failures?",
                    scope="per_row",
                    snapshot_fields=list(_PER_ROW_SNAPSHOT_FIELDS),
                    judgement_criteria=_crit("F-2.4"),
                ),
            ],
        ),

        # ── F-3: Quantitative safety analyses (§8.4.3.x + chunk-C F-3.6) ─────
        TemplateCriterion(
            criterion_id="F-3",
            name="Quantitative Safety Analyses",
            description="ISO 26262 §8.4.3 — quantitative data for HW "
                        "architectural metrics, systematic identification "
                        "of fault contributors, weakness ranking, timing "
                        "intervals, and level-of-detail justification. "
                        "Includes SLIKWORKS-specific F-3.6 (rating "
                        "consistency across rows).",
            questions=[
                # F-3.1 → per_row, LLM-evaluated WITH fmea_type guard.
                # System and SW FMEAs always emit one n/a row (random HW
                # failure analysis is HW-specific). HW FMEAs get real per-row
                # verdicts. The fmea_type check lives in the per_row prompt
                # builder (chunk D).
                TemplateQuestion(
                    question_id="F-3.1",
                    text="ISO 26262 §8.4.3.1 — Where quantitative analyses "
                         "apply, do they provide the quantitative data needed "
                         "to support the hardware architectural metrics and "
                         "the evaluation of safety-goal violations due to "
                         "random HW failures per ISO 26262-5?",
                    scope="per_row",
                    snapshot_fields=list(_PER_ROW_SNAPSHOT_FIELDS),
                    judgement_criteria=_crit("F-3.1"),
                ),
                # F-3.2 → per_row, LLM-evaluated.
                TemplateQuestion(
                    question_id="F-3.2",
                    text="ISO 26262 §8.4.3.2 — Do the quantitative analyses "
                         "systematically identify the faults/failures that "
                         "could lead to violation of safety goals or "
                         "requirements?",
                    scope="per_row",
                    snapshot_fields=list(_PER_ROW_SNAPSHOT_FIELDS),
                    judgement_criteria=_crit("F-3.2"),
                ),
                # F-3.3 → per_row, DETERMINISTIC (shares the RPN/action_priority
                # check with F-1.2 and F-2.4).
                TemplateQuestion(
                    question_id="F-3.3",
                    text="ISO 26262 §8.4.3.3 — Are potential safety-concept "
                         "weaknesses, including ineffective safety mechanisms, "
                         "evaluated and ranked quantitatively?",
                    scope="per_row",
                    snapshot_fields=list(_PER_ROW_SNAPSHOT_FIELDS),
                    judgement_criteria=_crit("F-3.3"),
                ),
                # F-3.4 → manual_only. Diagnostic test interval, emergency-
                # operation interval, and fault-detection-to-repair time are
                # not tracked in SLIKWORKS at present, so this question can't
                # be auto-evaluated. Reviewer marks manually (typically n/a
                # for current SLIKWORKS scope, but kept editable in case
                # external timing data is supplied).
                TemplateQuestion(
                    question_id="F-3.4",
                    text="ISO 26262 §8.4.3.4 — Do the quantitative analyses "
                         "account for the diagnostic test interval, the "
                         "emergency operation interval, and the time between "
                         "fault detection and repair?",
                    scope="manual_only",
                    snapshot_fields=[],
                    judgement_criteria=_crit("F-3.4"),
                ),
                # F-3.5 → per_row, DETERMINISTIC.
                # Pass iff severity_rationale, design_prevention_control, and
                # detectability_rationale are all populated.
                TemplateQuestion(
                    question_id="F-3.5",
                    text="ISO 26262 §8.4.3.5 — Where qualitative analyses "
                         "are used to support compliance with quantitative "
                         "requirements, is the level of detail chosen "
                         "appropriately?",
                    scope="per_row",
                    snapshot_fields=list(_PER_ROW_SNAPSHOT_FIELDS),
                    judgement_criteria=_crit("F-3.5"),
                ),
                # F-3.6 — NEW (chunk C). Rating consistency check.
                # Per-row LLM. The per_row prompt builder (chunk E) passes
                # peer rows (rows sharing the same system_effect_id /
                # cause_id / safety_measure_ids) along with the current row
                # so the LLM can flag inconsistent severity / occurrence /
                # detectability ratings.
                TemplateQuestion(
                    question_id="F-3.6",
                    text="SLIKWORKS rating consistency — Are the severity, "
                         "occurrence, and detectability ratings consistent "
                         "across the FMEA? Severity derives from system "
                         "effect, occurrence from cause, and detectability "
                         "from the safety mechanism, so rows sharing those "
                         "elements should carry compatible ratings.",
                    scope="per_row",
                    snapshot_fields=list(_PER_ROW_SNAPSHOT_FIELDS),
                    judgement_criteria=_crit("F-3.6"),
                ),
            ],
        ),

        # ── F-4: Formal aspects — Document quality (§10.4.3) ─────────────────
        TemplateCriterion(
            criterion_id="F-4",
            name="Formal Aspects — Document Quality",
            description="The FMEA work product shall meet ISO 26262-8 §10.4.3 "
                        "document quality requirements.",
            questions=[
                TemplateQuestion(
                    question_id="F-4.1",
                    text="ISO 26262 §10.4.3-a — The document is precise and "
                         "concise.",
                    scope="whole_document",
                    snapshot_fields=[],
                    judgement_criteria=_crit("F-4.1"),
                ),
                TemplateQuestion(
                    question_id="F-4.2",
                    text="ISO 26262 §10.4.3-b — The document is structured "
                         "in a clear manner.",
                    scope="whole_document",
                    snapshot_fields=[],
                    judgement_criteria=_crit("F-4.2"),
                ),
                TemplateQuestion(
                    question_id="F-4.3",
                    text="ISO 26262 §10.4.3-c — The document is easy to "
                         "understand by the intended users.",
                    scope="whole_document",
                    snapshot_fields=[],
                    judgement_criteria=_crit("F-4.3"),
                ),
                TemplateQuestion(
                    question_id="F-4.4",
                    text="ISO 26262 §10.4.3-d — The document is maintainable.",
                    scope="whole_document",
                    snapshot_fields=[],
                    judgement_criteria=_crit("F-4.4"),
                ),
            ],
        ),

        # ── F-5: Formal aspects — Document metadata (§10.4.5) ────────────────
        TemplateCriterion(
            criterion_id="F-5",
            name="Formal Aspects — Document Metadata",
            description="Each work product shall meet ISO 26262-8 §10.4.5 "
                        "metadata requirements.",
            questions=[
                TemplateQuestion(
                    question_id="F-5.1",
                    text="ISO 26262 §10.4.5-a — The document has a title, "
                         "referring to the scope of the content.",
                    scope="whole_document",
                    snapshot_fields=[],
                    judgement_criteria=_crit("F-5.1"),
                ),
                TemplateQuestion(
                    question_id="F-5.2",
                    text="ISO 26262 §10.4.5-b — The document identifies the "
                         "author and approver.",
                    scope="whole_document",
                    snapshot_fields=[],
                    judgement_criteria=_crit("F-5.2"),
                ),
                TemplateQuestion(
                    question_id="F-5.3",
                    text="ISO 26262 §10.4.5-c — The document has unique "
                         "identification of each different revision (version) "
                         "of a document.",
                    scope="whole_document",
                    snapshot_fields=[],
                    judgement_criteria=_crit("F-5.3"),
                ),
                TemplateQuestion(
                    question_id="F-5.4",
                    text="ISO 26262 §10.4.5-d — The document has a change "
                         "history.",
                    scope="whole_document",
                    snapshot_fields=[],
                    judgement_criteria=_crit("F-5.4"),
                ),
                TemplateQuestion(
                    question_id="F-5.5",
                    text="ISO 26262 §10.4.5-e — The document has a status.",
                    scope="whole_document",
                    snapshot_fields=[],
                    judgement_criteria=_crit("F-5.5"),
                ),
            ],
        ),
    ]