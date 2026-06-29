# app/services/verification_templates/iso26262/hara.py

"""
Verification template for ISO 26262 HARA.

Criterion + question numbering
------------------------------
SLIKWORKS uses its own numbering scheme rather than the raw ISO clause IDs:

    C-1, C-2, ... C-7        Criteria
    C-N.1, C-N.2, ...         Questions within criterion N

The ISO clause reference is preserved IN THE QUESTION TEXT (each question
starts with "ISO 26262 §X.Y.Z.W —") so reviewers can still trace verdicts
back to the standard during an audit. The internal IDs are easier to
remember and reference in code, prompts, and review reports.

Counts:
  - C-1: 1 question  (situation analysis)
  - C-2: 4 questions (hazard identification)
  - C-3: 5 questions (classification)
  - C-4: 6 questions (ASIL + safety goals)
  - C-5: 1 question  (verification)
  - C-6: 4 questions (formal aspects — document quality)
  - C-7: 5 questions (formal aspects — metadata)
  - Total: 26 questions, all whole_document- or per-entity-scoped (no
    manual_only — formal-aspect questions are evaluated by the LLM with
    reviewer override available inline)

Judgement criteria
------------------
Each question is seeded with built-in judgement criteria from
`builtin_criteria.py` (canonical ISO 26262 HARA criteria). These bullets
are copied into each new review at create time and may be edited per-review
without affecting other reviews. Empty list (e.g. C-1.1) means no built-in
criteria; users can add their own.

Field naming convention
-----------------------
snapshot_fields use the camelCase keys that the data_loader writes into each
row's `snapshot` dict. These keys are NOT the same as the underlying MongoDB
field names (which are snake_case).
"""

from typing import List
from app.models.verification_review import (
    TemplateCriterion,
    TemplateQuestion,
)
from app.services.verification_templates.iso26262.hara.builtin_criteria import (
    get_builtin_criteria,
)


# ── Snapshot field sets (named for reuse) ────────────────────────────────────

_HAZARD_SNAPSHOT       = ["name", "description"]

_SCENARIO_SNAPSHOT     = ["name", "description", "operatingMode", "exposure",
                          "exposureRationale", "correctUse", "incorrectUse"]

_EXPOSURE_SNAPSHOT     = ["exposure", "exposureRationale"]

_RISK_ASSESS_BASE      = ["hazardId", "scenarioId", "hazardousEvent"]

_RISK_ASSESS_CLASS     = ["severity", "severityRationale",
                          "controllability", "controllabilityRationale"]

_RISK_ASSESS_ALL_CLASS = _RISK_ASSESS_BASE + _RISK_ASSESS_CLASS + [
                          "exposure", "exposureRationale", "asil"]

_SAFETY_GOAL_SNAPSHOT  = ["name", "description", "asil",
                          "safeState", "operatingMode"]


# ── Criteria ─────────────────────────────────────────────────────────────────

def get_criteria() -> List[TemplateCriterion]:
    """Return the 7 criteria + 26 questions for ISO 26262 HARA verification."""
    return [

        # ── C-1: Situation Analysis ──────────────────────────────────────────
        TemplateCriterion(
            criterion_id="C-1",
            name="Situation Analysis",
            description="Operational situations and operating modes in which the item's "
                        "malfunctioning behaviour will result in a hazardous event.",
            questions=[
                TemplateQuestion(
                    question_id="C-1.1",
                    text="ISO 26262 §7.4.2.1.1 — Are the operational situations and operating "
                         "modes described, in which an item's malfunctioning behaviour will "
                         "result in a hazardous event? (for cases when the vehicle is correctly "
                         "used and when it is incorrectly used in a foreseeable way)",
                    scope="per_scenario",
                    snapshot_fields=_SCENARIO_SNAPSHOT,
                    judgement_criteria=get_builtin_criteria("C-1.1"),
                ),
            ],
        ),

        # ── C-2: Hazard Identification ───────────────────────────────────────
        TemplateCriterion(
            criterion_id="C-2",
            name="Hazard Identification",
            description="Systematic identification of hazards and hazardous events.",
            questions=[
                TemplateQuestion(
                    question_id="C-2.1",
                    text="ISO 26262 §7.4.2.2.1 — Are all hazards determined systematically by "
                         "using adequate techniques?",
                    scope="whole_document",
                    snapshot_fields=[],
                    judgement_criteria=get_builtin_criteria("C-2.1"),
                ),
                TemplateQuestion(
                    question_id="C-2.2",
                    text="ISO 26262 §7.4.2.2.2 — Are all hazards defined in terms of the "
                         "conditions or behaviour that can be observed at the vehicle level?",
                    scope="per_hazard",
                    snapshot_fields=_HAZARD_SNAPSHOT,
                    judgement_criteria=get_builtin_criteria("C-2.2"),
                ),
                TemplateQuestion(
                    question_id="C-2.3",
                    text="ISO 26262 §7.4.2.2.3 — Are all hazardous events determined for "
                         "relevant combinations of operational situations and hazards?",
                    scope="per_risk_assessment",
                    snapshot_fields=_RISK_ASSESS_BASE,
                    judgement_criteria=get_builtin_criteria("C-2.3"),
                ),
                TemplateQuestion(
                    question_id="C-2.4",
                    text="ISO 26262 §7.4.2.2.4 — Are the consequences of hazardous events "
                         "identified?",
                    scope="per_risk_assessment",
                    snapshot_fields=_RISK_ASSESS_BASE,
                    judgement_criteria=get_builtin_criteria("C-2.4"),
                ),
            ],
        ),

        # ── C-3: Classification of Hazardous Events ──────────────────────────
        TemplateCriterion(
            criterion_id="C-3",
            name="Classification of Hazardous Events",
            description="Severity, exposure, and controllability classification.",
            questions=[
                TemplateQuestion(
                    question_id="C-3.1",
                    text="ISO 26262 §7.4.3.1 — Are all hazardous events classified?",
                    scope="per_risk_assessment",
                    snapshot_fields=_RISK_ASSESS_ALL_CLASS,
                    judgement_criteria=get_builtin_criteria("C-3.1"),
                ),
                TemplateQuestion(
                    question_id="C-3.2",
                    text="ISO 26262 §7.4.3.2 — Is the severity estimated for each hazardous "
                         "event? Severity shall be assigned to one of the severity classes.",
                    scope="per_risk_assessment",
                    snapshot_fields=_RISK_ASSESS_BASE + ["severity", "severityRationale"],
                    judgement_criteria=get_builtin_criteria("C-3.2"),
                ),
                TemplateQuestion(
                    question_id="C-3.3",
                    text="ISO 26262 §7.4.3.4 — Is the probability of exposure estimated for "
                         "each hazardous event? The probability of exposure shall be assigned "
                         "to one of the probability classes.",
                    scope="per_scenario",
                    snapshot_fields=["name"] + _EXPOSURE_SNAPSHOT,
                    judgement_criteria=get_builtin_criteria("C-3.3"),
                ),
                TemplateQuestion(
                    question_id="C-3.4",
                    text="ISO 26262 §7.4.3.5 — The number of vehicles equipped with the item "
                         "shall not be considered when estimating the probability of exposure.",
                    scope="per_scenario",
                    snapshot_fields=["name"] + _EXPOSURE_SNAPSHOT,
                    judgement_criteria=get_builtin_criteria("C-3.4"),
                ),
                TemplateQuestion(
                    question_id="C-3.5",
                    text="ISO 26262 §7.4.3.7 — Is the controllability estimated for each "
                         "hazardous event? The controllability shall be assigned to one of "
                         "the controllability classes.",
                    scope="per_risk_assessment",
                    snapshot_fields=_RISK_ASSESS_BASE + ["controllability", "controllabilityRationale"],
                    judgement_criteria=get_builtin_criteria("C-3.5"),
                ),
            ],
        ),

        # ── C-4: ASIL Determination and Safety Goals ─────────────────────────
        TemplateCriterion(
            criterion_id="C-4",
            name="Determination of ASIL and Safety Goals",
            description="ASIL determination from S, E, C and assignment of safety goals.",
            questions=[
                TemplateQuestion(
                    question_id="C-4.1",
                    text="ISO 26262 §7.4.4.1 — Are all ASIL-ratings determined for each "
                         "hazardous event using the parameters \"severity\", \"probability of "
                         "exposure\", and \"controllability\"?",
                    scope="per_risk_assessment",
                    snapshot_fields=_RISK_ASSESS_ALL_CLASS,
                    judgement_criteria=get_builtin_criteria("C-4.1"),
                ),
                TemplateQuestion(
                    question_id="C-4.2",
                    text="ISO 26262 §7.4.4.2 — Is it ensured that the chosen level of detail "
                         "of the list of operational situations does not lead to an "
                         "inappropriate lowering of the ASIL of the corresponding safety goals?",
                    scope="whole_document",
                    snapshot_fields=[],
                    judgement_criteria=get_builtin_criteria("C-4.2"),
                ),
                TemplateQuestion(
                    question_id="C-4.3",
                    text="ISO 26262 §7.4.4.3 — Are the safety goals determined for each "
                         "hazardous event with an ASIL evaluated in the hazard analysis? If "
                         "similar safety goals are determined, these may be combined into one "
                         "safety goal.",
                    scope="per_risk_assessment",
                    snapshot_fields=_RISK_ASSESS_BASE + ["asil", "safetyGoal", "safetyGoalId"],
                    judgement_criteria=get_builtin_criteria("C-4.3"),
                ),
                TemplateQuestion(
                    question_id="C-4.4",
                    text="ISO 26262 §7.4.4.4 — Are all ASILs assigned to the corresponding "
                         "safety goal? If similar safety goals are combined into a single one, "
                         "the highest ASIL shall be assigned to the combined safety goal.",
                    scope="per_safety_goal",
                    snapshot_fields=_SAFETY_GOAL_SNAPSHOT,
                    judgement_criteria=get_builtin_criteria("C-4.4"),
                ),
                TemplateQuestion(
                    question_id="C-4.5",
                    text="ISO 26262 §7.4.4.5 — If a safety goal can be achieved by "
                         "transitioning to, or by maintaining, one or more safe states, then "
                         "the corresponding safe state(s) shall be specified.",
                    scope="per_safety_goal",
                    snapshot_fields=_SAFETY_GOAL_SNAPSHOT,
                    judgement_criteria=get_builtin_criteria("C-4.5"),
                ),
                TemplateQuestion(
                    question_id="C-4.6",
                    text="ISO 26262 §7.4.4.6 — The safety goals together with their ASIL "
                         "shall be specified in accordance with ISO 26262-8, Clause 6 "
                         "(Sheet: Safety Goal Spec.).",
                    scope="whole_document",
                    snapshot_fields=[],
                    judgement_criteria=get_builtin_criteria("C-4.6"),
                ),
            ],
        ),

        # ── C-5: Verification of the HARA ────────────────────────────────────
        TemplateCriterion(
            criterion_id="C-5",
            name="Verification",
            description="Verification of completeness, compliance, and consistency.",
            questions=[
                TemplateQuestion(
                    question_id="C-5.1",
                    text="ISO 26262 §7.4.5.1 — Are the hazard analysis, risk assessment and "
                         "the safety goals verified to show their: completeness with regard to "
                         "situations and hazards; compliance with the item definition; "
                         "consistency with related hazard analyses and risk assessments; "
                         "consistency of the assigned ASILs with the corresponding hazardous "
                         "events?",
                    scope="whole_document",
                    snapshot_fields=[],
                    judgement_criteria=get_builtin_criteria("C-5.1"),
                ),
            ],
        ),

        # ── C-6: Formal Aspects — Document Quality ───────────────────────────
        TemplateCriterion(
            criterion_id="C-6",
            name="Formal Aspects — Document Quality",
            description="The HARA work product shall meet ISO 26262-8 §10.4.3 document quality.",
            questions=[
                TemplateQuestion(
                    question_id="C-6.1",
                    text="ISO 26262 §10.4.3-a — The document is precise and concise.",
                    scope="whole_document",
                    snapshot_fields=[],
                    judgement_criteria=get_builtin_criteria("C-6.1"),
                ),
                TemplateQuestion(
                    question_id="C-6.2",
                    text="ISO 26262 §10.4.3-b — The document is structured in a clear manner.",
                    scope="whole_document",
                    snapshot_fields=[],
                    judgement_criteria=get_builtin_criteria("C-6.2"),
                ),
                TemplateQuestion(
                    question_id="C-6.3",
                    text="ISO 26262 §10.4.3-c — The document is easy to understand by the "
                         "intended users.",
                    scope="whole_document",
                    snapshot_fields=[],
                    judgement_criteria=get_builtin_criteria("C-6.3"),
                ),
                TemplateQuestion(
                    question_id="C-6.4",
                    text="ISO 26262 §10.4.3-d — The document is maintainable.",
                    scope="whole_document",
                    snapshot_fields=[],
                    judgement_criteria=get_builtin_criteria("C-6.4"),
                ),
            ],
        ),

        # ── C-7: Formal Aspects — Document Metadata ──────────────────────────
        TemplateCriterion(
            criterion_id="C-7",
            name="Formal Aspects — Document Metadata",
            description="Each work product shall meet ISO 26262-8 §10.4.5 metadata requirements.",
            questions=[
                TemplateQuestion(
                    question_id="C-7.1",
                    text="ISO 26262 §10.4.5-a — The document has a title, referring to the "
                         "scope of the content.",
                    scope="whole_document",
                    snapshot_fields=[],
                    judgement_criteria=get_builtin_criteria("C-7.1"),
                ),
                TemplateQuestion(
                    question_id="C-7.2",
                    text="ISO 26262 §10.4.5-b — The document identifies the author and "
                         "approver.",
                    scope="whole_document",
                    snapshot_fields=[],
                    judgement_criteria=get_builtin_criteria("C-7.2"),
                ),
                TemplateQuestion(
                    question_id="C-7.3",
                    text="ISO 26262 §10.4.5-c — The document has unique identification of "
                         "each different revision (version) of a document.",
                    scope="whole_document",
                    snapshot_fields=[],
                    judgement_criteria=get_builtin_criteria("C-7.3"),
                ),
                TemplateQuestion(
                    question_id="C-7.4",
                    text="ISO 26262 §10.4.5-d — The document has a change history.",
                    scope="whole_document",
                    snapshot_fields=[],
                    judgement_criteria=get_builtin_criteria("C-7.4"),
                ),
                TemplateQuestion(
                    question_id="C-7.5",
                    text="ISO 26262 §10.4.5-e — The document has a status.",
                    scope="whole_document",
                    snapshot_fields=[],
                    judgement_criteria=get_builtin_criteria("C-7.5"),
                ),
            ],
        ),
    ]