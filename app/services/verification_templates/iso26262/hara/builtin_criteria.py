# app/services/verification_templates/iso26262/builtin_criteria.py

"""
Built-in judgement criteria for ISO 26262 HARA verification questions.

Derived from the canonical ISO 26262 HARA verification template
(VR_-_HARA.xlsx). Each entry maps a SLIKWORKS question_id (C-N.N) to the
list of judgement bullets the LLM should evaluate against.

These bullets are SEEDED into a new verification review at create time
(see `hara.py`). Users can edit them per-review without affecting other
reviews.

Conflict policy
---------------
A few questions have judgement bullets that conflict with the
platform-specific QUESTION_GUIDANCE in the prompt builders (C-4.6,
C-5.1, C-7.3). Resolution is via precedence in the prompt: the
platform guidance appears AFTER these criteria with an explicit note
that the platform overrides take precedence. See
`app/evaluator/prompts/base.py`.

C-1.1 is intentionally absent — the source Excel has no judgement
criteria for ISO 26262 §7.4.2.1.1. If a user wants criteria here they
can add their own via the per-question editor.

Imported by `app/services/verification_templates/iso26262/hara.py` and
seeded into TemplateQuestion.judgement_criteria at template-build time.
"""

from typing import Dict, List


BUILTIN_JUDGEMENT_CRITERIA: Dict[str, List[str]] = {

    # ── C-1: Situation Analysis ──────────────────────────────────────────────
    # C-1.1 — no built-in criteria (intentional; Excel source row is empty)

    # ── C-2: Hazard Identification ───────────────────────────────────────────
    "C-2.1": [
        "A recognised systematic technique is named and applied (e.g. HAZOP, "
        "guideword brainstorming, FMEA, checklists).",
        "Malfunctioning behaviours are derived from every item function using "
        "guidewords (loss of / unintended / excessive / insufficient / "
        "incorrect-timing function).",
        "Traceability shows each function in the item definition was analysed "
        "(function → hazard).",
    ],
    "C-2.2": [
        "Each hazard is stated as an observable behaviour/effect at the vehicle "
        "level (e.g. 'unintended acceleration', 'loss of steering').",
        "No hazard is described as a component fault, internal failure "
        "mechanism or design root cause.",
        "Wording is independent of any specific technical solution.",
    ],
    "C-2.3": [
        "Each hazardous event is an explicit pairing of one hazard with one "
        "operational situation.",
        "A systematic combination method (e.g. hazard × situation matrix) "
        "documents which pairings were considered.",
        "Combinations judged not relevant are explicitly excluded with "
        "recorded rationale, not silently omitted.",
    ],
    "C-2.4": [
        "Every hazardous event has a described potential consequence/harm to "
        "persons (driver, occupants, other road users).",
        "Consequences are expressed in terms of resulting injury/harm, giving "
        "a basis for the later severity rating.",
    ],

    # ── C-3: Classification of Hazardous Events ──────────────────────────────
    "C-3.1": [
        "Every identified hazardous event carries S, E and C values - no "
        "blanks or 'TBD'.",
        "The set classified matches the set of hazardous events identified "
        "in 7.4.2.2.3 (count reconciles).",
    ],
    "C-3.2": [
        "Each event has a severity of S0–S3 per ISO 26262-3.",
        "Rationale explains why a severity rating is chosen.",
        "S0 assignments are individually justified.",
    ],
    "C-3.3": [
        "Each event has an exposure of E0–E4 per ISO 26262-3.",
        "Rationale references the duration or frequency of the operational "
        "situation, with a cited data source or defined assumption.",
    ],
    "C-3.4": [
        "Exposure rationale is based solely on the probability/duration of "
        "the operational situation.",
        "No reference to fleet size, production volume, take-rate or market "
        "penetration appears in any exposure justification.",
    ],
    "C-3.5": [
        "Each event has a controllability of C0–C3 per ISO 26262-3.",
        "Rationale describes the ability of a typical/representative driver "
        "(and other persons at risk) to avoid the harm, considering available "
        "warning and reaction time.",
    ],

    # ── C-4: ASIL Determination and Safety Goals ─────────────────────────────
    "C-4.1": [
        "ASIL is derived from the S/E/C triple using the ISO 26262-3 "
        "determination table for every event.",
        "No ASIL is assigned by judgement outside the ISO 26262 table.",
    ],
    "C-4.2": [
        "Operational situations are not over-fragmented in a way that splits "
        "exposure and artificially lowers E (and hence ASIL).",
        "Where a situation was subdivided, rationale is recorded and the "
        "aggregate exposure is shown to remain appropriate.",
    ],
    "C-4.3": [
        "Every hazardous event with ASIL A–D has at least one safety goal.",
        "Safety goals are stated as top-level functional objectives (what "
        "must be prevented/achieved), not technical solutions.",
        "Any combined safety goals are justified as addressing genuinely "
        "similar hazardous events.",
    ],
    "C-4.4": [
        "Each safety goal carries an ASIL.",
        "For any combined safety goal, the assigned ASIL equals the highest "
        "ASIL among the contributing hazardous events.",
    ],
    "C-4.5": [
        "For each safety goal achievable by reaching/maintaining a safe "
        "state, the safe state(s) are specified.",
        "Where relevant the fault-tolerant time interval / transition to the "
        "safe state is identified.",
        "Safety goals with no applicable safe state explicitly state this.",
    ],
    "C-4.6": [
        "Each safety goal has a unique ID and is unambiguous, atomic and "
        "verifiable (meets ISO 26262-8 Cl.6 requirement attributes).",
        "Each safety goal is traceable to its hazardous event and forward to "
        "the Safety Goal Spec. sheet.",
        "Content on the Safety Goal Spec. sheet is consistent with the HARA "
        "(ID, wording, ASIL match).",
    ],

    # ── C-5: Verification of the HARA ────────────────────────────────────────
    "C-5.1": [
        "Completeness: an unbroken trace exists function → hazard → "
        "hazardous event → S/E/C → ASIL → safety goal, with no gaps.",
        "Compliance with item definition: every hazard lies within the item "
        "scope and every item function is covered.",
        "Consistency with related HARAs: shared situations/hazards and their "
        "vehicle-level severity agree.",
        "ASIL consistency: equivalent hazardous events receive equivalent "
        "ASILs; no contradictions.",
        "A verification record exists (reviewer, date, method, findings, "
        "disposition).",
    ],

    # ── C-6: Formal Aspects — Document Quality ───────────────────────────────
    "C-6.1": [
        "Each entry is a single clear statement; no ambiguous, contradictory "
        "or redundant wording.",
    ],
    "C-6.2": [
        "Consistent column/section structure and logical ordering throughout "
        "the document.",
    ],
    "C-6.3": [
        "All terms and abbreviations are defined; no undefined jargon; "
        "understandable by the intended reviewers/users.",
    ],
    "C-6.4": [
        "Document is modular with uniquely referenced rows/clauses so it can "
        "be updated without rework.",
    ],

    # ── C-7: Formal Aspects — Document Metadata ──────────────────────────────
    "C-7.1": [
        "Title is present and refers to the scope/content of the work product "
        "(this HARA / item name).",
    ],
    "C-7.2": [
        "Author and approver are both named (distinct persons, with roles).",
    ],
    "C-7.3": [
        "Every revision carries a unique version identifier.",
    ],
    "C-7.4": [
        "A change history records what changed, when, by whom and why.",
    ],
    "C-7.5": [
        "Document status is shown (e.g. draft / under review / released).",
    ],
}


def get_builtin_criteria(question_id: str) -> List[str]:
    """Return the built-in judgement criteria for a question, or empty list."""
    return list(BUILTIN_JUDGEMENT_CRITERIA.get(question_id, []))