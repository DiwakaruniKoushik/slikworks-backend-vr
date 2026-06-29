# app/services/verification_templates/iso26262/fmea/builtin_criteria_fmea.py

"""
Built-in judgement criteria for ISO 26262 FMEA verification questions.

Derived from the canonical ISO 26262 FMEA verification template (VR_-_FMEA.xlsx),
with adjustments for SLIKWORKS-specific deterministic checks and the new
F-3.6 rating-consistency question added in chunk C.

Storage shape
-------------
The dict is keyed by (question_id, fmea_type) so the same question_id can
carry three different bullet lists. When the seed function in `fmea.py` runs,
it picks the right list based on the FMEA's fmeaType.

Rows where the Excel says "same as Sys FMEA" for HW or SW are expanded
INLINE here — every (question_id, fmea_type) triple has explicit text in
this file, no runtime fallback logic.

Rows where the Excel says "n/a" carry an empty list. The question still
exists and is still evaluated; the LLM just falls back to question text +
platform guidance with no criteria bullets.

Chunk C changes vs. earlier chunks
----------------------------------
For deterministic questions (F-1.2, F-2.1, F-2.4, F-3.3, F-3.5), the
criteria bullets describe the deterministic rule in plain English so
reviewers see what the check does. They're not LLM-visible (the
evaluator's deterministic dispatch fires before the LLM is invoked) but
they ARE shown in the verification review UI for reviewer awareness.

For manual_only questions (F-1.4, F-1.5, F-3.4), the criteria seed guides
reviewers when judging manually. The LLM never sees them.

For F-3.6 (new), the criteria describe what "rating consistency" means
in SLIKWORKS terms (severity ↔ system_effect, occurrence ↔ cause,
detectability ↔ safety_measure set).

Imported by `app/services/verification_templates/iso26262/fmea.py` and seeded
into TemplateQuestion.judgement_criteria at template-build time.
"""

from typing import Dict, List, Tuple

# Type alias for clarity: (question_id, fmea_type) → criteria bullets
_CriteriaKey = Tuple[str, str]


BUILTIN_JUDGEMENT_CRITERIA_FMEA: Dict[_CriteriaKey, List[str]] = {

    # ── F-1: General requirements (ISO 26262 §8.4.1.x) ───────────────────────

    # F-1.1 — §8.4.1.1: standards/guidelines used. Excel marks n/a for all
    # three columns; no built-in criteria. Reviewer may add their own.
    ("F-1.1", "system"): [],
    ("F-1.1", "hw"):     [],
    ("F-1.1", "sw"):     [],

    # F-1.2 — §8.4.1.2: results indicate whether each safety goal/requirement
    # is complied with. DETERMINISTIC per chunk C — checks RPN and action priority.
    # Criteria below describe the deterministic rule (shown in UI for awareness;
    # not LLM-visible).
    ("F-1.2", "system"): [
        "DETERMINISTIC CHECK: RPN < 120 (strict) AND action priority = Low.",
        "Pass if both conditions hold. Conditionally pass if RPN is exactly 120 with Low priority.",
        "Fail otherwise (missing values count as fail).",
        "Note: this row-by-row check captures whether each form-sheet row "
        "passes the SLIKWORKS risk-acceptance threshold.",
    ],
    ("F-1.2", "hw"): [
        "DETERMINISTIC CHECK: RPN < 120 (strict) AND action priority = Low.",
        "Pass if both conditions hold. Conditionally pass if RPN is exactly 120 with Low priority.",
        "Fail otherwise (missing values count as fail).",
        "Note: this row-by-row check captures whether each form-sheet row "
        "passes the SLIKWORKS risk-acceptance threshold.",
    ],
    ("F-1.2", "sw"): [
        "DETERMINISTIC CHECK: RPN < 120 (strict) AND action priority = Low.",
        "Pass if both conditions hold. Conditionally pass if RPN is exactly 120 with Low priority.",
        "Fail otherwise (missing values count as fail).",
        "Note: this row-by-row check captures whether each form-sheet row "
        "passes the SLIKWORKS risk-acceptance threshold.",
    ],

    # F-1.3 — §8.4.1.3: prevention/detection/mitigation measures derived
    # where risk is not low. LLM-evaluated per_row.
    ("F-1.3", "system"): [
        "If the risk is not low, measures are expressed as safety mechanisms "
        "/ architectural changes / requirements at system level and allocated "
        "to a specific element.",
    ],
    ("F-1.3", "hw"): [
        "If the risk is not low, measures are expressed as hardware safety "
        "mechanisms (diagnostics, redundancy, derating); their diagnostic "
        "coverage is credited and re-evaluated in the metrics.",
    ],
    ("F-1.3", "sw"): [
        "If the risk is not low, measures are expressed as software safety "
        "mechanisms (plausibility/range checks, monitoring, defensive "
        "programming, FFI measures) allocated to software requirements.",
    ],

    # F-1.4 — §8.4.1.4: measures implemented per Part 4/5/6.
    # MANUAL_ONLY — SLIKWORKS doesn't read Part 4/5/6 work products yet, so the
    # criteria seed guides reviewers when judging manually.
    ("F-1.4", "system"): [
        "Measures flow into the technical safety concept / system "
        "architecture (Part 4) and are decomposed to HW/SW requirements.",
        "Reviewer note: this requires inspecting Part 4 artefacts outside "
        "SLIKWORKS — judge manually.",
    ],
    ("F-1.4", "hw"): [
        "Measures are realised in the hardware design and reflected in the "
        "FMEDA / architectural metrics (Part 5).",
        "Reviewer note: this requires inspecting Part 5 artefacts (HW design, "
        "FMEDA) outside SLIKWORKS — judge manually.",
    ],
    ("F-1.4", "sw"): [
        "Measures are realised in the software architecture/unit design and "
        "software safety requirements (Part 6).",
        "Reviewer note: this requires inspecting Part 6 artefacts (SW design) "
        "outside SLIKWORKS — judge manually.",
    ],

    # F-1.5 — §8.4.1.5: newly identified hazards fed back to HARA under
    # change management.
    # MANUAL_ONLY — HAZOP linkage from FMEA is a planned future feature.
    # Reviewer judges manually for now.
    ("F-1.5", "system"): [
        "As the primary source of new vehicle-level hazards via element "
        "interaction, evidence that this feedback path has actually been "
        "exercised / closed out.",
        "Future enhancement: SLIKWORKS will support linking System Effects "
        "to HAZOP-mapped hazards. Until then, reviewers verify the feedback "
        "manually.",
    ],
    ("F-1.5", "hw"): [
        "Unanticipated failure effects with a new vehicle-level consequence "
        "are routed to the HARA, not just closed locally.",
        "Future enhancement: SLIKWORKS will support linking System Effects "
        "to HAZOP-mapped hazards. Until then, reviewers verify the feedback "
        "manually.",
    ],
    ("F-1.5", "sw"): [
        "Systematic software faults producing a new vehicle-level effect are "
        "routed to the HARA under change management.",
        "Future enhancement: SLIKWORKS will support linking System Effects "
        "to HAZOP-mapped hazards. Until then, reviewers verify the feedback "
        "manually.",
    ],

    # F-1.6 — §8.4.1.6: fault models consistent with the development subphase.
    # System FMEA: n/a. HW: physical part failures. SW: software fault types.
    ("F-1.6", "system"): [],
    ("F-1.6", "hw"): [
        "Fault models = physical part failure modes (open, short, drift, "
        "stuck-at) consistent with ISO 26262-5 fault classes (SPF, RF, MPF, "
        "safe) and the FMEDA.",
    ],
    ("F-1.6", "sw"): [
        "Fault models = software fault types (corrupted/lost/delayed data, "
        "wrong control flow, timing/resource faults per ISO 26262-6/-9) — "
        "not physical HW failure modes.",
    ],

    # F-1.7 — §8.4.1.7: safety-related test cases derived from fault models.
    # Excel marks n/a for all three columns.
    ("F-1.7", "system"): [],
    ("F-1.7", "hw"):     [],
    ("F-1.7", "sw"):     [],


    # ── F-2: Qualitative safety analyses (§8.4.2.x) ──────────────────────────

    # F-2.1 — §8.4.2.1: faults from (a) item/element, (b) interaction,
    # (c) usage are systematically identified.
    # DETERMINISTIC per_component — every component must have ≥1 failure mode.
    ("F-2.1", "system"): [
        "DETERMINISTIC CHECK: every architecture component must have at "
        "least one failure mode in the form sheet.",
        "Pass: failure_modes_count ≥ 1. Fail: failure_modes_count = 0.",
        "Note: this catches components added to architecture but not "
        "propagated into the form sheet (regeneration needed), or components "
        "intentionally excluded that need explicit reviewer justification.",
    ],
    ("F-2.1", "hw"): [
        "DETERMINISTIC CHECK: every architecture component must have at "
        "least one failure mode in the form sheet.",
        "Pass: failure_modes_count ≥ 1. Fail: failure_modes_count = 0.",
        "Note: this catches components added to architecture but not "
        "propagated into the form sheet (regeneration needed), or components "
        "intentionally excluded that need explicit reviewer justification.",
    ],
    ("F-2.1", "sw"): [
        "DETERMINISTIC CHECK: every architecture component must have at "
        "least one failure mode in the form sheet.",
        "Pass: failure_modes_count ≥ 1. Fail: failure_modes_count = 0.",
        "Note: this catches components added to architecture but not "
        "propagated into the form sheet (regeneration needed), or components "
        "intentionally excluded that need explicit reviewer justification.",
    ],

    # F-2.2 — §8.4.2.2: consequence of each fault evaluated against the
    # safety goal/requirement it could violate. LLM-evaluated per_row.
    ("F-2.2", "system"): [
        "Local → system → vehicle effect chain mapped to the affected "
        "safety goal.",
    ],
    ("F-2.2", "hw"): [
        "Part failure mode → component effect → system effect, classified "
        "(SPF / RF / MPF / safe).",
    ],
    ("F-2.2", "sw"): [
        "Unit fault → propagated software effect → system/vehicle effect; "
        "freedom-from-interference considered.",
    ],

    # F-2.3 — §8.4.2.3: causes of each fault identified.
    ("F-2.3", "system"): [
        "Cause traced to the originating element / interface.",
    ],
    ("F-2.3", "hw"): [
        "Physical failure mechanism / stress cause per part failure-mode "
        "data.",
    ],
    ("F-2.3", "sw"): [
        "Systematic cause (design/coding defect, resource conflict, timing) "
        "— software has only systematic faults.",
    ],

    # F-2.4 — §8.4.2.4: safety-concept weaknesses, latent / MPF / CCF /
    # cascading failures addressed.
    # DETERMINISTIC per_row — shares the RPN+action_priority rule with F-1.2/F-3.3.
    ("F-2.4", "system"): [
        "DETERMINISTIC CHECK: RPN < 120 (strict) AND action priority = Low.",
        "Pass if both conditions hold. Conditionally pass if RPN is exactly 120 with Low priority.",
        "Fail otherwise (missing values count as fail).",
        "Note: shares the row-by-row risk-threshold check with F-1.2 and F-3.3.",
    ],
    ("F-2.4", "hw"): [
        "DETERMINISTIC CHECK: RPN < 120 (strict) AND action priority = Low.",
        "Pass if both conditions hold. Conditionally pass if RPN is exactly 120 with Low priority.",
        "Fail otherwise (missing values count as fail).",
        "Note: shares the row-by-row risk-threshold check with F-1.2 and F-3.3.",
    ],
    ("F-2.4", "sw"): [
        "DETERMINISTIC CHECK: RPN < 120 (strict) AND action priority = Low.",
        "Pass if both conditions hold. Conditionally pass if RPN is exactly 120 with Low priority.",
        "Fail otherwise (missing values count as fail).",
        "Note: shares the row-by-row risk-threshold check with F-1.2 and F-3.3.",
    ],


    # ── F-3: Quantitative safety analyses (§8.4.3.x + chunk-C F-3.6) ─────────

    # F-3.1 — §8.4.3.1: provides quantitative data for HW architectural
    # metrics and SG-violation evaluation per ISO 26262-5.
    # PER_ROW LLM with fmea_type guard (chunk D builder returns n/a row for
    # System/SW). Criteria are HW-focused; System/SW are kept short since
    # they always emit a single n/a row.
    ("F-3.1", "system"): [
        "Not applicable to System FMEA — random hardware failure analysis "
        "is HW-specific. The evaluator emits a single n/a row.",
        "If the underlying System FMEA aggregates quantitative inputs from "
        "HW analyses, those inputs are evaluated under the HW FMEA's F-3.1.",
    ],
    ("F-3.1", "hw"): [
        "Core HW FMEA activity — the FMEDA supplies λ, failure-mode "
        "distribution and DC for each detection control.",
        "Verifies that the row's quantitative data (severity, occurrence, "
        "detectability, RPN) are populated and cited from authoritative "
        "sources (FMEDA, part datasheets).",
    ],
    ("F-3.1", "sw"): [
        "Not applicable to SW FMEA — software faults are systematic, not "
        "rate-based. The evaluator emits a single n/a row.",
        "Confirm random-failure quantification is not misapplied to "
        "software in this row.",
    ],

    # F-3.2 — §8.4.3.2: systematic identification of faults leading to SG
    # violation, quantitatively. LLM-evaluated per_row.
    ("F-3.2", "system"): [
        "Identification aggregated from the element-level analyses.",
    ],
    ("F-3.2", "hw"): [
        "Every part failure mode enumerated and rate-bearing.",
    ],
    ("F-3.2", "sw"): [
        "N/A for random faults; systematic faults identified qualitatively "
        "instead.",
    ],

    # F-3.3 — §8.4.3.3: safety-concept weaknesses evaluated and ranked
    # quantitatively. DETERMINISTIC per_row — shares the RPN+action_priority
    # rule with F-1.2 and F-2.4.
    ("F-3.3", "system"): [
        "DETERMINISTIC CHECK: RPN < 120 (strict) AND action priority = Low.",
        "Pass if both conditions hold. Conditionally pass if RPN is exactly 120 with Low priority.",
        "Fail otherwise (missing values count as fail).",
        "Note: shares the row-by-row risk-threshold check with F-1.2 and F-2.4.",
    ],
    ("F-3.3", "hw"): [
        "DETERMINISTIC CHECK: RPN < 120 (strict) AND action priority = Low.",
        "Pass if both conditions hold. Conditionally pass if RPN is exactly 120 with Low priority.",
        "Fail otherwise (missing values count as fail).",
        "Note: shares the row-by-row risk-threshold check with F-1.2 and F-2.4.",
    ],
    ("F-3.3", "sw"): [
        "DETERMINISTIC CHECK: RPN < 120 (strict) AND action priority = Low.",
        "Pass if both conditions hold. Conditionally pass if RPN is exactly 120 with Low priority.",
        "Fail otherwise (missing values count as fail).",
        "Note: shares the row-by-row risk-threshold check with F-1.2 and F-2.4.",
    ],

    # F-3.4 — §8.4.3.4: diagnostic test interval, emergency-operation
    # interval, fault-detection-to-repair time accounted for.
    # MANUAL_ONLY — these timing parameters aren't tracked in SLIKWORKS at
    # present, so reviewers judge manually (typically n/a unless external
    # timing data is supplied).
    ("F-3.4", "system"): [
        "Emergency-operation / fault-tolerant-time relationship to the safe "
        "state defined and consistent with HW diagnostic timing.",
        "Reviewer note: SLIKWORKS does not yet track diagnostic intervals or "
        "emergency-operation timing. Mark n/a unless external timing data "
        "is available.",
    ],
    ("F-3.4", "hw"): [
        "Diagnostic test interval per safety mechanism, repair time (MTTR) "
        "and emergency-operation interval used in the MPF / latent-fault "
        "computation.",
        "Reviewer note: SLIKWORKS does not yet track diagnostic intervals or "
        "emergency-operation timing. Mark n/a unless external timing data "
        "is available.",
    ],
    ("F-3.4", "sw"): [
        "Test interval of any software-implemented diagnostic used where "
        "the SW realises the safety mechanism; otherwise N/A.",
        "Reviewer note: SLIKWORKS does not yet track diagnostic intervals. "
        "Mark n/a unless external timing data is available.",
    ],

    # F-3.5 — §8.4.3.5: qualitative analyses supporting quantitative
    # requirements have appropriate level of detail.
    # DETERMINISTIC per_row — three rationales must be populated.
    # (Cause has no explicit occurrence_rationale field, so
    # designPreventionControl serves as the occurrence rationale proxy
    # per chunk-A design decision.)
    ("F-3.5", "system"): [
        "DETERMINISTIC CHECK: all three rationales populated for this row:",
        "  • severity_rationale (on the Effect)",
        "  • designPreventionControl (on the Cause; serves as the occurrence rationale)",
        "  • detectability_rationale (on the Detection Control)",
        "Pass if all three are non-empty after stripping whitespace.",
        "Fail with citation if any are missing.",
    ],
    ("F-3.5", "hw"): [
        "DETERMINISTIC CHECK: all three rationales populated for this row:",
        "  • severity_rationale (on the Effect)",
        "  • designPreventionControl (on the Cause; serves as the occurrence rationale)",
        "  • detectability_rationale (on the Detection Control)",
        "Pass if all three are non-empty after stripping whitespace.",
        "Fail with citation if any are missing.",
    ],
    ("F-3.5", "sw"): [
        "DETERMINISTIC CHECK: all three rationales populated for this row:",
        "  • severity_rationale (on the Effect)",
        "  • designPreventionControl (on the Cause; serves as the occurrence rationale)",
        "  • detectability_rationale (on the Detection Control)",
        "Pass if all three are non-empty after stripping whitespace.",
        "Fail with citation if any are missing.",
    ],

    # F-3.6 — SLIKWORKS-specific rating consistency check (chunk C, NEW).
    # LLM-evaluated per_row. The per_row prompt builder (chunk E) passes peer
    # rows so the LLM can flag inconsistent ratings.
    ("F-3.6", "system"): [
        "Rows that share the SAME system_effect_id should carry the SAME "
        "severity (severity is determined by the system-level effect).",
        "Rows that share the SAME cause_id should carry the SAME occurrence "
        "(occurrence is determined by the cause).",
        "Rows that share the SAME set of safetyMeasureIds should carry the "
        "SAME detectability (detectability is determined by the safety "
        "mechanism set).",
        "Inconsistencies without a documented justification → fail.",
        "Inconsistencies WITH a documented justification in the rationale → "
        "conditionally pass (reviewer confirms the justification is sound).",
        "No peer rows to compare against → pass (nothing to be inconsistent with).",
    ],
    ("F-3.6", "hw"): [
        "Rows that share the SAME system_effect_id should carry the SAME "
        "severity (severity is determined by the system-level effect).",
        "Rows that share the SAME cause_id should carry the SAME occurrence "
        "(occurrence is determined by the cause).",
        "Rows that share the SAME set of safetyMeasureIds should carry the "
        "SAME detectability (detectability is determined by the safety "
        "mechanism set).",
        "Inconsistencies without a documented justification → fail.",
        "Inconsistencies WITH a documented justification in the rationale → "
        "conditionally pass (reviewer confirms the justification is sound).",
        "No peer rows to compare against → pass (nothing to be inconsistent with).",
    ],
    ("F-3.6", "sw"): [
        "Rows that share the SAME system_effect_id should carry the SAME "
        "severity (severity is determined by the system-level effect).",
        "Rows that share the SAME cause_id should carry the SAME occurrence "
        "(occurrence is determined by the cause).",
        "Rows that share the SAME set of safetyMeasureIds should carry the "
        "SAME detectability (detectability is determined by the safety "
        "mechanism set).",
        "Inconsistencies without a documented justification → fail.",
        "Inconsistencies WITH a documented justification in the rationale → "
        "conditionally pass (reviewer confirms the justification is sound).",
        "No peer rows to compare against → pass (nothing to be inconsistent with).",
    ],


    # ── F-4: Formal aspects — document quality (§10.4.3 a-d) ─────────────────
    # Excel says "same as Sys FMEA" for HW and SW — expanded inline below.

    # F-4.1 — §10.4.3-a: precise and concise.
    ("F-4.1", "system"): [
        "Each entry is a single clear statement; no ambiguous, contradictory "
        "or redundant wording.",
    ],
    ("F-4.1", "hw"): [
        "Each entry is a single clear statement; no ambiguous, contradictory "
        "or redundant wording.",
    ],
    ("F-4.1", "sw"): [
        "Each entry is a single clear statement; no ambiguous, contradictory "
        "or redundant wording.",
    ],

    # F-4.2 — §10.4.3-b: structured in a clear manner.
    ("F-4.2", "system"): [
        "Consistent column/section structure and logical ordering throughout "
        "the document.",
    ],
    ("F-4.2", "hw"): [
        "Consistent column/section structure and logical ordering throughout "
        "the document.",
    ],
    ("F-4.2", "sw"): [
        "Consistent column/section structure and logical ordering throughout "
        "the document.",
    ],

    # F-4.3 — §10.4.3-c: easy to understand by intended users.
    ("F-4.3", "system"): [
        "All terms and abbreviations are defined; no undefined jargon; "
        "understandable by the intended reviewers/users.",
    ],
    ("F-4.3", "hw"): [
        "All terms and abbreviations are defined; no undefined jargon; "
        "understandable by the intended reviewers/users.",
    ],
    ("F-4.3", "sw"): [
        "All terms and abbreviations are defined; no undefined jargon; "
        "understandable by the intended reviewers/users.",
    ],

    # F-4.4 — §10.4.3-d: maintainable.
    ("F-4.4", "system"): [
        "Document is modular with uniquely referenced rows/clauses so it can "
        "be updated without rework.",
    ],
    ("F-4.4", "hw"): [
        "Document is modular with uniquely referenced rows/clauses so it can "
        "be updated without rework.",
    ],
    ("F-4.4", "sw"): [
        "Document is modular with uniquely referenced rows/clauses so it can "
        "be updated without rework.",
    ],


    # ── F-5: Formal aspects — document metadata (§10.4.5 a-e) ────────────────
    # Excel says "same as Sys FMEA" for HW and SW — expanded inline below.

    # F-5.1 — §10.4.5-a: title refers to scope of content.
    ("F-5.1", "system"): [
        "Title is present and refers to the scope/content of the work "
        "product (this FMEA / item name).",
    ],
    ("F-5.1", "hw"): [
        "Title is present and refers to the scope/content of the work "
        "product (this FMEA / item name).",
    ],
    ("F-5.1", "sw"): [
        "Title is present and refers to the scope/content of the work "
        "product (this FMEA / item name).",
    ],

    # F-5.2 — §10.4.5-b: author and approver.
    ("F-5.2", "system"): [
        "Author and approver are both named (distinct persons, with roles).",
    ],
    ("F-5.2", "hw"): [
        "Author and approver are both named (distinct persons, with roles).",
    ],
    ("F-5.2", "sw"): [
        "Author and approver are both named (distinct persons, with roles).",
    ],

    # F-5.3 — §10.4.5-c: unique identification of each revision.
    ("F-5.3", "system"): [
        "Every revision carries a unique version identifier.",
    ],
    ("F-5.3", "hw"): [
        "Every revision carries a unique version identifier.",
    ],
    ("F-5.3", "sw"): [
        "Every revision carries a unique version identifier.",
    ],

    # F-5.4 — §10.4.5-d: change history.
    ("F-5.4", "system"): [
        "A change history records what changed, when, by whom and why.",
    ],
    ("F-5.4", "hw"): [
        "A change history records what changed, when, by whom and why.",
    ],
    ("F-5.4", "sw"): [
        "A change history records what changed, when, by whom and why.",
    ],

    # F-5.5 — §10.4.5-e: status.
    ("F-5.5", "system"): [
        "Document status is shown (e.g. draft / under review / released).",
    ],
    ("F-5.5", "hw"): [
        "Document status is shown (e.g. draft / under review / released).",
    ],
    ("F-5.5", "sw"): [
        "Document status is shown (e.g. draft / under review / released).",
    ],
}


# Valid fmea_type values — kept here so the lookup function can validate
# the caller's input without hardcoding the list in two places.
_VALID_FMEA_TYPES = frozenset({"system", "hw", "sw"})


def get_builtin_criteria_fmea(question_id: str, fmea_type: str) -> List[str]:
    """
    Return the built-in judgement criteria for an FMEA question given the
    FMEA type. Returns a NEW list (caller may mutate freely).

    Raises ValueError if fmea_type is not one of "system" | "hw" | "sw".
    Returns empty list if the (question_id, fmea_type) pair has no criteria
    (e.g. n/a rows in the Excel source).
    """
    if fmea_type not in _VALID_FMEA_TYPES:
        raise ValueError(
            f"Invalid fmea_type {fmea_type!r}, expected one of: "
            f"system, hw, sw"
        )
    return list(BUILTIN_JUDGEMENT_CRITERIA_FMEA.get((question_id, fmea_type), []))