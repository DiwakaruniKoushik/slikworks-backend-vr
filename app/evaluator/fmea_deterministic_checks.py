# app/evaluator/fmea_deterministic_checks.py

"""
Deterministic verdict computation for FMEA verification questions that ARE
pure table or presence checks, not LLM judgments.

Five FMEA questions are fully deterministic:

    F-1.2 / F-2.4 / F-3.3 — Action Priority and RPN check.
        Scope: per_row.
        Pass iff RPN < 120 AND action_priority == "Low".
        RPN exactly 120 with "Low" → conditionally_pass (threshold case;
        reviewer should confirm mitigation is sufficient).
        Missing RPN or action_priority → fail, citing what's missing.

    F-2.1 — Every component has at least one failure mode.
        Scope: per_component.
        Pass iff failure_modes_count >= 1, else fail.

    F-3.5 — All three rationales present for every form-sheet row.
        Scope: per_row.
        Pass iff severity_rationale, design_prevention_control, and
        detectability_rationale are all non-empty strings.
        Missing any → fail, citing which rationale(s) are missing.
        (Cause has no explicit occurrence_rationale field, so
        design_prevention_control serves as the occurrence rationale proxy
        per the chunk-A design decision.)

Why these are deterministic:
    - Saves output tokens (no LLM call per row × hundreds of rows)
    - Eliminates LLM hallucination on numeric comparisons
    - Faster (no network round-trip; runs in microseconds per row)
    - Auditable — the rationale cites the exact rule applied

Question-ID and scope are both validated before dispatch. A question_id
not in this module's FMEA set, or a scope that doesn't match the
expected scope for that question, returns None — caller falls through
to LLM (or surfaces a configuration error).

Note on overlap with HARA's deterministic_checks.py:
    HARA's module handles C-3.1, C-4.1, C-4.3. FMEA's module handles
    F-1.2/F-2.1/F-2.4/F-3.3/F-3.5. Question-ID prefixes are disjoint
    so the two modules can be called independently from the evaluator
    based on review.analysis_type.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple


# ── Verdict types (re-declared to avoid cross-module imports) ─────────────────

Verdict = str  # "pass" | "fail" | "conditionally_pass" | "n/a"


# ── Questions handled by this module ─────────────────────────────────────────

# Questions and their expected scopes. If a question's scope on the
# review doesn't match the expected scope, dispatch returns None so the
# evaluator can fall through to the LLM (or surface configuration error).
_FMEA_DETERMINISTIC_QUESTIONS: Dict[str, str] = {
    "F-1.2": "per_row",
    "F-2.1": "per_component",
    "F-2.4": "per_row",
    "F-3.3": "per_row",
    "F-3.5": "per_row",
}

FMEA_DETERMINISTIC_QUESTION_IDS = frozenset(_FMEA_DETERMINISTIC_QUESTIONS.keys())


# Questions that share the same RPN+action_priority check.
_RPN_AP_QUESTIONS = frozenset({"F-1.2", "F-2.4", "F-3.3"})


# ── Constants ────────────────────────────────────────────────────────────────

RPN_THRESHOLD = 120                  # strict less-than; 120 itself is the boundary
ACTION_PRIORITY_LOW = "Low"          # exact match — FMEA backend uses "Low" / "Medium" / "High"


# ── Dispatch ─────────────────────────────────────────────────────────────────

def try_fmea_deterministic_verdict(
    question_id: str,
    scope:       str,
    row:         Dict[str, Any],
) -> Optional[Tuple[Verdict, str, List[Dict[str, str]]]]:
    """
    Compute a deterministic verdict for the given (question_id, row) if
    the question is one of FMEA's deterministic questions. Returns
    (verdict, rationale, references) or None.

    None means "this question isn't FMEA-deterministic OR the scope
    doesn't match the expected scope — fall through to the LLM or
    surface a configuration error".

    Args:
        question_id:  e.g. "F-1.2", "F-2.1", "F-3.5"
        scope:        question scope ("per_row" or "per_component")
        row:          the loaded row dict from FmeaDataLoader

    Returns:
        (verdict, rationale, references) where:
        - verdict is "pass" | "fail" | "conditionally_pass" | "n/a"
        - rationale is a human-readable string explaining the verdict
        - references list points at the entity for UI deep-link
    """
    if question_id not in FMEA_DETERMINISTIC_QUESTION_IDS:
        return None

    # Scope must match what the question is designed for. If a template
    # somehow assigns the question to a different scope, fall through
    # rather than producing wrong verdicts off unexpected row shapes.
    expected_scope = _FMEA_DETERMINISTIC_QUESTIONS[question_id]
    if scope != expected_scope:
        return None

    if question_id in _RPN_AP_QUESTIONS:
        return _verdict_rpn_action_priority(question_id, row)
    if question_id == "F-2.1":
        return _verdict_f_2_1(row)
    if question_id == "F-3.5":
        return _verdict_f_3_5(row)

    return None


# ── F-1.2 / F-2.4 / F-3.3 — RPN + Action Priority check ──────────────────────

def _verdict_rpn_action_priority(
    question_id: str,
    row: Dict[str, Any],
) -> Tuple[Verdict, str, List[Dict[str, str]]]:
    """
    Pass iff RPN < 120 AND action_priority == "Low".

    Edge cases:
        - RPN exactly 120 with action_priority "Low" → conditionally_pass
          (right at the threshold; reviewer should confirm)
        - RPN missing or non-numeric → fail (cannot verify)
        - action_priority missing → fail (cannot verify)
        - action_priority not "Low" → fail with citation

    Rationale always identifies the row by its row_number (1, 2, 3...)
    for human display and includes the component/failure-mode chain for
    context.
    """
    refs = _build_detection_control_refs(row)

    rpn             = row.get("rpn")
    action_priority = row.get("action_priority")
    row_number      = row.get("row_number")
    component_name  = row.get("component_name") or "(unnamed component)"
    failure_mode    = row.get("failure_mode") or "(unnamed failure mode)"

    # Identifying prefix used in all rationale strings for this row.
    row_label = (
        f"Row {row_number}" if row_number is not None
        else f"Row [{component_name} / {failure_mode}]"
    )

    # ── Missing inputs ──────────────────────────────────────────────────────

    missing: List[str] = []
    if not isinstance(rpn, (int, float)):
        missing.append("RPN")
    if not action_priority:
        missing.append("action priority")

    if missing:
        rationale = (
            f"{row_label}: missing {', '.join(missing)}. "
            f"Cannot verify the RPN<120 / action_priority=\"Low\" criterion "
            f"without these values. Complete the row's classification first."
        )
        return ("fail", rationale, refs)

    rpn_int = int(rpn)
    ap_ok   = (action_priority == ACTION_PRIORITY_LOW)
    rpn_ok  = (rpn_int < RPN_THRESHOLD)

    # ── Both pass cleanly ───────────────────────────────────────────────────

    if rpn_ok and ap_ok:
        rationale = (
            f"{row_label}: RPN={rpn_int} (<{RPN_THRESHOLD}) and "
            f"action_priority=\"{action_priority}\". "
            f"Risk is within the SLIKWORKS acceptance threshold."
        )
        return ("pass", rationale, refs)

    # ── Threshold edge case ─────────────────────────────────────────────────
    # RPN exactly at the boundary (120) with "Low" action priority. The
    # value is right at the line — flag for reviewer confirmation rather
    # than fail outright. Surfaces the case where mitigations are near
    # the threshold and could regress.

    if rpn_int == RPN_THRESHOLD and ap_ok:
        rationale = (
            f"{row_label}: RPN={rpn_int} is at the {RPN_THRESHOLD} threshold "
            f"and action_priority=\"{action_priority}\". Right at the boundary "
            f"of the acceptance criterion — confirm mitigation is sufficient "
            f"and that the row won't regress on small S/O/D adjustments."
        )
        return ("conditionally_pass", rationale, refs)

    # ── Fail with citation ──────────────────────────────────────────────────

    reasons: List[str] = []
    if not rpn_ok:
        reasons.append(
            f"RPN={rpn_int} exceeds the <{RPN_THRESHOLD} threshold"
        )
    if not ap_ok:
        reasons.append(
            f"action_priority=\"{action_priority}\" "
            f"(expected \"{ACTION_PRIORITY_LOW}\")"
        )
    rationale = (
        f"{row_label}: {' and '.join(reasons)}. "
        f"Additional mitigation required before this row can pass the "
        f"acceptance criterion."
    )
    return ("fail", rationale, refs)


# ── F-2.1 — Every component has at least one failure mode ────────────────────

def _verdict_f_2_1(row: Dict[str, Any]) -> Tuple[Verdict, str, List[Dict[str, str]]]:
    """
    Per-component check. Pass iff the component has ≥1 failure mode in
    the form sheet.

    A component with zero failure modes is typically:
      - newly added to the architecture but not yet propagated to the form sheet
      - intentionally excluded (e.g. it's a placeholder / structural element)
    Either way, the verification flag prompts the reviewer to either
    regenerate the form sheet or document why the component is exempt.
    """
    refs = _build_component_refs(row)

    component_name = row.get("component_name") or "(unnamed component)"
    component_type = row.get("component_type") or ""
    fm_count       = row.get("failure_modes_count") or 0
    fm_names       = row.get("failure_mode_names") or []

    type_label = f" ({component_type})" if component_type else ""

    if fm_count >= 1:
        # Truncate FM list for the rationale — long lists clutter.
        if len(fm_names) <= 3:
            fm_summary = ", ".join(fm_names)
        else:
            fm_summary = ", ".join(fm_names[:3]) + f" + {len(fm_names) - 3} more"
        rationale = (
            f"Component \"{component_name}\"{type_label} has {fm_count} "
            f"failure mode(s) in the form sheet: {fm_summary}."
        )
        return ("pass", rationale, refs)

    rationale = (
        f"Component \"{component_name}\"{type_label} has no failure modes "
        f"in the form sheet. Either add failure modes (regenerate the form "
        f"sheet from architecture) or document why this component is exempt "
        f"from FMEA analysis."
    )
    return ("fail", rationale, refs)


# ── F-3.5 — All three rationales present ─────────────────────────────────────

def _verdict_f_3_5(row: Dict[str, Any]) -> Tuple[Verdict, str, List[Dict[str, str]]]:
    """
    Per-row check. Pass iff all three rationales are non-empty strings:
        - severity_rationale (from Effect)
        - design_prevention_control (from Cause; serves as occurrence
          rationale proxy per chunk-A design decision — Cause has no
          explicit occurrence_rationale field)
        - detectability_rationale (from DC)

    Empty strings count as missing. Whitespace-only strings also count
    as missing (stripped before check).
    """
    refs = _build_detection_control_refs(row)

    severity_rationale     = (row.get("severity_rationale") or "").strip()
    dpc                    = (row.get("design_prevention_control") or "").strip()
    detectability_rationale = (row.get("detectability_rationale") or "").strip()

    row_number      = row.get("row_number")
    component_name  = row.get("component_name") or "(unnamed component)"
    failure_mode    = row.get("failure_mode") or "(unnamed failure mode)"

    row_label = (
        f"Row {row_number}" if row_number is not None
        else f"Row [{component_name} / {failure_mode}]"
    )

    missing: List[str] = []
    if not severity_rationale:
        missing.append("severity rationale")
    if not dpc:
        missing.append("design prevention control (occurrence rationale)")
    if not detectability_rationale:
        missing.append("detectability rationale")

    if missing:
        rationale = (
            f"{row_label}: missing {', '.join(missing)}. "
            f"ISO 26262 expects rationales for all three quantitative "
            f"ratings (severity, occurrence, detectability) so reviewers "
            f"can audit how each value was derived."
        )
        return ("fail", rationale, refs)

    rationale = (
        f"{row_label}: severity, occurrence (via design prevention control), "
        f"and detectability all have populated rationales."
    )
    return ("pass", rationale, refs)


# ── Reference helpers ────────────────────────────────────────────────────────

def _build_detection_control_refs(row: Dict[str, Any]) -> List[Dict[str, str]]:
    """
    Per-row scope — reference points at the detection control so the UI
    "Open in FMEA" button deep-links to the specific form-sheet row.

    Also includes the component for "open the parent component in
    architecture" navigation. References are ordered most-specific first
    (DC > component) so the UI can prefer the first one for the primary
    deep-link button.
    """
    refs: List[Dict[str, str]] = []
    dc_id   = row.get("detection_control_id") or ""
    comp_id = row.get("component_id") or ""
    if dc_id:
        refs.append({
            "entity_type": "detection_control",
            "entity_id":   dc_id,
        })
    if comp_id:
        refs.append({
            "entity_type": "component",
            "entity_id":   comp_id,
        })
    return refs


def _build_component_refs(row: Dict[str, Any]) -> List[Dict[str, str]]:
    """Per-component scope — reference points at the architecture component."""
    comp_id = row.get("component_id") or ""
    if not comp_id:
        return []
    return [{
        "entity_type": "component",
        "entity_id":   comp_id,
    }]