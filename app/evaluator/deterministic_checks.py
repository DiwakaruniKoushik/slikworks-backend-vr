# app/evaluator/deterministic_checks.py

"""
Deterministic verdict computation for verification questions that ARE pure
table lookups, not LLM judgments.

Some verification questions don't need an LLM. Where the answer is fully
determined by ISO 26262-3 Table 4 (or a presence check on stored fields),
we compute the verdict in Python and skip the LLM call entirely. This:

    - Saves output tokens (the binding constraint on Stage 4 — see context)
    - Eliminates LLM hallucination on a fixed table
    - Is faster (no network round-trip)
    - Is auditable (the rationale references the exact rule applied)

Currently handled deterministically:
    C-3.1 — All three classification parameters (S, E, C) must be present.
            Pure existence check. Full short-circuit (never reaches LLM).

    C-4.1 — ASIL must be consistent with S × E × C per ISO 26262-3 Table 4.
            Pure table lookup. Full short-circuit (never reaches LLM).

    C-4.3 — Safety goal determined for each hazardous event.
            PARTIAL short-circuit. Three cases:
              * not_applicable=true row     → n/a    (skip LLM)
              * ASIL=QM (or absent)         → verdict from safety_goal presence (skip LLM)
              * ASIL=A/B/C/D                → fall through to LLM (substantive
                                              "does goal address event" judgment)
            ISO 26262-3 §7.4.4.3 only requires safety goals for ASIL A–D,
            not for QM. The HARA backend enforces this by construction
            (see hara/services/risk_assessment_service.py: is_qm path
            sets safety_goal=None), but a reviewer can manually add a
            goal to a QM row for ALARP/defense-in-depth/policy reasons —
            we flag those as conditionally_pass for re-review.

Adding more deterministic questions: extend DETERMINISTIC_QUESTION_IDS
and the dispatch in try_deterministic_verdict. A partial-dispatch
question (like C-4.3) returns None for the LLM-judgment path so the
caller falls through naturally.

VENDORED CODE
-------------
`compute_asil` is a verbatim copy of the function in the HARA backend's
`app/models/risk_assessment.py`. The two backends have separate Mongo
databases and separate codebases — sharing via a library would mean
introducing a vendored package or git submodule, neither worth the
overhead for a 20-line function over a frozen ISO table. If the HARA-side
function ever changes (it won't — ISO 26262-3 Table 4 is frozen), update
this copy. The vendor source is annotated below the function.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

# ── Verdict types (re-declared to avoid cross-module imports) ─────────────────

Verdict = str  # "pass" | "fail" | "conditionally_pass" | "n/a"


# ── Questions handled by this module ─────────────────────────────────────────

DETERMINISTIC_QUESTION_IDS = frozenset({"C-3.1", "C-4.1", "C-4.3"})


# ── ASIL computation (VENDORED from HARA app/models/risk_assessment.py) ──────
#
# Last sync: ISO 26262-3 Table 4. The function below MUST stay byte-identical
# to the HARA-side compute_asil. If you change one, change both.

_E_MAP = {"E0": 0, "E1": 1, "E2": 2, "E3": 3, "E4": 4}
_S_MAP = {"S0": 0, "S1": 1, "S2": 2, "S3": 3}
_C_MAP = {"C0": 0, "C1": 1, "C2": 2, "C3": 3}


def _compute_asil(
    exposure: str,
    severity: str,
    controllability: str,
) -> str:
    """ISO 26262-3 Table 4 lookup. Returns one of: QM, ASIL A, ASIL B, ASIL C, ASIL D."""
    if severity == "S0" or controllability == "C0":
        return "QM"

    total = _E_MAP[exposure] + _S_MAP[severity] + _C_MAP[controllability]
    if total >= 10:
        return "ASIL D"
    if total == 9:
        return "ASIL C"
    if total == 8:
        return "ASIL B"
    if total == 7:
        return "ASIL A"
    return "QM"


# ── Dispatch ─────────────────────────────────────────────────────────────────

def try_deterministic_verdict(
    question_id: str,
    scope: str,
    row: Dict[str, Any],
) -> Optional[Tuple[Verdict, str, List[Dict[str, str]]]]:
    """
    Compute a deterministic verdict for the given (question_id, row) if
    possible. Returns (verdict, rationale, references) or None.

    None means "this question isn't deterministic OR this specific row's
    case requires LLM judgment — fall through to the LLM".

    Args:
        question_id:  e.g. "C-3.1", "C-4.1", "C-4.3"
        scope:        question scope (e.g. "per_risk_assessment"). Only
                      relevant rows are handled; other scopes return None.
        row:          the loaded row dict (same shape data_loader produces).

    Returns:
        (verdict, rationale, references) where:
        - verdict is "pass" | "fail" | "conditionally_pass" | "n/a"
        - rationale is a human-readable string explaining the verdict
        - references points at the assessment for UI deep-link
    """
    if question_id not in DETERMINISTIC_QUESTION_IDS:
        return None
    if scope != "per_risk_assessment":
        # All deterministic questions here are scoped per_risk_assessment.
        # If a template ever moves them to another scope, this guard
        # short-circuits rather than producing wrong verdicts off
        # unexpected row shapes.
        return None

    if question_id == "C-3.1":
        return _verdict_c_3_1(row)
    if question_id == "C-4.1":
        return _verdict_c_4_1(row)
    if question_id == "C-4.3":
        return _verdict_c_4_3(row)

    return None


# ── C-3.1 — All three classification parameters present ──────────────────────

def _verdict_c_3_1(row: Dict[str, Any]) -> Tuple[Verdict, str, List[Dict[str, str]]]:
    """
    ISO 26262-3 §7.4.3.1 — hazardous events shall be classified using
    severity, probability of exposure, and controllability.

    Pure presence check: all three values must be non-empty strings.
    """
    severity        = row.get("severity")
    exposure        = row.get("exposure")
    controllability = row.get("controllability")

    refs = _build_assessment_refs(row)

    missing: List[str] = []
    if not severity:        missing.append("severity")
    if not exposure:        missing.append("exposure")
    if not controllability: missing.append("controllability")

    if missing:
        rationale = (
            f"Missing classification parameter(s): {', '.join(missing)}. "
            f"ISO 26262-3 §7.4.3.1 requires all three of severity, exposure, "
            f"and controllability to be assigned."
        )
        return ("fail", rationale, refs)

    rationale = (
        f"All three classification parameters present: "
        f"severity={severity}, exposure={exposure}, controllability={controllability}."
    )
    return ("pass", rationale, refs)


# ── C-4.1 — ASIL consistent with S × E × C per ISO 26262-3 Table 4 ───────────

def _verdict_c_4_1(row: Dict[str, Any]) -> Tuple[Verdict, str, List[Dict[str, str]]]:
    """
    ISO 26262-3 §7.4.4.1 — ASIL shall be determined from S, E, C per Table 4.

    Compute the expected ASIL from the row's S/E/C, compare against the row's
    asserted ASIL. Any missing input → fail. Mismatch → fail. Match → pass.
    """
    severity        = row.get("severity")
    exposure        = row.get("exposure")
    controllability = row.get("controllability")
    asserted_asil   = row.get("asil")

    refs = _build_assessment_refs(row)

    # Missing-input check. C-3.1 already covers S/E/C presence at a different
    # question, but we still need to fail here too — the row can't be ASIL-
    # consistent if the inputs aren't there.
    missing: List[str] = []
    if not severity:        missing.append("severity")
    if not exposure:        missing.append("exposure")
    if not controllability: missing.append("controllability")
    if not asserted_asil:   missing.append("asil")

    if missing:
        rationale = (
            f"Cannot determine ASIL consistency — missing: {', '.join(missing)}. "
            f"ISO 26262-3 §7.4.4.1 requires S, E, C, and the resulting ASIL to "
            f"be present and traceable via Table 4."
        )
        return ("fail", rationale, refs)

    # Defensive: bad values that aren't in the maps. Shouldn't happen for rows
    # the HARA backend wrote, but if a hand-edited assessment slipped in we
    # surface the issue as a fail rather than crashing.
    if (severity        not in _S_MAP
        or exposure     not in _E_MAP
        or controllability not in _C_MAP):
        rationale = (
            f"One or more classification values are outside the ISO 26262-3 "
            f"vocabulary: severity={severity}, exposure={exposure}, "
            f"controllability={controllability}. Expected S0–S3 / E0–E4 / C0–C3."
        )
        return ("fail", rationale, refs)

    expected_asil = _compute_asil(exposure, severity, controllability)

    if expected_asil == asserted_asil:
        rationale = (
            f"S={severity} × E={exposure} × C={controllability} → {expected_asil} "
            f"per ISO 26262-3 Table 4. Row asserts {asserted_asil}. Consistent."
        )
        return ("pass", rationale, refs)

    rationale = (
        f"S={severity} × E={exposure} × C={controllability} → {expected_asil} "
        f"per ISO 26262-3 Table 4. Row asserts {asserted_asil}. Mismatch."
    )
    return ("fail", rationale, refs)


# ── C-4.3 — Safety goal determined for each hazardous event ──────────────────

def _verdict_c_4_3(
    row: Dict[str, Any],
) -> Optional[Tuple[Verdict, str, List[Dict[str, str]]]]:
    """
    ISO 26262-3 §7.4.4.3 — a safety goal shall be determined for each
    hazardous event with ASIL A, B, C, or D.

    This is a PARTIAL deterministic check:

      1. not_applicable=True → n/a (no event to derive a goal from)
      2. ASIL = QM (or absent) → pass/conditional based on safety_goal
         presence. QM doesn't require a safety goal; if one is present
         anyway, surface for reviewer to confirm intent.
      3. ASIL = A/B/C/D → return None (LLM judges whether the goal text
         actually addresses the event; that's a substantive read, not a
         table lookup).

    This is the only deterministic dispatch in the module that can
    return None for a known question — try_deterministic_verdict's
    caller falls through to the LLM in that case.
    """
    refs = _build_assessment_refs(row)

    # Case 1: not applicable — no event, no goal expected, ever.
    if row.get("not_applicable") is True:
        reason = row.get("not_applicable_reason") or "row marked not applicable"
        rationale = (
            f"Row marked not applicable ({reason}); no safety goal required. "
            f"ISO 26262-3 §7.4.4.3 applies only to hazardous events with "
            f"ASIL A–D."
        )
        return ("n/a", rationale, refs)

    asil        = row.get("asil")
    safety_goal = (row.get("safety_goal") or "").strip()
    has_goal    = bool(safety_goal)

    # Case 2: QM (or no ASIL assigned). Goal is not required.
    #
    # We treat asil=None the same as QM here because the HARA service
    # writes asil=None for QM rows in some paths (see is_qm branch in
    # risk_assessment_service.py). C-4.1 catches the missing-asil case
    # as a fail at the classification level, so we don't double-report
    # it here — we just judge the safety-goal presence.
    is_qm = (asil is None or asil == "QM")
    if is_qm:
        asil_label = asil or "absent"
        if not has_goal:
            rationale = (
                f"ASIL is {asil_label}. ISO 26262-3 §7.4.4.3 requires safety "
                f"goals for ASIL A–D only — none required for QM. Row has no "
                f"safety goal. Consistent."
            )
            return ("pass", rationale, refs)

        # QM + goal present — likely reviewer-added for ALARP or policy.
        # Flag for confirmation rather than fail; this is a legitimate
        # editorial choice that the verification shouldn't punish.
        rationale = (
            f"ASIL is {asil_label}. ISO 26262-3 §7.4.4.3 does not require a "
            f"safety goal for QM rows, but this row defines one. Likely "
            f"reviewer-added for ALARP, defense-in-depth, or organizational "
            f"policy. Confirm this is intentional."
        )
        return ("conditionally_pass", rationale, refs)

    # Case 3: ASIL A/B/C/D — fall through to LLM. The substantive
    # "does the goal actually address the hazardous event" check needs
    # natural-language judgment, which is what C-4.3's prompt guidance
    # already covers.
    return None


# ── Helper ───────────────────────────────────────────────────────────────────

def _build_assessment_refs(row: Dict[str, Any]) -> List[Dict[str, str]]:
    """
    Build the EntityReference list for the UI deep-link.

    For per_risk_assessment rows, the row carries hazard_id and
    operating_scenario_id. We emit one reference pointing at the
    assessment so the "Open in HARA" button takes the reviewer to the
    risk-assessment drawer for that pair.
    """
    hazard_id = row.get("hazard_id") or ""
    os_id     = row.get("operating_scenario_id") or ""
    if not hazard_id or not os_id:
        return []
    return [{
        "entity_type": "assessment",
        "entity_id":   f"{hazard_id}:{os_id}",
    }]