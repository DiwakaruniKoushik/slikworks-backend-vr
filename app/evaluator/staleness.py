# app/evaluator/staleness.py

"""
Staleness detection for stored verification result rows.

For each row result we hold a snapshot of the entity fields the LLM saw
at evaluation time. When the user later opens the review, we compare
the snapshot against the current state of the entity and flag the row
as:
    - stale     — the entity still exists but at least one snapshot field
                  has changed since evaluation
    - orphaned  — the entity referenced by row_key no longer exists in
                  the analysis (was deleted)

Both flags are computed on read, never persisted. The row result
document on disk only stores the snapshot — staleness/orphan status are
recomputed on every GET so they reflect the live analysis state.

Comparison rules (recap of design decision):
- Per-entity rows: field-by-field over the LLM-visible snapshot.
  String fields stripped of leading/trailing whitespace before compare;
  None and "" treated as equal (both = "missing").
- whole_document rows: content-hash comparison (SHA-256 over the
  LLM-visible payload with timestamp + audit fields stripped). The old
  timestamp-based comparison produced false positives because the
  source analysis's updated_at gets bumped by routine writes (autosave,
  banner dismissal, status change) that don't change content the LLM saw.
  See app/evaluator/content_hash.py.

Loader parameter
----------------
This module accepts any analysis data loader as the `loader` parameter
(typed as Any). The loader's class type isn't enforced — what matters is
that the loader implements the methods this module calls for each
entity_type encountered:

    - load_whole_document_row()         — any loader (HARA, FMEA, future)
    - get_hazards / get_scenarios / load_per_*_rows  — HARA-specific
    - load_per_row_rows / load_per_component_rows    — FMEA-specific

The caller (GET results endpoint) picks the right loader based on
review.analysis_type. Since each entity_type prefix in a row_key is
unique to one analysis type (e.g. "hazard:" → HARA, "detection_control:"
→ FMEA), the dispatch below disambiguates by entity_type without needing
an explicit analysis_type parameter.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from app.evaluator import row_key as rowkey
from app.evaluator.content_hash import compute_whole_document_content_hash
from app.models.verification_result import StaleFieldDiff


log = logging.getLogger(__name__)


# ── Public API ───────────────────────────────────────────────────────────────

async def compute_staleness(
    *,
    loader:  Any,                       # HARA or FMEA loader; duck-typed
    row_doc: Dict[str, Any],
) -> Tuple[bool, List[StaleFieldDiff], bool]:
    """
    Compute (stale, stale_diff, orphaned) for one stored row result.

    Returns:
        stale     — bool
        stale_diff — list of StaleFieldDiff (empty when not stale or orphaned)
        orphaned  — bool. When True, stale is also implicitly True but
                    `stale` is returned False to keep the two signals
                    distinct in the UI ("entity deleted" ≠ "entity changed").
    """
    row_key_str = row_doc.get("row_key")
    if not row_key_str:
        return False, [], False

    try:
        parsed = rowkey.parse(row_key_str)
    except ValueError as e:
        log.warning("Unparseable row_key %r: %s", row_key_str, e)
        return False, [], False

    entity_type = parsed[0]

    # ── whole_document — content-hash comparison ────────────────────────────
    #
    # Handled BEFORE _resolve_current_entity because we need the freshly-built
    # whole_document row (which carries content_hash), not a stripped-down
    # snapshot shape. Easier to inline the comparison here.
    #
    # Works for any analysis type — every loader implements
    # load_whole_document_row() and writes a content_hash field on the
    # returned row.

    if entity_type == "whole_document":
        stored_hash = row_doc.get("content_hash")
        if not stored_hash:
            # Legacy row written before the content-hash fix. We intentionally
            # treat these as not-stale rather than always-stale: surfacing a
            # diff we can't actually verify would be a false positive. Next
            # re-evaluation populates content_hash and staleness becomes
            # accurate again.
            log.debug(
                "whole_document row %s has no content_hash (legacy); treating as not stale",
                row_doc.get("_id"),
            )
            return False, [], False

        try:
            current_row     = await loader.load_whole_document_row()
            current_hash    = current_row.get("content_hash")
        except Exception:
            log.exception("Failed to compute current whole_document hash")
            return False, [], False

        if not current_hash:
            return False, [], False

        if stored_hash == current_hash:
            return False, [], False

        # Content has changed. Single-entry diff so the UI hover-card has
        # something to render.
        return True, [StaleFieldDiff(
            field="content",
            snapshot_value=stored_hash[:12],
            current_value=current_hash[:12],
        )], False

    # ── Resolve current entity for per-entity rows ──────────────────────────
    #
    # Dispatched on entity_type prefix — each prefix is unique to one
    # analysis type so no analysis_type param is needed. HARA prefixes:
    # hazard, scenario, assessment, safety_goal. FMEA prefixes:
    # detection_control, component.

    current_entity = await _resolve_current_entity(loader, parsed)
    if current_entity is _ORPHANED:
        return False, [], True

    # ── Field-by-field snapshot comparison ──────────────────────────────────

    snapshot = row_doc.get("snapshot") or {}
    if not snapshot:
        # No fields to compare; the row's not stale even if the entity changed.
        return False, [], False

    diffs: List[StaleFieldDiff] = []
    for field, snapshot_value in snapshot.items():
        current_value = current_entity.get(field) if current_entity else None
        if _values_differ(snapshot_value, current_value):
            diffs.append(StaleFieldDiff(
                field=field,
                snapshot_value=_coerce(snapshot_value),
                current_value=_coerce(current_value),
            ))

    return (len(diffs) > 0), diffs, False


# ── Sentinel & resolution ────────────────────────────────────────────────────

_ORPHANED = object()  # sentinel returned by _resolve_current_entity for missing entities


async def _resolve_current_entity(
    loader: Any,
    parsed: tuple,
) -> Any:
    """
    Look up the live entity that this row_key refers to. Returns:
        - a dict shaped like the snapshot (same keys) for comparison
        - the _ORPHANED sentinel if the entity no longer exists

    Dispatch is by entity_type prefix in the parsed row_key. Each prefix
    maps to exactly one analysis type's loader method:

      HARA:  hazard / scenario / assessment / safety_goal
      FMEA:  detection_control / component

    Whole_document is handled directly in compute_staleness above and
    never reaches this function.
    """
    entity_type = parsed[0]

    # ── HARA branches ───────────────────────────────────────────────────────

    if entity_type == "hazard":
        hazard_id = parsed[1]
        hazards = await loader.get_hazards()
        h = next((x for x in hazards if x.get("hazard_id") == hazard_id), None)
        if not h:
            return _ORPHANED
        return _hazard_snapshot_shape(h)

    if entity_type == "scenario":
        os_id = parsed[1]
        scenarios = await loader.get_scenarios()
        s = next((x for x in scenarios if x.get("operating_scenario_id") == os_id), None)
        if not s:
            return _ORPHANED
        return _scenario_snapshot_shape(s)

    if entity_type == "assessment":
        hazard_id, os_id = parsed[1], parsed[2]
        rows = await loader.load_per_risk_assessment_rows()
        match = next(
            (r for r in rows
             if r.get("hazard_id") == hazard_id and r.get("operating_scenario_id") == os_id),
            None,
        )
        if not match:
            return _ORPHANED
        return _assessment_snapshot_shape(match)

    if entity_type == "safety_goal":
        sg_id = parsed[1]
        rows = await loader.load_per_safety_goal_rows()
        match = next((r for r in rows if r.get("safety_goal_id") == sg_id), None)
        if not match:
            return _ORPHANED
        return _safety_goal_snapshot_shape(match)

    # ── FMEA branches (chunk A) ─────────────────────────────────────────────

    if entity_type == "detection_control":
        dc_id = parsed[1]
        rows = await loader.load_per_row_rows()
        match = next((r for r in rows if r.get("detection_control_id") == dc_id), None)
        if not match:
            return _ORPHANED
        return _per_row_snapshot_shape(match)

    if entity_type == "component":
        comp_id = parsed[1]
        rows = await loader.load_per_component_rows()
        match = next((r for r in rows if r.get("component_id") == comp_id), None)
        if not match:
            return _ORPHANED
        return _per_component_snapshot_shape(match)

    # Unknown entity type
    return _ORPHANED


# ── Snapshot-shape projections ───────────────────────────────────────────────
#
# Each row scope writes a fixed-shape snapshot to MongoDB. To compare against
# the live entity, we project the live entity into the SAME shape using the
# SAME keys. Anything we don't snapshot, we don't compare — keeps staleness
# signals focused.

# HARA shapes — unchanged from prior chunks.

def _hazard_snapshot_shape(h: dict) -> dict:
    return {
        "name":        h.get("name"),
        "description": h.get("description"),
    }


def _scenario_snapshot_shape(s: dict) -> dict:
    return {
        "name":              s.get("name") or s.get("operating_scenario_id"),
        "description":       s.get("scenario"),
        "operatingMode":     s.get("operating_mode"),
        "exposure":          s.get("exposure"),
        "exposureRationale": s.get("exposure_rationale"),
        "correctUse":        s.get("correct_use"),
        "incorrectUse":      s.get("incorrect_use"),
    }


def _assessment_snapshot_shape(r: dict) -> dict:
    return {
        "hazardId":                 r.get("hazard_id"),
        "scenarioId":               r.get("operating_scenario_id"),
        "hazardousEvent":           r.get("hazardous_event"),
        "severity":                 r.get("severity"),
        "severityRationale":        r.get("severity_rationale"),
        "controllability":          r.get("controllability"),
        "controllabilityRationale": r.get("controllability_rationale"),
        "exposure":                 r.get("exposure"),
        "exposureRationale":        r.get("exposure_rationale"),
        "asil":                     r.get("asil"),
    }


def _safety_goal_snapshot_shape(r: dict) -> dict:
    return {
        "name":          r.get("safety_goal_id"),
        "description":   r.get("safety_goal"),
        "asil":          r.get("asil"),
        "safeState":     r.get("safe_state"),
        "operatingMode": None,
    }


# FMEA shapes — chunk A.

def _per_row_snapshot_shape(r: dict) -> dict:
    """
    Mirrors FmeaDataLoader.load_per_row_rows()'s `snapshot` dict.

    Keys exactly match what the loader writes into row["snapshot"] — same
    camelCase keys, same value types — so the field-by-field comparator
    can diff them directly.
    """
    return {
        "componentName":           r.get("component_name"),
        "failureMode":             r.get("failure_mode"),
        "systemEffectId":          r.get("system_effect_id"),
        "severity":                r.get("severity"),
        "severityRationale":       r.get("severity_rationale"),
        "causeId":                 r.get("cause_id"),
        "occurrence":              r.get("occurrence"),
        "designPreventionControl": r.get("design_prevention_control"),
        "safetyMeasureIds":        r.get("safety_measure_ids"),
        "detectability":           r.get("detectability"),
        "detectabilityRationale":  r.get("detectability_rationale"),
        "rpn":                     r.get("rpn"),
        "actionPriority":          r.get("action_priority"),
    }


def _per_component_snapshot_shape(r: dict) -> dict:
    """Mirrors FmeaDataLoader.load_per_component_rows()'s `snapshot` dict."""
    return {
        "componentName":     r.get("component_name"),
        "componentType":     r.get("component_type"),
        "failureModesCount": r.get("failure_modes_count"),
    }


# ── Field comparison ─────────────────────────────────────────────────────────

def _values_differ(a: Any, b: Any) -> bool:
    """
    Compare two snapshot values. Rules (per design decision):
        - None and "" treated as equal (both = "missing")
        - Strings stripped before compare
        - Lists compared element-by-element after both pass through _normalize
        - Anything else: standard equality
    """
    a_norm = _normalize(a)
    b_norm = _normalize(b)
    return a_norm != b_norm


def _normalize(v: Any) -> Any:
    """Apply comparison rules to a single value."""
    if v is None:
        return None
    if isinstance(v, str):
        stripped = v.strip()
        return None if stripped == "" else stripped
    if isinstance(v, list):
        # Lists are compared as-is (order-sensitive). For FMEA's
        # safetyMeasureIds where order doesn't matter, the loader writes
        # them in their stored order and reads in their stored order, so
        # a real change is detectable. If the FMEA backend ever reorders
        # safety_measure_ids without semantic change, switch this to
        # sorted-equality comparison.
        return [_normalize(x) for x in v]
    return v


def _coerce(v: Any) -> Any:
    """JSON-serialize-safe coercion for inclusion in StaleFieldDiff response."""
    return v