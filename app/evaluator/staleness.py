# app/evaluator/staleness.py

"""
Staleness detection for stored verification result rows.

Option C update
---------------
Staleness is now PERSISTED on the result document. The runtime code path
is no longer "compute on GET" — it's "compute on FMEA/HARA change, then
read off the doc". The recompute service (`recompute_for_analysis` in
verification_result_service.py) calls into this module to do the actual
flag computation in bulk.

Two entry points:

    compute_staleness(loader, row_doc) -> (stale, diff, orphaned)
        Original async path. Loads the live entity from the loader on
        demand. KEPT for backfill compatibility — the backfill script
        instantiates a loader per-analysis and calls this. Not used by
        the request path anymore.

    compute_staleness_from_lookup(row_doc, lookup) -> (stale, diff, orphaned)
        New SYNCHRONOUS path. Takes a pre-built `lookup` dict that contains
        all entities for the analysis, projected into snapshot shape. Use
        this when computing staleness for many rows of the same analysis —
        the lookup is built once, then 2000 row checks become 2000 dict
        lookups (no I/O per row).

Lookup dict shape
-----------------
Keyed by SCOPE name (not entity_type prefix) because that mirrors how the
loaders organize their `load_*` methods. Inside compute_staleness_from_lookup,
parsed.entity_type is mapped to its scope.

    {
        "per_hazard":          { hazard_id: snapshot_dict, ... },
        "per_scenario":        { os_id: snapshot_dict, ... },
        "per_risk_assessment": { f"{hazard_id}:{os_id}": snapshot_dict, ... },
        "per_safety_goal":     { sg_id: snapshot_dict, ... },
        "per_row":             { detection_control_id: snapshot_dict, ... },
        "per_component":       { component_id: snapshot_dict, ... },
        "whole_document":      { "content_hash": "<sha256>" },
    }

Builders for the lookup live in `build_lookup_for_analysis` (below) so the
recompute service has one call site to populate it.

Comparison rules (unchanged from before)
----------------------------------------
- Per-entity rows: field-by-field over the LLM-visible snapshot.
- whole_document rows: content-hash comparison (SHA-256).
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

from app.evaluator import row_key as rowkey
from app.models.verification_result import StaleFieldDiff


log = logging.getLogger(__name__)


# ── Entity-type → scope mapping ──────────────────────────────────────────────
# Used by compute_staleness_from_lookup to find the right slice of the
# pre-built lookup dict. The reverse mapping (scope → loader method) lives
# in build_lookup_for_analysis below.

_ENTITY_TYPE_TO_SCOPE = {
    "hazard":            "per_hazard",
    "scenario":          "per_scenario",
    "assessment":        "per_risk_assessment",
    "safety_goal":       "per_safety_goal",
    "detection_control": "per_row",
    "component":         "per_component",
    "whole_document":    "whole_document",
}


# ── Sentinel ─────────────────────────────────────────────────────────────────

_ORPHANED = object()


# ── Public API — sync lookup-based variant (Option C primary path) ───────────

def compute_staleness_from_lookup(
    row_doc: Dict[str, Any],
    lookup:  Dict[str, Dict[str, Any]],
) -> Tuple[bool, List[StaleFieldDiff], bool]:
    """
    Compute (stale, stale_diff, orphaned) using a pre-built per-analysis
    lookup dict. Synchronous — no DB I/O.

    The lookup must be built once via `build_lookup_for_analysis` and reused
    across all rows of the same analysis.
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
    if entity_type == "whole_document":
        stored_hash = row_doc.get("content_hash")
        if not stored_hash:
            # Legacy row with no content_hash — treat as not stale.
            return False, [], False

        wd_slice    = lookup.get("whole_document") or {}
        current_hash = wd_slice.get("content_hash")
        if not current_hash:
            return False, [], False
        if stored_hash == current_hash:
            return False, [], False

        return True, [StaleFieldDiff(
            field="content",
            snapshot_value=stored_hash[:12],
            current_value=current_hash[:12],
        )], False

    # ── Per-entity rows — resolve via lookup, then field-diff ───────────────
    current_entity = _resolve_from_lookup(parsed, lookup)
    if current_entity is _ORPHANED:
        return False, [], True

    snapshot = row_doc.get("snapshot") or {}
    if not snapshot:
        return False, [], False

    return _diff_snapshot(snapshot, current_entity)


def _resolve_from_lookup(
    parsed: tuple,
    lookup: Dict[str, Dict[str, Any]],
) -> Any:
    """Look up the live entity in the pre-built lookup dict, or _ORPHANED."""
    entity_type = parsed[0]
    scope       = _ENTITY_TYPE_TO_SCOPE.get(entity_type)
    if scope is None or scope == "whole_document":
        # Unknown type, or whole_document (handled by caller)
        return _ORPHANED

    scope_slice = lookup.get(scope) or {}

    # Key formation depends on entity_type:
    #   assessment uses composite "<hazard_id>:<os_id>"
    #   everything else uses the single id at parsed[1]
    if entity_type == "assessment":
        key = f"{parsed[1]}:{parsed[2]}"
    else:
        key = parsed[1]

    entity = scope_slice.get(key)
    return entity if entity is not None else _ORPHANED


# ── Public API — async loader-based variant (KEPT for backfill compat) ───────

async def compute_staleness(
    *,
    loader:  Any,
    row_doc: Dict[str, Any],
) -> Tuple[bool, List[StaleFieldDiff], bool]:
    """
    Original async path. Loads the live entity from the loader on demand.
    Equivalent to compute_staleness_from_lookup but slower for bulk work
    (one loader call per row).

    Kept for any callers that have a loader but not a lookup. The backfill
    script uses this indirectly via `recompute_for_analysis`, which builds
    a lookup and uses the sync variant internally.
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

    if entity_type == "whole_document":
        stored_hash = row_doc.get("content_hash")
        if not stored_hash:
            return False, [], False
        try:
            current_row  = await loader.load_whole_document_row()
            current_hash = current_row.get("content_hash")
        except Exception:
            log.exception("Failed to compute current whole_document hash")
            return False, [], False
        if not current_hash:
            return False, [], False
        if stored_hash == current_hash:
            return False, [], False
        return True, [StaleFieldDiff(
            field="content",
            snapshot_value=stored_hash[:12],
            current_value=current_hash[:12],
        )], False

    current_entity = await _resolve_current_entity(loader, parsed)
    if current_entity is _ORPHANED:
        return False, [], True

    snapshot = row_doc.get("snapshot") or {}
    if not snapshot:
        return False, [], False

    return _diff_snapshot(snapshot, current_entity)


# ── Lookup builder (used by recompute service) ───────────────────────────────

async def build_lookup_for_analysis(
    loader:        Any,
    needed_scopes: set[str],
) -> Dict[str, Dict[str, Any]]:
    """
    Build the per-analysis lookup dict.

    `needed_scopes` tells us which slices to populate — if no results for
    this analysis reference per_safety_goal rows, we skip that load. This
    is a real cost saving for HARA reviews that haven't run all five
    scopes' worth of questions.

    Each loader exposes only the scope methods relevant to its analysis
    type — HARA loader has the four per_* HARA methods, FMEA loader has
    per_row + per_component. Calling a missing method would AttributeError,
    so we guard each branch with `hasattr` to be safe.
    """
    lookup: Dict[str, Dict[str, Any]] = {}

    # whole_document — every loader implements this
    if "whole_document" in needed_scopes:
        try:
            row  = await loader.load_whole_document_row()
            lookup["whole_document"] = {"content_hash": row.get("content_hash")}
        except Exception:
            log.exception("Failed to load whole_document for staleness lookup")
            lookup["whole_document"] = {}

    # HARA scopes
    if "per_hazard" in needed_scopes and hasattr(loader, "get_hazards"):
        try:
            hazards = await loader.get_hazards()
            lookup["per_hazard"] = {
                h.get("hazard_id"): _hazard_snapshot_shape(h) for h in hazards
            }
        except Exception:
            log.exception("Failed to load hazards for staleness lookup")
            lookup["per_hazard"] = {}

    if "per_scenario" in needed_scopes and hasattr(loader, "get_scenarios"):
        try:
            scenarios = await loader.get_scenarios()
            lookup["per_scenario"] = {
                s.get("operating_scenario_id"): _scenario_snapshot_shape(s)
                for s in scenarios
            }
        except Exception:
            log.exception("Failed to load scenarios for staleness lookup")
            lookup["per_scenario"] = {}

    if "per_risk_assessment" in needed_scopes and hasattr(loader, "load_per_risk_assessment_rows"):
        try:
            rows = await loader.load_per_risk_assessment_rows()
            lookup["per_risk_assessment"] = {
                f"{r.get('hazard_id')}:{r.get('operating_scenario_id')}": _assessment_snapshot_shape(r)
                for r in rows
            }
        except Exception:
            log.exception("Failed to load risk assessments for staleness lookup")
            lookup["per_risk_assessment"] = {}

    if "per_safety_goal" in needed_scopes and hasattr(loader, "load_per_safety_goal_rows"):
        try:
            rows = await loader.load_per_safety_goal_rows()
            lookup["per_safety_goal"] = {
                r.get("safety_goal_id"): _safety_goal_snapshot_shape(r) for r in rows
            }
        except Exception:
            log.exception("Failed to load safety goals for staleness lookup")
            lookup["per_safety_goal"] = {}

    # FMEA scopes
    if "per_row" in needed_scopes and hasattr(loader, "load_per_row_rows"):
        try:
            rows = await loader.load_per_row_rows()
            lookup["per_row"] = {
                r.get("detection_control_id"): _per_row_snapshot_shape(r) for r in rows
            }
        except Exception:
            log.exception("Failed to load FMEA per_row rows for staleness lookup")
            lookup["per_row"] = {}

    if "per_component" in needed_scopes and hasattr(loader, "load_per_component_rows"):
        try:
            rows = await loader.load_per_component_rows()
            lookup["per_component"] = {
                r.get("component_id"): _per_component_snapshot_shape(r) for r in rows
            }
        except Exception:
            log.exception("Failed to load FMEA per_component rows for staleness lookup")
            lookup["per_component"] = {}

    return lookup


def derive_needed_scopes(row_keys: List[str]) -> set[str]:
    """
    Given a list of row_keys from result docs, return the set of scope
    names needed to build the lookup. Used by recompute_for_analysis to
    avoid loading slices nothing references.
    """
    scopes: set[str] = set()
    for rk in row_keys:
        try:
            parsed = rowkey.parse(rk)
        except ValueError:
            continue
        scope = _ENTITY_TYPE_TO_SCOPE.get(parsed[0])
        if scope:
            scopes.add(scope)
    return scopes


# ── Async loader-based resolution (still used by compute_staleness) ──────────

async def _resolve_current_entity(loader: Any, parsed: tuple) -> Any:
    """
    Async resolution via direct loader calls. Used only by the loader-based
    `compute_staleness`. The lookup-based path uses `_resolve_from_lookup`.
    """
    entity_type = parsed[0]

    if entity_type == "hazard":
        hazards = await loader.get_hazards()
        h = next((x for x in hazards if x.get("hazard_id") == parsed[1]), None)
        return _hazard_snapshot_shape(h) if h else _ORPHANED

    if entity_type == "scenario":
        scenarios = await loader.get_scenarios()
        s = next((x for x in scenarios if x.get("operating_scenario_id") == parsed[1]), None)
        return _scenario_snapshot_shape(s) if s else _ORPHANED

    if entity_type == "assessment":
        rows = await loader.load_per_risk_assessment_rows()
        match = next(
            (r for r in rows
             if r.get("hazard_id") == parsed[1]
             and r.get("operating_scenario_id") == parsed[2]),
            None,
        )
        return _assessment_snapshot_shape(match) if match else _ORPHANED

    if entity_type == "safety_goal":
        rows = await loader.load_per_safety_goal_rows()
        match = next((r for r in rows if r.get("safety_goal_id") == parsed[1]), None)
        return _safety_goal_snapshot_shape(match) if match else _ORPHANED

    if entity_type == "detection_control":
        rows = await loader.load_per_row_rows()
        match = next((r for r in rows if r.get("detection_control_id") == parsed[1]), None)
        return _per_row_snapshot_shape(match) if match else _ORPHANED

    if entity_type == "component":
        rows = await loader.load_per_component_rows()
        match = next((r for r in rows if r.get("component_id") == parsed[1]), None)
        return _per_component_snapshot_shape(match) if match else _ORPHANED

    return _ORPHANED


# ── Field-by-field comparator (shared by both paths) ─────────────────────────

def _diff_snapshot(
    snapshot:       Dict[str, Any],
    current_entity: Dict[str, Any],
) -> Tuple[bool, List[StaleFieldDiff], bool]:
    """Diff stored snapshot vs current entity. Returns (stale, diffs, orphaned=False)."""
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


# ── Snapshot-shape projections (unchanged) ───────────────────────────────────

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


def _per_row_snapshot_shape(r: dict) -> dict:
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
    return {
        "componentName":     r.get("component_name"),
        "componentType":     r.get("component_type"),
        "failureModesCount": r.get("failure_modes_count"),
    }


# ── Field comparison (unchanged) ─────────────────────────────────────────────

def _values_differ(a: Any, b: Any) -> bool:
    return _normalize(a) != _normalize(b)


def _normalize(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, str):
        stripped = v.strip()
        return None if stripped == "" else stripped
    if isinstance(v, list):
        return [_normalize(x) for x in v]
    return v


def _coerce(v: Any) -> Any:
    return v