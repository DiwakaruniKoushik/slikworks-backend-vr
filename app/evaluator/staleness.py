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
                  the HARA (was deleted)

Both flags are computed on read, never persisted. The row result
document on disk only stores the snapshot — staleness/orphan status are
recomputed on every GET so they reflect the live HARA state.

Comparison rules (recap of design decision):
- Per-entity rows: field-by-field over the LLM-visible snapshot.
  String fields stripped of leading/trailing whitespace before compare;
  None and "" treated as equal (both = "missing").
- whole_document rows: content-hash comparison (SHA-256 over the
  LLM-visible payload with timestamp + audit fields stripped). The old
  timestamp-based comparison produced false positives because the
  HARA's updated_at gets bumped by routine writes (autosave, banner
  dismissal, status change) that don't change content the LLM saw.
  See app/evaluator/content_hash.py.

This is a pure-ish module — it does I/O only via HaraDataLoader, which
is already cached per request. The caller (GET results endpoint) builds
one loader and passes it in for every row.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from app.evaluator import row_key as rowkey
from app.evaluator.content_hash import compute_whole_document_content_hash
from app.evaluator.data_loader import HaraDataLoader
from app.models.verification_result import StaleFieldDiff


log = logging.getLogger(__name__)


# ── Public API ───────────────────────────────────────────────────────────────

async def compute_staleness(
    *,
    loader:    HaraDataLoader,
    row_doc:   Dict[str, Any],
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

    if entity_type == "whole_document":
        stored_hash = row_doc.get("content_hash")
        if not stored_hash:
            # Legacy row written before the content-hash fix. We intentionally
            # treat these as not-stale rather than always-stale: surfacing a
            # diff we can't actually verify would be a false positive. Next
            # re-evaluation populates content_hash and staleness becomes
            # accurate again. See chat decision Q2.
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
            # Shouldn't happen (load_whole_document_row always sets it), but
            # defensively don't flag stale on missing current data.
            return False, [], False

        if stored_hash == current_hash:
            return False, [], False

        # Content has changed. Single-entry diff so the UI hover-card has
        # something to render. We deliberately don't list field-level
        # changes here — per-scope rows cover that granularity, and the
        # whole_document signal is intentionally binary.
        return True, [StaleFieldDiff(
            field="content",
            snapshot_value=stored_hash[:12],
            current_value=current_hash[:12],
        )], False

    # ── Resolve current entity for per-entity rows ──────────────────────────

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
    loader: HaraDataLoader,
    parsed: tuple,
) -> Any:
    """
    Look up the live entity that this row_key refers to. Returns:
        - a dict shaped like the snapshot (same keys) for comparison
        - the _ORPHANED sentinel if the entity no longer exists

    Note: whole_document is handled directly in compute_staleness and
    never reaches this function.
    """
    entity_type = parsed[0]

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
        # Reuse the loader's risk_assessment row builder, which already
        # joins assessment + hazard + scenario and skips orphans.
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

    # Unknown entity type
    return _ORPHANED


# ── Snapshot-shape projections ───────────────────────────────────────────────
#
# Each row scope writes a fixed-shape snapshot to MongoDB (see data_loader.py).
# To compare against the live entity, we project the live entity into the
# SAME shape using the SAME keys. Anything we don't snapshot, we don't
# compare — keeps staleness signals focused.

def _hazard_snapshot_shape(h: dict) -> dict:
    """Mirrors HaraDataLoader.load_per_hazard_rows()'s snapshot dict."""
    return {
        "name":        h.get("name"),
        "description": h.get("description"),
    }


def _scenario_snapshot_shape(s: dict) -> dict:
    """Mirrors HaraDataLoader.load_per_scenario_rows()'s snapshot dict."""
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
    """Mirrors HaraDataLoader.load_per_risk_assessment_rows()'s snapshot dict."""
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
    """Mirrors HaraDataLoader.load_per_safety_goal_rows()'s snapshot dict."""
    return {
        "name":          r.get("safety_goal_id"),
        "description":   r.get("safety_goal"),
        "asil":          r.get("asil"),
        "safeState":     r.get("safe_state"),
        "operatingMode": None,
    }


# ── Field comparison ─────────────────────────────────────────────────────────

def _values_differ(a: Any, b: Any) -> bool:
    """
    Compare two snapshot values. Rules (per design decision):
        - None and "" treated as equal (both = "missing")
        - Strings stripped before compare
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
    return v


def _coerce(v: Any) -> Any:
    """
    Coerce a value into a JSON-serializable form for inclusion in the
    StaleFieldDiff response. datetimes pass through (Pydantic handles them).
    """
    return v