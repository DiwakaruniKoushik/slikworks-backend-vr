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
- String fields: stripped of leading/trailing whitespace before compare.
- None and "" treated as equal (both = "missing").
- Other types compared by equality.

For whole_document rows: there's no per-field snapshot. We compare the
row result's `document_updated_at` against the HARA's current
`updated_at`. Any difference = stale.

This is a pure-ish module — it does I/O only via HaraDataLoader, which
is already cached per request. The caller (GET results endpoint) builds
one loader and passes it in for every row.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from app.evaluator import row_key as rowkey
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

    # ── Resolve current entity for orphan check ──────────────────────────────

    current_entity = await _resolve_current_entity(loader, parsed)
    if current_entity is _ORPHANED:
        return False, [], True

    # ── whole_document — timestamp comparison ────────────────────────────────

    if entity_type == "whole_document":
        snapshot_ts = row_doc.get("document_updated_at")
        current_ts  = current_entity.get("hara_updated_at") if current_entity else None
        if snapshot_ts is None or current_ts is None:
            return False, [], False
        if not _timestamps_equal(snapshot_ts, current_ts):
            return True, [StaleFieldDiff(
                field="document_updated_at",
                snapshot_value=_coerce(snapshot_ts),
                current_value=_coerce(current_ts),
            )], False
        return False, [], False

    # ── Other scopes — field-by-field snapshot comparison ───────────────────

    snapshot = row_doc.get("snapshot") or {}
    if not snapshot:
        # No fields to compare; the row's not stale even if the entity changed.
        # This happens with scopes that intentionally store empty snapshots
        # (currently none — but defensive).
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
        - None for whole_document (caller handles separately)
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

    if entity_type == "whole_document":
        # Resolved separately by compute_staleness — return the HARA doc
        # so the caller has access to updated_at.
        hara = await loader.get_hara()
        return {"hara_updated_at": hara.get("updated_at")}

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


# ── Timestamp comparison (defensive) ─────────────────────────────────────────

def _timestamps_equal(a: Any, b: Any) -> bool:
    """
    Compare two timestamps, tolerant of type mismatch.

    The HARA's `updated_at` and the snapshot's `document_updated_at` SHOULD
    be the same type (both datetimes), but in practice we've seen the
    HARA's updated_at stored as an ISO 8601 string (e.g.
    '2026-06-15T20:14:35.291258') by some HARA backend code paths, while
    the snapshot may be a BSON datetime. Mixing those naively would flag
    every fresh whole_document evaluation as stale even though they
    represent the same instant.

    This function normalises both sides to a comparable representation
    before equality testing:
        - datetime objects → naive UTC datetime (drop tz info if any)
        - ISO strings      → parsed datetime, then naive UTC
        - other types      → string-compared as a fallback

    Returns True iff the two timestamps are equal once normalised.
    """
    a_norm = _to_comparable_datetime(a)
    b_norm = _to_comparable_datetime(b)
    return a_norm == b_norm


def _to_comparable_datetime(v: Any) -> Any:
    """
    Normalise a timestamp value into a naive UTC datetime, or return the
    original value if we can't parse it. Two values are equal iff this
    function maps them to the same result.
    """
    if v is None:
        return None

    if isinstance(v, datetime):
        # Strip tz if present; HARA writes naive timestamps
        if v.tzinfo is not None:
            return v.astimezone(timezone.utc).replace(tzinfo=None)
        return v

    if isinstance(v, str):
        # Strip trailing Z for fromisoformat compatibility (Python 3.10
        # doesn't accept the literal Z suffix). 3.11+ does, but better safe.
        s = v.strip()
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(s)
            if parsed.tzinfo is not None:
                return parsed.astimezone(timezone.utc).replace(tzinfo=None)
            return parsed
        except (ValueError, TypeError):
            # Couldn't parse — fall back to raw string compare. Defensive.
            return v

    # Last-resort fallback — string representation. Two opaque types
    # compare equal iff their str() forms are equal.
    return str(v)


def _coerce(v: Any) -> Any:
    """
    Coerce a value into a JSON-serializable form for inclusion in the
    StaleFieldDiff response. datetimes pass through (Pydantic handles them).
    """
    return v