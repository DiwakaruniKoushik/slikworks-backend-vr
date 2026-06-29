# app/evaluator/row_key.py

"""
Row key build + parse helpers.

A row key uniquely identifies what entity a verification result refers to.
Format is `<entity_type>:<id>` (or just `whole_document` for the unscoped
case).

HARA examples:
    hazard:H001
    scenario:OS1
    assessment:H001:OS1                  (hazard_id:operating_scenario_id)
    safety_goal:SG-002

FMEA examples (chunk A):
    detection_control:<uuid>             (per_row scope)
    component:<uuid>                     (per_component scope)

Cross-analysis:
    whole_document

We use human-readable IDs for HARA (H001, OS1, SG-002) for readability in
logs and deep links. FMEA uses UUIDs because the form-sheet generator
assigns uuid.uuid4() to every entity (see fmea-backend
form_sheet_generator.py). UUIDs contain hyphens but never colons, so
`split(":")` parsing remains unambiguous.

Why this matters:
    - `hara_risk_assessments.scenario_id` is a Mongo ObjectId.
    - `hara_risk_assessments.hazard_id` is a human-readable string.
    - `hara_operating_scenarios.operating_scenario_id` is "OS1".
The data loader resolves the ObjectId to the human-readable
operating_scenario_id before building the row key.

For FMEA, the form-sheet generator's UUID assignment guarantees global
uniqueness within an FMEA — DC IDs and component IDs never collide, so
the simple `<type>:<uuid>` form suffices for both per_row and
per_component scopes (no compound keys needed).
"""

from __future__ import annotations

from typing import Literal, Optional, Tuple


# ── Build ─────────────────────────────────────────────────────────────────────

WHOLE_DOCUMENT_KEY = "whole_document"


def hazard_key(hazard_id: str) -> str:
    return f"hazard:{hazard_id}"


def scenario_key(operating_scenario_id: str) -> str:
    return f"scenario:{operating_scenario_id}"


def assessment_key(hazard_id: str, operating_scenario_id: str) -> str:
    return f"assessment:{hazard_id}:{operating_scenario_id}"


def safety_goal_key(safety_goal_id: str) -> str:
    return f"safety_goal:{safety_goal_id}"


def per_row_key(detection_control_id: str) -> str:
    """
    FMEA per_row scope — one row per detection control in the form sheet.

    `detection_control_id` is a UUID assigned by the FMEA backend's
    form-sheet generator. Globally unique within an FMEA.
    """
    return f"detection_control:{detection_control_id}"


def component_key(component_id: str) -> str:
    """
    FMEA per_component scope — one row per architecture component.

    `component_id` is the UUID from `architecture.components[].id` — the
    same UUID the form sheet references as `componentId`.
    """
    return f"component:{component_id}"


def whole_document_key() -> str:
    return WHOLE_DOCUMENT_KEY


# ── Parse ─────────────────────────────────────────────────────────────────────

ParsedRowKey = Tuple[str, ...]
"""
Parsed shape:
    ("hazard", "H001")
    ("scenario", "OS1")
    ("assessment", "H001", "OS1")
    ("safety_goal", "SG-002")
    ("detection_control", "<uuid>")
    ("component", "<uuid>")
    ("whole_document",)
"""


def parse(row_key: str) -> ParsedRowKey:
    """
    Split a row_key into its components. Raises ValueError if malformed.
    """
    if row_key == WHOLE_DOCUMENT_KEY:
        return ("whole_document",)

    parts = row_key.split(":")
    if len(parts) < 2:
        raise ValueError(f"Malformed row_key: {row_key!r}")

    entity_type = parts[0]
    if entity_type == "hazard":
        if len(parts) != 2:
            raise ValueError(f"hazard key must be 'hazard:<id>', got {row_key!r}")
        return ("hazard", parts[1])

    if entity_type == "scenario":
        if len(parts) != 2:
            raise ValueError(f"scenario key must be 'scenario:<id>', got {row_key!r}")
        return ("scenario", parts[1])

    if entity_type == "assessment":
        if len(parts) != 3:
            raise ValueError(
                f"assessment key must be 'assessment:<hazardId>:<scenarioId>', got {row_key!r}"
            )
        return ("assessment", parts[1], parts[2])

    if entity_type == "safety_goal":
        if len(parts) != 2:
            raise ValueError(f"safety_goal key must be 'safety_goal:<id>', got {row_key!r}")
        return ("safety_goal", parts[1])

    if entity_type == "detection_control":
        if len(parts) != 2:
            raise ValueError(
                f"detection_control key must be 'detection_control:<uuid>', got {row_key!r}"
            )
        return ("detection_control", parts[1])

    if entity_type == "component":
        if len(parts) != 2:
            raise ValueError(
                f"component key must be 'component:<uuid>', got {row_key!r}"
            )
        return ("component", parts[1])

    raise ValueError(f"Unknown entity_type in row_key: {row_key!r}")


def entity_type_of(row_key: str) -> str:
    """Return just the entity_type prefix of a row_key."""
    parsed = parse(row_key)
    return parsed[0]