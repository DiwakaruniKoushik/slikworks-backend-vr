# app/evaluator/row_key.py

"""
Row key build + parse helpers.

A row key uniquely identifies what entity a verification result refers to.
Format is `<entity_type>:<id>` (or just `whole_document` for the unscoped
case).

Examples:
    hazard:H001
    scenario:OS1
    assessment:H001:OS1                  (hazard_id:operating_scenario_id)
    safety_goal:SG-002
    whole_document

We use human-readable IDs (H001, OS1, SG-002) rather than Mongo ObjectIds
so row keys are stable across renames and readable in logs / deep links.

Why this matters:
    - `hara_risk_assessments.scenario_id` is a Mongo ObjectId.
    - `hara_risk_assessments.hazard_id` is a human-readable string.
    - `hara_operating_scenarios.operating_scenario_id` is "OS1".
The data loader resolves the ObjectId to the human-readable
operating_scenario_id before building the row key.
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

    raise ValueError(f"Unknown entity_type in row_key: {row_key!r}")


def entity_type_of(row_key: str) -> str:
    """Return just the entity_type prefix of a row_key."""
    parsed = parse(row_key)
    return parsed[0]