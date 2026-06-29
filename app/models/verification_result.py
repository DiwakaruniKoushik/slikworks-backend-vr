# app/models/verification_result.py

"""
Pydantic v2 models for verification question results.

One document per row result in the `verification_question_results`
collection. Each result is the LLM's verdict on one row (one hazard, one
scenario, one risk assessment, one safety goal, or the whole document)
for one question of one verification review.

Storage shape: snake_case in MongoDB, camelCase on the wire (matches
existing verification_review.py conventions).
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Literal, Optional

from bson import ObjectId
from pydantic import BaseModel, ConfigDict, Field, GetCoreSchemaHandler
from pydantic_core import core_schema


# ── ObjectId helper (matches verification_review.py's pattern) ────────────────

class PyObjectId(ObjectId):
    @classmethod
    def __get_pydantic_core_schema__(
        cls, source_type: Any, handler: GetCoreSchemaHandler
    ) -> core_schema.CoreSchema:
        def validate(value: Any) -> ObjectId:
            if isinstance(value, ObjectId):
                return value
            if isinstance(value, str):
                if not ObjectId.is_valid(value):
                    raise ValueError(f"Invalid ObjectId: {value}")
                return ObjectId(value)
            raise TypeError(f"ObjectId expected, got {type(value)}")

        return core_schema.union_schema([
            core_schema.is_instance_schema(ObjectId),
            core_schema.no_info_plain_validator_function(validate),
        ])

    @classmethod
    def __get_pydantic_json_schema__(cls, _schema: Any, _handler: Any) -> dict[str, Any]:
        return {"type": "string", "format": "objectid"}


# ── Literal types ─────────────────────────────────────────────────────────────

Verdict = Literal["pass", "fail", "conditionally_pass", "n/a"]

EntityType = Literal[
    # HARA entity types
    "hazard",
    "scenario",
    "assessment",
    "safety_goal",
    "vehicle_info",
    # FMEA entity types — emitted by FMEA verification result references.
    # Even though FMEA currently uses whole_document scope only, the LLM's
    # verdicts cite specific form-sheet entities (component, failure mode,
    # effect, cause, detection control) via the references[] array. Mirror
    # of the EntityType union in frontend types/verificationReview.ts (chunk 4a).
    "component",
    "failure_mode",
    "effect",
    "cause",
    "detection_control",
    # Cross-analysis — both HARA and FMEA use whole_document for review-level scopes
    "whole_document",
]


# ── Reference (an entity the LLM cited in its rationale) ─────────────────────

class EntityReference(BaseModel):
    """
    Points at a HARA entity the LLM cited in its rationale. Used by the UI
    to render deep links into HARA at the relevant tab + row.
    """
    entity_type: EntityType = Field(..., alias="entityType", serialization_alias="entityType")
    entity_id:   str        = Field(..., alias="entityId",   serialization_alias="entityId")

    model_config = ConfigDict(populate_by_name=True, serialize_by_alias=True)


# ── Reviewer override (optional, set when reviewer disagrees with LLM) ───────

class ReviewerOverride(BaseModel):
    verdict:        Verdict
    rationale:      str
    overridden_by:  str      = Field(..., alias="overriddenBy",  serialization_alias="overriddenBy")
    overridden_at:  datetime = Field(..., alias="overriddenAt",  serialization_alias="overriddenAt")

    model_config = ConfigDict(populate_by_name=True, serialize_by_alias=True)


# ── Stale diff (computed on GET, not persisted) ──────────────────────────────

class StaleFieldDiff(BaseModel):
    """One changed field between the stored snapshot and the live entity."""
    field:        str
    snapshot_value: Optional[Any] = Field(None, alias="snapshotValue", serialization_alias="snapshotValue")
    current_value: Optional[Any]  = Field(None, alias="currentValue",  serialization_alias="currentValue")

    model_config = ConfigDict(populate_by_name=True, serialize_by_alias=True)


# ── Persisted result ──────────────────────────────────────────────────────────

class VerificationResultBase(BaseModel):
    """Common fields between stored and response shapes."""
    review_id:    str                = Field(..., alias="reviewId",    serialization_alias="reviewId")
    criterion_id: str                = Field(..., alias="criterionId", serialization_alias="criterionId")
    question_id:  str                = Field(..., alias="questionId",  serialization_alias="questionId")
    # Row key uniquely identifies what entity this row refers to.
    # Format examples: "hazard:H001", "scenario:OS1", "assessment:H001:OS1",
    # "safety_goal:SG-002", "whole_document".
    row_key:      str                = Field(..., alias="rowKey",      serialization_alias="rowKey")

    # LLM verdict
    verdict:    Verdict
    rationale:  str
    references: List[EntityReference] = Field(default_factory=list)

    # Snapshot — frozen entity fields at eval time, for staleness diff on GET.
    # Empty for whole_document scope (snapshots the HARA's updated_at instead;
    # stored in a separate top-level field).
    snapshot: Dict[str, Any] = Field(default_factory=dict)

    # For whole_document scope only: the HARA's updated_at at eval time.
    # Used to detect staleness for whole-document verdicts that have no
    # specific entity to snapshot.
    document_updated_at: Optional[datetime] = Field(
        None, alias="documentUpdatedAt", serialization_alias="documentUpdatedAt",
    )

    # Audit
    evaluated_at:  datetime = Field(..., alias="evaluatedAt",  serialization_alias="evaluatedAt")
    evaluated_by:  str      = Field(..., alias="evaluatedBy",  serialization_alias="evaluatedBy")
    tokens_in:     int      = Field(0,   alias="tokensIn",     serialization_alias="tokensIn")
    tokens_out:    int      = Field(0,   alias="tokensOut",    serialization_alias="tokensOut")
    latency_ms:    int      = Field(0,   alias="latencyMs",    serialization_alias="latencyMs")

    # Reviewer override — None when the LLM verdict stands
    reviewer_override: Optional[ReviewerOverride] = Field(
        None, alias="reviewerOverride", serialization_alias="reviewerOverride",
    )

    model_config = ConfigDict(populate_by_name=True, serialize_by_alias=True)


class VerificationResultInDB(VerificationResultBase):
    """Read directly from MongoDB. `_id` maps to `id`."""
    id: Optional[PyObjectId] = Field(default=None, alias="_id")

    model_config = ConfigDict(
        populate_by_name=True,
        arbitrary_types_allowed=True,
        serialize_by_alias=True,
        json_encoders={
            ObjectId:   str,
            PyObjectId: str,
            datetime:   lambda v: v.isoformat(),
        },
    )


class VerificationResultResponse(VerificationResultBase):
    """API response shape — `id` always present, plus computed fields."""
    id: str

    # Computed on GET, not persisted:
    #   stale       — True if the stored snapshot differs from the live entity
    #   stale_diff  — list of changed fields (empty if not stale)
    #   orphaned    — True if the entity referenced by row_key no longer exists
    #   effective_verdict — reviewer_override.verdict if present, else verdict
    stale:             bool                  = False
    stale_diff:        List[StaleFieldDiff]  = Field(default_factory=list, alias="staleDiff", serialization_alias="staleDiff")
    orphaned:          bool                  = False
    effective_verdict: Verdict               = Field(..., alias="effectiveVerdict", serialization_alias="effectiveVerdict")

    model_config = ConfigDict(populate_by_name=True, serialize_by_alias=True)


# ── Request bodies ────────────────────────────────────────────────────────────

class ReviewerOverrideRequest(BaseModel):
    """PUT body for reviewer override on a row."""
    verdict:   Verdict
    rationale: str = ""

    model_config = ConfigDict(populate_by_name=True)


# ── Aggregate (computed, used by question-level UI) ──────────────────────────

class QuestionAggregate(BaseModel):
    """
    Aggregated stats for one question across all its row results.
    Computed on read, never persisted.
    """
    question_id: str       = Field(..., alias="questionId",       serialization_alias="questionId")
    total_rows:  int       = Field(0,   alias="totalRows",        serialization_alias="totalRows")
    pass_count:  int       = Field(0,   alias="passCount",        serialization_alias="passCount")
    fail_count:  int       = Field(0,   alias="failCount",        serialization_alias="failCount")
    cond_count:  int       = Field(0,   alias="condCount",        serialization_alias="condCount")
    na_count:    int       = Field(0,   alias="naCount",          serialization_alias="naCount")
    stale_count: int       = Field(0,   alias="staleCount",       serialization_alias="staleCount")
    orphaned_count: int    = Field(0,   alias="orphanedCount",    serialization_alias="orphanedCount")
    # The aggregate verdict for the question, derived from effective_verdicts:
    #   any fail → "fail"
    #   any conditionally_pass and no fail → "conditionally_pass"
    #   all pass or n/a → "pass"
    #   no rows → "pending"
    aggregate_verdict: Literal["pass", "fail", "conditionally_pass", "pending"] = Field(
        ..., alias="aggregateVerdict", serialization_alias="aggregateVerdict",
    )

    model_config = ConfigDict(populate_by_name=True, serialize_by_alias=True)