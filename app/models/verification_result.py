# app/models/verification_result.py

"""
Pydantic v2 models for verification question results.

One document per row result in the `verification_question_results`
collection. Each result is the LLM's verdict on one row (one hazard, one
scenario, one risk assessment, one safety goal, or the whole document)
for one question of one verification review.

Storage shape: snake_case in MongoDB, camelCase on the wire (matches
existing verification_review.py conventions).

Option C update
---------------
Staleness flags are now PERSISTED on the document rather than computed on
GET. Three new fields land in `VerificationResultBase` (so both InDB and
Response shapes carry them):

    - stale       : bool
    - orphaned    : bool
    - stale_diff  : list[StaleFieldDiff]

Plus two denormalized analysis pointers — written at upsert time, used by
the bulk staleness-recompute method (`recompute_for_analysis`) to find
all results referencing a given analysis without joining through the
review collection:

    - analysis_type : Optional[str]   ("hara" | "fmea")
    - analysis_id   : Optional[str]   (the analysis's ObjectId as str)

Legacy documents written before Option C have these fields missing.
Pydantic's defaults handle absent fields gracefully (`stale=False`,
`orphaned=False`, `stale_diff=[]`, `analysis_type=None`, `analysis_id=None`).
The Session-1 backfill script (`scripts/backfill_staleness_flags.py`)
populates them across all existing results.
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
    "component",
    "failure_mode",
    "effect",
    "cause",
    "detection_control",
    # Cross-analysis
    "whole_document",
]


# ── Reference (an entity the LLM cited in its rationale) ─────────────────────

class EntityReference(BaseModel):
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


# ── Stale diff (now persisted, not computed on GET) ──────────────────────────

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
    row_key:      str                = Field(..., alias="rowKey",      serialization_alias="rowKey")

    # LLM verdict
    verdict:    Verdict
    rationale:  str
    references: List[EntityReference] = Field(default_factory=list)

    # Snapshot — frozen entity fields at eval time, used as the basis for
    # staleness recomputation.
    snapshot: Dict[str, Any] = Field(default_factory=dict)

    # For whole_document scope only.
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

    # ── Option C: persisted staleness flags ──────────────────────────────────
    # Written at upsert time (always False / empty: the snapshot just matched
    # the live entity by construction). Recomputed on FMEA/HARA changes by
    # `recompute_for_analysis` in VerificationResultService. Legacy docs
    # written before Option C have these missing — Pydantic defaults handle
    # that until the backfill runs.
    stale:      bool = False
    orphaned:   bool = False
    stale_diff: List[StaleFieldDiff] = Field(
        default_factory=list, alias="staleDiff", serialization_alias="staleDiff",
    )

    # ── Option C: denormalized analysis pointers ─────────────────────────────
    # Allows the bulk recompute query to find all results for an analysis in
    # one indexed query, instead of joining through the review collection.
    # Written at upsert time. Backfilled for legacy docs.
    analysis_type: Optional[str] = Field(
        None, alias="analysisType", serialization_alias="analysisType",
    )
    analysis_id:   Optional[str] = Field(
        None, alias="analysisId",   serialization_alias="analysisId",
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
    """API response shape — `id` always present, plus effective_verdict."""
    id: str

    # Only computed-on-read field that remains: effective_verdict picks
    # reviewer_override.verdict if present, else verdict. The rest
    # (stale / orphaned / stale_diff) are now inherited from the base.
    effective_verdict: Verdict = Field(
        ..., alias="effectiveVerdict", serialization_alias="effectiveVerdict",
    )

    model_config = ConfigDict(populate_by_name=True, serialize_by_alias=True)


# ── Request bodies ────────────────────────────────────────────────────────────

class ReviewerOverrideRequest(BaseModel):
    """PUT body for reviewer override on a row."""
    verdict:   Verdict
    rationale: str = ""

    model_config = ConfigDict(populate_by_name=True)


# ── Aggregate (computed, used by question-level UI) ──────────────────────────

class QuestionAggregate(BaseModel):
    """Aggregated stats for one question across all its row results."""
    question_id: str       = Field(..., alias="questionId",       serialization_alias="questionId")
    total_rows:  int       = Field(0,   alias="totalRows",        serialization_alias="totalRows")
    pass_count:  int       = Field(0,   alias="passCount",        serialization_alias="passCount")
    fail_count:  int       = Field(0,   alias="failCount",        serialization_alias="failCount")
    cond_count:  int       = Field(0,   alias="condCount",        serialization_alias="condCount")
    na_count:    int       = Field(0,   alias="naCount",          serialization_alias="naCount")
    stale_count: int       = Field(0,   alias="staleCount",       serialization_alias="staleCount")
    orphaned_count: int    = Field(0,   alias="orphanedCount",    serialization_alias="orphanedCount")
    aggregate_verdict: Literal["pass", "fail", "conditionally_pass", "pending"] = Field(
        ..., alias="aggregateVerdict", serialization_alias="aggregateVerdict",
    )

    model_config = ConfigDict(populate_by_name=True, serialize_by_alias=True)