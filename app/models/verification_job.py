# app/models/verification_job.py

"""
Pydantic v2 models for verification evaluation jobs.

One document per bulk evaluation kicked off by `POST /reviews/{id}/start`
or one of the regenerate endpoints. Frontend polls for status updates
every 2 seconds — same pattern as the FMEA verify pipeline.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal, Optional

from bson import ObjectId
from pydantic import BaseModel, ConfigDict, Field, GetCoreSchemaHandler
from pydantic_core import core_schema


# ── ObjectId helper ───────────────────────────────────────────────────────────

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

JobKind   = Literal["bulk_evaluate", "regenerate_question", "regenerate_row"]
JobStatus = Literal["pending", "running", "completed", "failed"]


# ── Progress sub-document ────────────────────────────────────────────────────

class JobProgress(BaseModel):
    total:     int = 0
    completed: int = 0
    failed:    int = 0

    model_config = ConfigDict(populate_by_name=True)


# ── Persisted job document ───────────────────────────────────────────────────

class VerificationJobBase(BaseModel):
    review_id: str                = Field(..., alias="reviewId", serialization_alias="reviewId")
    kind:      JobKind
    status:    JobStatus
    progress:  JobProgress        = Field(default_factory=JobProgress)
    # Free-text label for the UI; e.g. "Evaluating 7.4.3.1 (per_risk_assessment)"
    current_stage: Optional[str]  = Field(None, alias="currentStage", serialization_alias="currentStage")
    # When status=="failed", non-null with the error message
    error:         Optional[str]  = None
    started_at:    datetime       = Field(..., alias="startedAt",    serialization_alias="startedAt")
    completed_at:  Optional[datetime] = Field(None, alias="completedAt", serialization_alias="completedAt")
    started_by:    str            = Field(..., alias="startedBy",    serialization_alias="startedBy")

    # For regenerate_question / regenerate_row jobs, scope details:
    target_question_id: Optional[str] = Field(None, alias="targetQuestionId", serialization_alias="targetQuestionId")
    target_row_key:     Optional[str] = Field(None, alias="targetRowKey",     serialization_alias="targetRowKey")

    # Provider used for this job (for cost/quality tracking)
    llm_provider: Optional[str] = Field(None, alias="llmProvider", serialization_alias="llmProvider")
    llm_model:    Optional[str] = Field(None, alias="llmModel",    serialization_alias="llmModel")

    model_config = ConfigDict(populate_by_name=True, serialize_by_alias=True)


class VerificationJobInDB(VerificationJobBase):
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


class VerificationJobResponse(VerificationJobBase):
    id: str

    model_config = ConfigDict(populate_by_name=True, serialize_by_alias=True)