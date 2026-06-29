# app/models/verification_review.py

"""
Pydantic v2 models for verification reviews.

Conventions (matched to HARA backend):
- MongoDB stores snake_case fields. Python attributes are snake_case.
- API responses use camelCase via `serialization_alias` + `serialize_by_alias=True`.
- Request models accept either snake or camel via `alias` + `populate_by_name=True`.
- ObjectId is exposed as `id: str` in responses, never as a raw ObjectId.

This module is analysis-agnostic. `analysis_type` ("hara", "fmea", ...) and
`standard` ("iso26262", "iso21448", ...) are stored on every document so the
same collection serves every analysis type as we add them.
"""

from typing import List, Literal, Optional, Any
from datetime import datetime
from bson import ObjectId
from pydantic import BaseModel, ConfigDict, Field, GetCoreSchemaHandler
from pydantic_core import core_schema


# ── ObjectId helper (matches HARA backend's pattern) ──────────────────────────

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

AnalysisType        = Literal["hara", "fmea"]              # extend with "fmea", "stpa", ... as we add analyses
Standard            = Literal["iso26262"]          # extend with "iso21448", "iso12100", ... later
ReviewStatus        = Literal["configuring", "in_progress", "completed"]
QuestionSource      = Literal["builtin", "custom"]
Verdict             = Literal["pass", "fail", "conditionally_pass", "n/a"]

# Scope declares HOW the question is evaluated.
#
# HARA scopes:
#   per_hazard           → one row per hazard
#   per_scenario         → one row per operating scenario
#   per_risk_assessment  → one row per (hazard × scenario) pair
#   per_safety_goal      → one row per safety goal
#
# FMEA scopes (chunk A — added for restructured F-1 / F-2 / F-3 questions):
#   per_row              → one row per detection control row in the form sheet
#                          (the natural unit of FMEA analysis — RPN, S/O/D
#                          and action priority all live at this grain)
#   per_component        → one row per architecture component
#                          (used by F-2.1: every component must have ≥1
#                          failure mode in the form sheet)
#
# Cross-analysis scopes:
#   whole_document       → single verdict for the entire analysis
#   manual_only          → reviewer-only judgement, no LLM/auto evaluation
QuestionScope       = Literal[
    "per_hazard",
    "per_scenario",
    "per_risk_assessment",
    "per_safety_goal",
    "per_row",
    "per_component",
    "whole_document",
    "manual_only",
]


# ── Templates (what the frontend renders before any doc exists) ───────────────

class TemplateQuestion(BaseModel):
    question_id:        str = Field(..., serialization_alias="questionId")
    text:               str
    scope:              QuestionScope
    # Entity fields snapshotted at evaluation time for staleness detection.
    # Empty for `whole_document` and `manual_only` (no per-row snapshot).
    snapshot_fields:    List[str] = Field(default_factory=list, serialization_alias="snapshotFields")
    # Judgement criteria — bullets the LLM evaluates against. Seeded from
    # builtin_criteria at template build time. Empty list = no criteria; the
    # LLM falls back to the question text + platform guidance.
    judgement_criteria: List[str] = Field(default_factory=list, serialization_alias="judgementCriteria")

    model_config = ConfigDict(populate_by_name=True, serialize_by_alias=True)


class TemplateCriterion(BaseModel):
    criterion_id: str                    = Field(..., serialization_alias="criterionId")
    name:         str
    description:  Optional[str]          = None
    questions:    List[TemplateQuestion] = Field(default_factory=list)

    model_config = ConfigDict(populate_by_name=True, serialize_by_alias=True)


class TemplateResponse(BaseModel):
    standard:      Standard
    analysis_type: AnalysisType          = Field(..., serialization_alias="analysisType")
    criteria:      List[TemplateCriterion]

    model_config = ConfigDict(populate_by_name=True, serialize_by_alias=True)


# ── Stored question + criterion (lives inside a verification doc) ─────────────

class VerificationQuestion(BaseModel):
    """One question on one criterion in a verification doc."""
    question_id:        str                    = Field(..., alias="questionId",        serialization_alias="questionId")
    text:               str
    source:             QuestionSource
    # Scope and snapshot_fields are persisted on every question (built-in and
    # custom) so the LLM evaluator + staleness diff have everything they need
    # without re-reading the template. Custom questions get scope set when the
    # reviewer adds the question; snapshot_fields starts empty (the LLM can
    # decide what to snapshot at evaluation time).
    scope:              QuestionScope
    snapshot_fields:    List[str]              = Field(default_factory=list, alias="snapshotFields",     serialization_alias="snapshotFields")
    # Judgement criteria — bullets the LLM evaluates against for this question
    # on THIS review. Initialised from the template at create time; users may
    # edit (or clear) per-review without affecting other reviews. Empty list
    # means no criteria; the LLM falls back to general question text + platform
    # guidance for the question. Works on both built-in and custom questions.
    judgement_criteria: List[str]              = Field(default_factory=list, alias="judgementCriteria",  serialization_alias="judgementCriteria")
    added_by:           Optional[str]          = Field(None, alias="addedBy",          serialization_alias="addedBy")
    added_at:           Optional[datetime]     = Field(None, alias="addedAt",          serialization_alias="addedAt")
    answer:             Optional[str]          = None
    verdict:            Optional[Verdict]      = None
    answered_by:        Optional[str]          = Field(None, alias="answeredBy",       serialization_alias="answeredBy")
    answered_at:        Optional[datetime]     = Field(None, alias="answeredAt",       serialization_alias="answeredAt")

    model_config = ConfigDict(populate_by_name=True, serialize_by_alias=True)


class VerificationCriterion(BaseModel):
    """One criterion (group of questions) in a verification doc."""
    criterion_id: str                          = Field(..., alias="criterionId", serialization_alias="criterionId")
    name:         str
    description:  Optional[str]                = None
    questions:    List[VerificationQuestion]   = Field(default_factory=list)

    model_config = ConfigDict(populate_by_name=True, serialize_by_alias=True)


# ── The verification review document itself ──────────────────────────────────

class VerificationReviewBase(BaseModel):
    analysis_type: AnalysisType                  = Field(..., alias="analysisType",  serialization_alias="analysisType")
    analysis_id:   str                           = Field(..., alias="analysisId",    serialization_alias="analysisId")
    project_id:    str                           = Field(..., alias="projectId",     serialization_alias="projectId")
    name:          str
    standard:      Standard
    status:        ReviewStatus
    criteria:      List[VerificationCriterion]   = Field(default_factory=list)
    started_at:    Optional[datetime]            = Field(None, alias="startedAt",    serialization_alias="startedAt")
    completed_at:  Optional[datetime]            = Field(None, alias="completedAt",  serialization_alias="completedAt")
    created_by:    str                           = Field(..., alias="createdBy",     serialization_alias="createdBy")
    created_at:    datetime                      = Field(..., alias="createdAt",     serialization_alias="createdAt")
    updated_by:    str                           = Field(..., alias="updatedBy",     serialization_alias="updatedBy")
    updated_at:    datetime                      = Field(..., alias="updatedAt",     serialization_alias="updatedAt")

    model_config = ConfigDict(populate_by_name=True, serialize_by_alias=True)


class VerificationReviewInDB(VerificationReviewBase):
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


class VerificationReviewResponse(VerificationReviewBase):
    """API response shape — `id` always present as a string."""
    id: str

    model_config = ConfigDict(populate_by_name=True, serialize_by_alias=True)


# ── Request payloads ──────────────────────────────────────────────────────────

class CreateVerificationReviewRequest(BaseModel):
    analysis_type: AnalysisType = Field(..., alias="analysisType")
    analysis_id:   str          = Field(..., alias="analysisId")
    standard:      Standard

    model_config = ConfigDict(populate_by_name=True)


class UpdateReviewRequest(BaseModel):
    """PATCH body for renaming a verification review."""
    name: str = Field(..., min_length=1)

    model_config = ConfigDict(populate_by_name=True)


class AddCustomQuestionRequest(BaseModel):
    """
    Custom questions require an explicit scope from the reviewer, since the
    LLM can't infer it reliably from free text. Snapshot fields are optional —
    if empty, the LLM evaluator decides what to snapshot at evaluation time.
    """
    text:  str           = Field(..., min_length=1)
    scope: QuestionScope = "whole_document"

    model_config = ConfigDict(populate_by_name=True)


class UpdateCustomQuestionRequest(BaseModel):
    """
    Editing a custom question may change its text and/or scope. Scope is
    optional on update — if omitted, the existing scope is kept.
    """
    text:  str                     = Field(..., min_length=1)
    scope: Optional[QuestionScope] = None

    model_config = ConfigDict(populate_by_name=True)


class UpdateJudgementCriteriaRequest(BaseModel):
    """
    PUT body for replacing a question's judgement_criteria. Each entry is one
    bullet point. Empty list clears all criteria (LLM falls back to general
    question text + platform guidance).

    Works on BOTH built-in and custom questions — judgement criteria are
    per-review and may be customised regardless of question source.
    """
    judgement_criteria: List[str] = Field(
        default_factory=list,
        alias="judgementCriteria",
        max_length=50,   # sane upper bound; real-world criteria are 1-5 bullets
    )

    model_config = ConfigDict(populate_by_name=True)