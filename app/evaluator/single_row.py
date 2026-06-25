# app/evaluator/single_row.py

"""
Synchronous single-row evaluation helper.

Used by the `POST /reviews/{id}/questions/{qid}/rows/{rk}/regenerate`
endpoint, which takes about 2 seconds and is small enough to run
synchronously inside the request handler — no background job needed.

This module wraps the same building blocks as EvaluatorService but
exposes a single-row entry point that returns the persisted result
directly so the endpoint can return it to the caller.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple

from fastapi import HTTPException
from motor.motor_asyncio import AsyncIOMotorDatabase

from app.evaluator import row_key as rowkey
from app.evaluator.data_loader import HaraDataLoader, HaraNotFoundError
from app.evaluator.prompts import BUILDERS, SYSTEM_PROMPT
from app.evaluator.verdict_schema import VERDICT_SCHEMA
from app.llm import LLMError, LLMMessage, get_llm_client
from app.services.verification_result_service import VerificationResultService


log = logging.getLogger(__name__)

MAX_TOKENS = 1024


async def evaluate_single_row(
    *,
    db:           AsyncIOMotorDatabase,
    review_id:    str,
    question_id:  str,
    row_key:      str,
    evaluated_by: str,
) -> dict:
    """
    Re-evaluate one specific row of one question.

    Steps:
      1. Look up the review + question (resolves scope + question text +
         judgement criteria)
      2. Load all rows for the scope
      3. Find the specific row matching row_key
      4. Call the LLM
      5. Upsert the result
      6. Return the persisted document

    Raises HTTPException for not-found / bad-request cases.
    """
    review, criterion, question = await _lookup_question(db, review_id, question_id)
    scope = question.get("scope")

    if scope == "manual_only":
        raise HTTPException(
            status_code=400,
            detail=f"Question {question_id} is manual_only and cannot be auto-evaluated",
        )

    builder = BUILDERS.get(scope)
    if builder is None:
        raise HTTPException(
            status_code=500,
            detail=f"No prompt builder for scope {scope!r}",
        )

    hara_id = review.get("analysis_id")
    if not hara_id:
        raise HTTPException(
            status_code=500,
            detail=f"Review {review_id} has no analysis_id",
        )

    loader = HaraDataLoader(db, hara_id)
    try:
        rows, document_updated_at = await _load_rows_for_scope(loader, scope)
    except HaraNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))

    # Find the specific row matching row_key
    target_row = _find_row(scope, rows, row_key)
    if target_row is None:
        raise HTTPException(
            status_code=404,
            detail=f"Row {row_key} not found in current HARA (entity may have been deleted)",
        )

    # Pull judgement criteria off the question doc. Empty list/None → no
    # JUDGEMENT CRITERIA block in the prompt; LLM falls back to question
    # text + platform guidance.
    judgement_criteria = question.get("judgement_criteria") or []

    llm = get_llm_client()
    evaluated_by_label = f"llm:{llm.provider}:{llm.model}"

    user_prompt = builder(
        question_id=question_id,
        question_text=question["text"],
        row=target_row,
        judgement_criteria=judgement_criteria,
    )

    try:
        response = await llm.complete(
            messages=[
                LLMMessage(role="system", content=SYSTEM_PROMPT),
                LLMMessage(role="user",   content=user_prompt),
            ],
            max_tokens=MAX_TOKENS,
            temperature=0.0,
            response_schema=VERDICT_SCHEMA,
        )
    except LLMError as e:
        raise HTTPException(status_code=502, detail=f"LLM call failed: {e}")

    if response.parsed_json is None:
        raise HTTPException(status_code=502, detail="LLM returned no structured output")

    verdict   = response.parsed_json.get("verdict")
    rationale = response.parsed_json.get("rationale", "")
    refs_raw  = response.parsed_json.get("references", []) or []
    refs = [
        {
            "entity_type": r.get("entityType") or r.get("entity_type"),
            "entity_id":   r.get("entityId")   or r.get("entity_id"),
        }
        for r in refs_raw
        if r.get("entityType") or r.get("entity_type")
    ]

    result_service = VerificationResultService(db)
    persisted = await result_service.upsert_result(
        review_id=review_id,
        criterion_id=criterion["criterion_id"],
        question_id=question_id,
        row_key=row_key,
        verdict=verdict,
        rationale=rationale,
        references=refs,
        snapshot=target_row.get("snapshot", {}) or {},
        document_updated_at=document_updated_at if scope == "whole_document" else None,
        evaluated_by=evaluated_by_label,
        tokens_in=response.tokens_in,
        tokens_out=response.tokens_out,
        latency_ms=response.latency_ms,
    )
    return persisted


# ── Helpers (mirrored from EvaluatorService for symmetry) ────────────────────

async def _lookup_question(
    db:           AsyncIOMotorDatabase,
    review_id:    str,
    question_id:  str,
) -> Tuple[dict, dict, dict]:
    from bson import ObjectId
    if not ObjectId.is_valid(review_id):
        raise HTTPException(status_code=400, detail="Invalid review id")
    review = await db["verification_reviews"].find_one({"_id": ObjectId(review_id)})
    if not review:
        raise HTTPException(status_code=404, detail="Verification review not found")
    for c in review.get("criteria", []):
        for q in c.get("questions", []):
            if q.get("question_id") == question_id:
                return review, c, q
    raise HTTPException(
        status_code=404,
        detail=f"Question {question_id} not found in review {review_id}",
    )


async def _load_rows_for_scope(loader: HaraDataLoader, scope: str):
    if scope == "per_hazard":
        return await loader.load_per_hazard_rows(), None
    if scope == "per_scenario":
        return await loader.load_per_scenario_rows(), None
    if scope == "per_risk_assessment":
        return await loader.load_per_risk_assessment_rows(), None
    if scope == "per_safety_goal":
        return await loader.load_per_safety_goal_rows(), None
    if scope == "whole_document":
        row = await loader.load_whole_document_row()
        return [row], row.get("hara_updated_at")
    raise HTTPException(status_code=500, detail=f"Unknown scope: {scope!r}")


def _find_row(scope: str, rows: list, target_row_key: str) -> Optional[dict]:
    """Find the row whose computed row_key matches the target."""
    for r in rows:
        if scope == "per_hazard":
            if rowkey.hazard_key(r["row_key_id"]) == target_row_key:
                return r
        elif scope == "per_scenario":
            if rowkey.scenario_key(r["row_key_id"]) == target_row_key:
                return r
        elif scope == "per_risk_assessment":
            if rowkey.assessment_key(r["row_key_id_a"], r["row_key_id_b"]) == target_row_key:
                return r
        elif scope == "per_safety_goal":
            if rowkey.safety_goal_key(r["row_key_id"]) == target_row_key:
                return r
        elif scope == "whole_document":
            if target_row_key == rowkey.whole_document_key():
                return r
    return None