# app/evaluator/single_row.py

"""
Synchronous single-row evaluation helper.

Used by the `POST /reviews/{id}/questions/{qid}/rows/{rk}/regenerate`
endpoint, which takes about 2 seconds and is small enough to run
synchronously inside the request handler — no background job needed.

This module wraps the same building blocks as EvaluatorService but
exposes a single-row entry point that returns the persisted result
directly so the endpoint can return it to the caller.

Analysis dispatch
-----------------
Data loader + prompt builder selection both key off `review.analysis_type`.
At chunk 3b the only registered analysis_type is "hara"; chunk 3c adds the
FMEA branch in the inline loader dispatch and chunk 3d registers the FMEA
prompt builders.

Deterministic-only scopes
-------------------------
Some (analysis_type, scope) pairs have no registered LLM builder by
design — every question at that scope is deterministic. FMEA
per_component is the canonical example (F-2.1 only, and F-2.1 is
deterministic). For those scopes the builder lookup may return None;
the deterministic fast path below handles the row. If a row reaches
the LLM path with builder=None, that's a configuration error and we
raise HTTP 500 with a clear message.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple

from fastapi import HTTPException
from motor.motor_asyncio import AsyncIOMotorDatabase

from app.evaluator import row_key as rowkey
from app.evaluator.data_loaders import (
    HaraDataLoader, 
    HaraNotFoundError,
    FmeaDataLoader,
    FmeaNotFoundError,
)
from app.evaluator.deterministic_checks import try_deterministic_verdict
from app.evaluator.fmea_deterministic_checks import try_fmea_deterministic_verdict
from app.evaluator.prompts import SYSTEM_PROMPT, get_builder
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
      2. Pick the data loader and (optionally) prompt builder based on
         analysis_type and scope
      3. Load all rows for the scope
      4. Find the specific row matching row_key
      5. Try the deterministic fast path; if it handles the row, persist
         and return
      6. Otherwise, call the LLM (requires a builder)
      7. Upsert the result
      8. Return the persisted document

    Raises HTTPException for not-found / bad-request cases.
    """
    review, criterion, question = await _lookup_question(db, review_id, question_id)
    scope = question.get("scope")

    if scope == "manual_only":
        raise HTTPException(
            status_code=400,
            detail=f"Question {question_id} is manual_only and cannot be auto-evaluated",
        )

    # Analysis-type-aware dispatch (chunk 3b).
    analysis_type = review.get("analysis_type")
    if not analysis_type:
        raise HTTPException(
            status_code=500,
            detail=f"Review {review_id} has no analysis_type",
        )

    # Builder lookup is deferred / optional — deterministic-only scopes
    # (e.g. FMEA per_component) have no registered LLM builder, and the
    # deterministic fast path below handles every row. If a row falls
    # through to the LLM path with builder=None, we raise a clear
    # configuration error at that point instead of crashing here.
    builder = None
    try:
        builder = get_builder(analysis_type, scope)
    except KeyError:
        log.info(
            "No LLM builder for analysis_type=%s scope=%s — relying on "
            "deterministic fast path for question %s.",
            analysis_type, scope, question_id,
        )

    analysis_id = review.get("analysis_id")
    if not analysis_id:
        raise HTTPException(
            status_code=500,
            detail=f"Review {review_id} has no analysis_id",
        )

    # Inline data-loader dispatch. Single_row deliberately doesn't share
    # service.py's _get_loader helper to keep the two files independent.
    # Both stay short and the duplication is two lines per analysis type.
    if analysis_type == "hara":
        loader = HaraDataLoader(db, analysis_id)
    elif analysis_type == "fmea":
        loader = FmeaDataLoader(db, analysis_id)
    else:
        raise HTTPException(
            status_code=500,
            detail=f"No data loader registered for analysis_type={analysis_type!r}",
        )

    try:
        rows, document_updated_at = await _load_rows_for_scope(loader, scope)
    except (HaraNotFoundError, FmeaNotFoundError) as e:
        raise HTTPException(status_code=404, detail=str(e))
    # Find the specific row matching row_key
    target_row = _find_row(scope, rows, row_key)
    if target_row is None:
        raise HTTPException(
            status_code=404,
            detail=f"Row {row_key} not found in current analysis (entity may have been deleted)",
        )

    # ── Deterministic fast path ─────────────────────────────────────────────
    # Mirrors EvaluatorService._evaluate_one_row's deterministic dispatch.
    # Single-row regenerate goes through the same logic so a manual "regenerate
    # this row" produces consistent results with the bulk eval.
    #
    # HARA deterministic questions: C-3.1, C-4.1, C-4.3
    # FMEA deterministic questions: F-1.2, F-2.1, F-2.4, F-3.3, F-3.5

    deterministic = try_deterministic_verdict(question_id, scope, target_row)
    if deterministic is None:
        deterministic = try_fmea_deterministic_verdict(question_id, scope, target_row)

    if deterministic is not None:
        verdict, rationale, refs = deterministic
        if question_id.startswith("F-"):
            evaluator_label = "deterministic:fmea-builtin"
        else:
            evaluator_label = "deterministic:iso26262-table-4"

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
            document_updated_at=None,
            content_hash=None,
            evaluated_by=evaluator_label,
            tokens_in=0,
            tokens_out=0,
            latency_ms=0,
        )
        return persisted

    # ── LLM path (everything else) ──────────────────────────────────────────
    # If we reached here, the deterministic fast path declined this row.
    # That's only valid if there's a registered LLM builder; otherwise the
    # question is misconfigured (no LLM builder AND not in the
    # deterministic registry).
    if builder is None:
        raise HTTPException(
            status_code=500,
            detail=(
                f"No LLM prompt builder for analysis_type={analysis_type!r}, "
                f"scope={scope!r}, and the deterministic fast path did not "
                f"handle question {question_id}. Configuration error — "
                f"either register an LLM builder for this scope or add "
                f"{question_id} to the deterministic registry."
            ),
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


async def _load_rows_for_scope(loader, scope: str):
    """
    Load rows for one scope. Loader is HARA or FMEA; each implements only
    the scope methods relevant to its analysis type.
    """
    # HARA scopes
    if scope == "per_hazard":
        return await loader.load_per_hazard_rows(), None
    if scope == "per_scenario":
        return await loader.load_per_scenario_rows(), None
    if scope == "per_risk_assessment":
        return await loader.load_per_risk_assessment_rows(), None
    if scope == "per_safety_goal":
        return await loader.load_per_safety_goal_rows(), None
    # FMEA scopes (chunk A)
    if scope == "per_row":
        return await loader.load_per_row_rows(), None
    if scope == "per_component":
        return await loader.load_per_component_rows(), None
    # Cross-analysis
    if scope == "whole_document":
        row = await loader.load_whole_document_row()
        return [row], row.get("hara_updated_at") or row.get("document_updated_at")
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
        # FMEA scopes (chunk A)
        elif scope == "per_row":
            if rowkey.per_row_key(r["row_key_id"]) == target_row_key:
                return r
        elif scope == "per_component":
            if rowkey.component_key(r["row_key_id"]) == target_row_key:
                return r
        elif scope == "whole_document":
            if target_row_key == rowkey.whole_document_key():
                return r
    return None