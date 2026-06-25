# app/api/v1/verification_review.py

"""
Verification Review API routes.

All routes are scoped to /projects/{project_id}/verification-reviews/...

Two gating layers:
  - require_member            → admin | editor | reviewer (read-only access)
  - require_reviewer_or_admin → admin | reviewer          (write access)

Editors get read-only access to verification reviews so they can see what
reviewers flagged and act on it in the underlying HARA.

Realtime notifications
----------------------
Every write route fires a webhook to the collaboration backend after the
mutation succeeds. The collaboration backend broadcasts a
`verification_review:updated` event over WebSocket to every client in the
project's room, so other open browser sessions see the change without
refreshing. Webhook failures are non-fatal (the mutation already
succeeded; the helper swallows errors and logs them).

For background jobs (start, regenerate_question), the routes only fire the
"started" webhook; the worker is responsible for firing the
"job_progress" webhook when the job completes/fails.
"""

from typing import List, Optional
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Query, Response, status
from motor.motor_asyncio import AsyncIOMotorDatabase

from app.deps import (
    get_db,
    require_member,
    require_reviewer_or_admin,
    ProjectRoleContext,
)
from app.evaluator.background import (
    run_bulk_eval_job,
    run_regenerate_question_job,
)
from app.evaluator.data_loader import HaraDataLoader, HaraNotFoundError
from app.evaluator.single_row import evaluate_single_row
from app.evaluator.staleness import compute_staleness
from app.llm import get_llm_client, LLMError
from app.models.verification_result import (
    ReviewerOverrideRequest,
    VerificationResultResponse,
)
from app.models.verification_review import (
    AddCustomQuestionRequest,
    CreateVerificationReviewRequest,
    TemplateResponse,
    UpdateCustomQuestionRequest,
    UpdateJudgementCriteriaRequest,
    UpdateReviewRequest,
    VerificationReviewResponse,
)
from app.services.verification_job_service import VerificationJobService
from app.services.verification_result_service import VerificationResultService
from app.services.verification_review_service import VerificationReviewService
from app.utils.webhook_helper import trigger_verification_review_update_webhook


router = APIRouter()


# ── Templates ────────────────────────────────────────────────────────────────

@router.get(
    "/templates",
    response_model=TemplateResponse,
    status_code=status.HTTP_200_OK,
)
async def get_template(
    standard:      str = Query(..., description="e.g. iso26262"),
    analysis_type: str = Query(..., alias="analysisType", description="e.g. hara"),
    ctx:           ProjectRoleContext = Depends(require_member),
    db:            AsyncIOMotorDatabase = Depends(get_db),
):
    """Returns the built-in criteria + questions for a (standard, analysis_type) pair."""
    criteria = VerificationReviewService.get_template_criteria(standard, analysis_type)
    return TemplateResponse(
        standard=standard,                  # type: ignore[arg-type]
        analysis_type=analysis_type,        # type: ignore[arg-type]
        criteria=criteria,
    )


# ── Lookup by analysis ───────────────────────────────────────────────────────

@router.get(
    "/by-analysis",
    response_model=Optional[VerificationReviewResponse],
    status_code=status.HTTP_200_OK,
)
async def get_review_by_analysis(
    analysis_type: str = Query(..., alias="analysisType"),
    analysis_id:   str = Query(..., alias="analysisId"),
    ctx:           ProjectRoleContext = Depends(require_member),
    db:            AsyncIOMotorDatabase = Depends(get_db),
):
    service = VerificationReviewService(db)
    return await service.get_by_analysis(analysis_type, analysis_id)


# ── Create ───────────────────────────────────────────────────────────────────

@router.post(
    "",
    response_model=VerificationReviewResponse,
    status_code=status.HTTP_201_CREATED,
)
async def create_review(
    payload: CreateVerificationReviewRequest,
    ctx:     ProjectRoleContext = Depends(require_reviewer_or_admin),
    db:      AsyncIOMotorDatabase = Depends(get_db),
):
    service = VerificationReviewService(db)
    review = await service.create(
        project_id=ctx["project_id"],
        analysis_type=payload.analysis_type,
        analysis_id=payload.analysis_id,
        standard=payload.standard,
        created_by=ctx["email"],
    )
    # Notify other clients that a new review exists for this project.
    # Use "general" — there's no specific update_type for "created" and it
    # doesn't need its own; the frontend's reviews-list page can refetch.
    review_id = getattr(review, "id", None) or getattr(review, "_id", None)
    if review_id:
        await trigger_verification_review_update_webhook(
            project_id=ctx["project_id"],
            review_id=str(review_id),
            user_email=ctx["email"],
            update_type="general",
            metadata={"changeType": "created"},
        )
    return review


# ── Fetch by id ──────────────────────────────────────────────────────────────

@router.get(
    "/{review_id}",
    response_model=VerificationReviewResponse,
    status_code=status.HTTP_200_OK,
)
async def get_review(
    review_id: str,
    ctx:       ProjectRoleContext = Depends(require_member),
    db:        AsyncIOMotorDatabase = Depends(get_db),
):
    service = VerificationReviewService(db)
    return await service.get_by_id(review_id)


# ── Rename ───────────────────────────────────────────────────────────────────

@router.patch(
    "/{review_id}",
    response_model=VerificationReviewResponse,
    status_code=status.HTTP_200_OK,
)
async def update_review(
    review_id: str,
    payload:   UpdateReviewRequest,
    ctx:       ProjectRoleContext = Depends(require_reviewer_or_admin),
    db:        AsyncIOMotorDatabase = Depends(get_db),
):
    service = VerificationReviewService(db)
    updated = await service.update_name(
        review_id=review_id,
        new_name=payload.name,
        updated_by=ctx["email"],
    )
    await trigger_verification_review_update_webhook(
        project_id=ctx["project_id"],
        review_id=review_id,
        user_email=ctx["email"],
        update_type="rename",
    )
    return updated


# ── Delete ───────────────────────────────────────────────────────────────────

@router.delete(
    "/{review_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
async def delete_review(
    review_id: str,
    ctx:       ProjectRoleContext = Depends(require_reviewer_or_admin),
    db:        AsyncIOMotorDatabase = Depends(get_db),
):
    # Cascade: delete all row results for this review too
    await VerificationResultService(db).delete_for_review(review_id)
    await VerificationReviewService(db).delete(review_id)
    # Tell other clients the review is gone. They'll refetch and find a 404
    # on the detail page, which their UI should handle.
    await trigger_verification_review_update_webhook(
        project_id=ctx["project_id"],
        review_id=review_id,
        user_email=ctx["email"],
        update_type="general",
        metadata={"changeType": "deleted"},
    )
    return Response(status_code=status.HTTP_204_NO_CONTENT)


# ── Custom question CRUD ─────────────────────────────────────────────────────

@router.post(
    "/{review_id}/criteria/{criterion_id}/questions",
    response_model=VerificationReviewResponse,
    status_code=status.HTTP_200_OK,
)
async def add_custom_question(
    review_id:    str,
    criterion_id: str,
    payload:      AddCustomQuestionRequest,
    ctx:          ProjectRoleContext = Depends(require_reviewer_or_admin),
    db:           AsyncIOMotorDatabase = Depends(get_db),
):
    service = VerificationReviewService(db)
    updated = await service.add_custom_question(
        review_id=review_id,
        criterion_id=criterion_id,
        text=payload.text,
        scope=payload.scope,
        added_by=ctx["email"],
    )
    await trigger_verification_review_update_webhook(
        project_id=ctx["project_id"],
        review_id=review_id,
        user_email=ctx["email"],
        update_type="question_added",
        metadata={"criterionId": criterion_id},
    )
    return updated


@router.patch(
    "/{review_id}/criteria/{criterion_id}/questions/{question_id}",
    response_model=VerificationReviewResponse,
    status_code=status.HTTP_200_OK,
)
async def update_custom_question(
    review_id:    str,
    criterion_id: str,
    question_id:  str,
    payload:      UpdateCustomQuestionRequest,
    ctx:          ProjectRoleContext = Depends(require_reviewer_or_admin),
    db:           AsyncIOMotorDatabase = Depends(get_db),
):
    service = VerificationReviewService(db)
    updated = await service.update_custom_question(
        review_id=review_id,
        criterion_id=criterion_id,
        question_id=question_id,
        text=payload.text,
        scope=payload.scope,
        updated_by=ctx["email"],
    )
    await trigger_verification_review_update_webhook(
        project_id=ctx["project_id"],
        review_id=review_id,
        user_email=ctx["email"],
        update_type="question_updated",
        metadata={"criterionId": criterion_id, "questionId": question_id},
    )
    return updated


@router.delete(
    "/{review_id}/criteria/{criterion_id}/questions/{question_id}",
    response_model=VerificationReviewResponse,
    status_code=status.HTTP_200_OK,
)
async def delete_custom_question(
    review_id:    str,
    criterion_id: str,
    question_id:  str,
    ctx:          ProjectRoleContext = Depends(require_reviewer_or_admin),
    db:           AsyncIOMotorDatabase = Depends(get_db),
):
    service = VerificationReviewService(db)
    updated = await service.delete_custom_question(
        review_id=review_id,
        criterion_id=criterion_id,
        question_id=question_id,
        updated_by=ctx["email"],
    )
    await trigger_verification_review_update_webhook(
        project_id=ctx["project_id"],
        review_id=review_id,
        user_email=ctx["email"],
        update_type="question_deleted",
        metadata={"criterionId": criterion_id, "questionId": question_id},
    )
    return updated

# ── Judgement criteria ───────────────────────────────────────────────────────

@router.put(
    "/{review_id}/criteria/{criterion_id}/questions/{question_id}/judgement-criteria",
    response_model=VerificationReviewResponse,
    status_code=status.HTTP_200_OK,
)
async def update_judgement_criteria(
    review_id:    str,
    criterion_id: str,
    question_id:  str,
    payload:      UpdateJudgementCriteriaRequest,
    ctx:          ProjectRoleContext = Depends(require_reviewer_or_admin),
    db:           AsyncIOMotorDatabase = Depends(get_db),
):
    """
    Replace the judgement criteria for one question on a review. Works on
    BOTH built-in and custom questions — criteria are per-review and may be
    customised independently of the question source.

    Empty list clears criteria entirely. The LLM evaluator then falls back
    to general question text + platform guidance for that question.
    """
    service = VerificationReviewService(db)
    updated = await service.update_judgement_criteria(
        review_id=review_id,
        criterion_id=criterion_id,
        question_id=question_id,
        criteria=payload.judgement_criteria,
        updated_by=ctx["email"],
    )
    await trigger_verification_review_update_webhook(
        project_id=ctx["project_id"],
        review_id=review_id,
        user_email=ctx["email"],
        update_type="judgement_criteria_updated",
        metadata={"criterionId": criterion_id, "questionId": question_id},
    )
    return updated


# ── Start verification (transition + kick off bulk eval) ─────────────────────

@router.post(
    "/{review_id}/start",
    response_model=VerificationReviewResponse,
    status_code=status.HTTP_200_OK,
)
async def start_review(
    review_id:        str,
    background_tasks: BackgroundTasks,
    ctx:              ProjectRoleContext = Depends(require_reviewer_or_admin),
    db:               AsyncIOMotorDatabase = Depends(get_db),
):
    """
    Transition the review from `configuring` to `in_progress` (idempotent
    on the status transition — calling on an already-in-progress review
    just kicks off another evaluation) and enqueues a bulk evaluation
    job that re-evaluates every LLM-evaluable question in the review.

    The actual work runs in a background task. The frontend should poll
    `GET /reviews/{id}/job-status` (every 2s) to track progress.

    Two webhooks fire:
      1. From this route, immediately: update_type="started" so other
         clients see the "Verification running" badge.
      2. From the background worker when the job finishes:
         update_type="job_progress" with the final status.
    """
    review_service = VerificationReviewService(db)
    review = await review_service.start(review_id=review_id, started_by=ctx["email"])

    # Capture the LLM provider/model at job creation time for cost tracking
    try:
        llm = get_llm_client()
        provider, model = llm.provider, llm.model
    except LLMError:
        provider = model = None

    # Create the bulk eval job in pending state
    job_service = VerificationJobService(db)
    job = await job_service.create(
        review_id=review_id,
        kind="bulk_evaluate",
        started_by=ctx["email"],
        llm_provider=provider,
        llm_model=model,
    )
    job_id = str(job["_id"])

    # Tag the review with the latest job so subsequent GET /{review_id}
    # calls can show the active job without an extra query.
    from bson import ObjectId
    await db["verification_reviews"].update_one(
        {"_id": ObjectId(review_id)},
        {"$set": {"latest_job_id": job_id}},
    )

    # Notify other clients that verification has started. They'll show the
    # "Verification running" badge and refetch job status.
    await trigger_verification_review_update_webhook(
        project_id=ctx["project_id"],
        review_id=review_id,
        user_email=ctx["email"],
        update_type="started",
        metadata={"jobId": job_id, "jobKind": "bulk_evaluate"},
    )

    # Schedule the actual work to run after the response is sent.
    # NOTE: the background worker is responsible for firing the
    # "job_progress" webhook when the job completes/fails. It already has
    # review_id + job_id and can fetch project_id from the review doc.
    background_tasks.add_task(
        run_bulk_eval_job,
        review_id=review_id,
        job_id=job_id,
        evaluated_by=ctx["email"],
    )

    # Re-fetch so the response includes latest_job_id
    return await review_service.get_by_id(review_id)


# ── Complete / Uncomplete ────────────────────────────────────────────────────

@router.post(
    "/{review_id}/complete",
    response_model=VerificationReviewResponse,
    status_code=status.HTTP_200_OK,
)
async def complete_review(
    review_id: str,
    ctx:       ProjectRoleContext = Depends(require_reviewer_or_admin),
    db:        AsyncIOMotorDatabase = Depends(get_db),
):
    """
    Mark the review as `completed`. Reviewer's call — no automatic
    precondition checks. Requires reviewer or admin role.

    Reversible: a reviewer can later call POST /uncomplete to flip the
    status back to in_progress.
    """
    service = VerificationReviewService(db)
    updated = await service.complete(review_id=review_id, completed_by=ctx["email"])
    await trigger_verification_review_update_webhook(
        project_id=ctx["project_id"],
        review_id=review_id,
        user_email=ctx["email"],
        update_type="completed",
    )
    return updated


@router.post(
    "/{review_id}/uncomplete",
    response_model=VerificationReviewResponse,
    status_code=status.HTTP_200_OK,
)
async def uncomplete_review(
    review_id: str,
    ctx:       ProjectRoleContext = Depends(require_reviewer_or_admin),
    db:        AsyncIOMotorDatabase = Depends(get_db),
):
    """
    Revert a completed review back to `in_progress`. Reviewer's call.
    Used when a completed review needs further work — e.g. the source
    HARA was updated.
    """
    service = VerificationReviewService(db)
    updated = await service.uncomplete(review_id=review_id, reopened_by=ctx["email"])
    await trigger_verification_review_update_webhook(
        project_id=ctx["project_id"],
        review_id=review_id,
        user_email=ctx["email"],
        update_type="uncompleted",
    )
    return updated


# ── Job status (polling) ─────────────────────────────────────────────────────

@router.get(
    "/{review_id}/job-status",
    status_code=status.HTTP_200_OK,
)
async def get_job_status(
    review_id: str,
    ctx:       ProjectRoleContext = Depends(require_member),
    db:        AsyncIOMotorDatabase = Depends(get_db),
):
    """
    Return the most recent verification job for this review, or null if
    no job has ever run. Frontend polls this every 2 seconds while a
    job is in pending/running state.
    """
    job_service = VerificationJobService(db)
    job = await job_service.get_latest_for_review(review_id)
    if not job:
        return None
    return job_service.to_response_dict(job)


# ── Row results for one question ─────────────────────────────────────────────

@router.get(
    "/{review_id}/questions/{question_id}/results",
    response_model=List[VerificationResultResponse],
    status_code=status.HTTP_200_OK,
)
async def get_question_results(
    review_id:    str,
    question_id:  str,
    ctx:          ProjectRoleContext = Depends(require_member),
    db:           AsyncIOMotorDatabase = Depends(get_db),
):
    """
    Fetch all row results for one question, with staleness + orphan
    flags computed against the live HARA.

    For each row we compare its stored snapshot against the current
    entity state. Any field difference (strict mode rules) flips
    `stale=true` and populates `staleDiff`. If the entity referenced
    by the row_key no longer exists in the HARA, `orphaned=true`.
    """
    result_service = VerificationResultService(db)
    docs = await result_service.get_results_for_question(review_id, question_id)
    if not docs:
        return []

    # We need the review's HARA id to load live entities for comparison.
    review_service = VerificationReviewService(db)
    review = await review_service.get_by_id(review_id)
    hara_id = (
        getattr(review, "analysis_id", None)
        or getattr(review, "analysisId", None)
    )
    if not hara_id:
        # Defensive — shouldn't happen on a properly-created review
        return [result_service.to_response(d) for d in docs]

    # Single shared loader so the same HARA collections are only hit once
    # per request, regardless of how many rows we process.
    loader = HaraDataLoader(db, hara_id)
    try:
        await loader.get_hara()
        hara_exists = True
    except HaraNotFoundError:
        hara_exists = False

    out: List[VerificationResultResponse] = []
    for d in docs:
        if not hara_exists:
            out.append(result_service.to_response(d, orphaned=True))
            continue
        stale, diff, orphaned = await compute_staleness(loader=loader, row_doc=d)
        out.append(result_service.to_response(
            d,
            stale=stale,
            stale_diff=diff,
            orphaned=orphaned,
        ))
    return out


# ── Regenerate one question (background job) ─────────────────────────────────

@router.post(
    "/{review_id}/questions/{question_id}/regenerate",
    status_code=status.HTTP_202_ACCEPTED,
)
async def regenerate_question(
    review_id:        str,
    question_id:      str,
    background_tasks: BackgroundTasks,
    ctx:              ProjectRoleContext = Depends(require_reviewer_or_admin),
    db:               AsyncIOMotorDatabase = Depends(get_db),
):
    """
    Re-evaluate every row of one question. Upsert semantics replace
    existing results in place.

    Runs in a background task; poll /job-status for progress. Returns
    202 Accepted with the created job id.
    """
    try:
        llm = get_llm_client()
        provider, model = llm.provider, llm.model
    except LLMError:
        provider = model = None

    job_service = VerificationJobService(db)
    job = await job_service.create(
        review_id=review_id,
        kind="regenerate_question",
        started_by=ctx["email"],
        target_question_id=question_id,
        llm_provider=provider,
        llm_model=model,
    )
    job_id = str(job["_id"])

    from bson import ObjectId
    await db["verification_reviews"].update_one(
        {"_id": ObjectId(review_id)},
        {"$set": {"latest_job_id": job_id}},
    )

    # Notify other clients that a question regenerate has started.
    await trigger_verification_review_update_webhook(
        project_id=ctx["project_id"],
        review_id=review_id,
        user_email=ctx["email"],
        update_type="started",
        metadata={
            "jobId":      job_id,
            "jobKind":    "regenerate_question",
            "questionId": question_id,
        },
    )

    # NOTE: the background worker fires the completion webhook
    # (update_type="question_regenerated") when the job finishes.
    background_tasks.add_task(
        run_regenerate_question_job,
        review_id=review_id,
        job_id=job_id,
        question_id=question_id,
        evaluated_by=ctx["email"],
    )

    return {"jobId": job_id, "reviewId": review_id, "questionId": question_id}


# ── Regenerate one row (synchronous) ─────────────────────────────────────────

@router.post(
    "/{review_id}/questions/{question_id}/rows/{row_key:path}/regenerate",
    response_model=VerificationResultResponse,
    status_code=status.HTTP_200_OK,
)
async def regenerate_row(
    review_id:   str,
    question_id: str,
    row_key:     str,
    ctx:         ProjectRoleContext = Depends(require_reviewer_or_admin),
    db:          AsyncIOMotorDatabase = Depends(get_db),
):
    """
    Re-evaluate one specific row. Synchronous — runs the LLM call in the
    request handler (~2s) so the caller gets the updated row back
    directly. No background job needed for single rows.

    Row keys contain colons (e.g. `assessment:H001:OS1`) so the frontend
    must URL-encode them. FastAPI's `path` converter accepts them
    unencoded too.
    """
    persisted = await evaluate_single_row(
        db=db,
        review_id=review_id,
        question_id=question_id,
        row_key=row_key,
        evaluated_by=ctx["email"],
    )
    result_service = VerificationResultService(db)
    response = result_service.to_response(persisted)
    # Notify other clients that this row has fresh verdict + rationale.
    await trigger_verification_review_update_webhook(
        project_id=ctx["project_id"],
        review_id=review_id,
        user_email=ctx["email"],
        update_type="row_regenerated",
        metadata={"questionId": question_id, "rowKey": row_key},
    )
    return response


# ── Reviewer override ────────────────────────────────────────────────────────

@router.post(
    "/{review_id}/questions/{question_id}/rows/{row_key:path}/override",
    response_model=VerificationResultResponse,
    status_code=status.HTTP_200_OK,
)
async def apply_override(
    review_id:   str,
    question_id: str,
    row_key:     str,
    payload:     ReviewerOverrideRequest,
    ctx:         ProjectRoleContext = Depends(require_reviewer_or_admin),
    db:          AsyncIOMotorDatabase = Depends(get_db),
):
    """Reviewer overrides the LLM verdict for one row."""
    result_service = VerificationResultService(db)
    persisted = await result_service.apply_override(
        review_id=review_id,
        question_id=question_id,
        row_key=row_key,
        verdict=payload.verdict,
        rationale=payload.rationale,
        reviewer=ctx["email"],
    )
    response = result_service.to_response(persisted)
    await trigger_verification_review_update_webhook(
        project_id=ctx["project_id"],
        review_id=review_id,
        user_email=ctx["email"],
        update_type="override_applied",
        metadata={"questionId": question_id, "rowKey": row_key, "verdict": payload.verdict},
    )
    return response


@router.delete(
    "/{review_id}/questions/{question_id}/rows/{row_key:path}/override",
    response_model=VerificationResultResponse,
    status_code=status.HTTP_200_OK,
)
async def clear_override(
    review_id:   str,
    question_id: str,
    row_key:     str,
    ctx:         ProjectRoleContext = Depends(require_reviewer_or_admin),
    db:          AsyncIOMotorDatabase = Depends(get_db),
):
    """Clear a reviewer override, reverting to the LLM verdict."""
    result_service = VerificationResultService(db)
    persisted = await result_service.clear_override(
        review_id=review_id,
        question_id=question_id,
        row_key=row_key,
    )
    response = result_service.to_response(persisted)
    await trigger_verification_review_update_webhook(
        project_id=ctx["project_id"],
        review_id=review_id,
        user_email=ctx["email"],
        update_type="override_cleared",
        metadata={"questionId": question_id, "rowKey": row_key},
    )
    return response