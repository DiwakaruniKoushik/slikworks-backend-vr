# app/evaluator/background.py

"""
Background-task wrappers for verification evaluation.

These functions are passed to FastAPI's BackgroundTasks. They run AFTER
the HTTP response has been sent, so they don't block the endpoint.

Each wrapper:
    1. Marks the job as running
    2. Calls the orchestrator method
    3. Marks the job as completed or failed based on outcome
    4. Fires a webhook on job completion (or failure) so other browser
       sessions on the same project see results populate without F5.

The wrappers create their own MotorClient + database handle because the
request-scoped `db` dependency may be torn down before the background
task runs. We open a fresh connection scoped to the task.

Webhook lookup
--------------
The route handler that scheduled this task already fired a "started"
webhook (it has ctx["project_id"] in hand). When the background job
finishes, we don't have that ctx anymore — we look project_id up from
the review document instead. One extra Mongo read per job; trivial.
If the lookup fails (orphaned job, deleted review, etc.) we log and
continue — webhook failures are NEVER fatal to the job itself.
"""

from __future__ import annotations

import logging
from typing import Optional

from bson import ObjectId
from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorDatabase

from app.config import settings
from app.evaluator.service import EvaluatorService
from app.services.verification_job_service import VerificationJobService
from app.utils.webhook_helper import trigger_verification_review_update_webhook


log = logging.getLogger(__name__)


# ── Helpers ───────────────────────────────────────────────────────────────────

async def _lookup_project_id(db: AsyncIOMotorDatabase, review_id: str) -> Optional[str]:
    """
    Look up the project_id for a review. Returns None if the review can't
    be found or the id is malformed — caller treats None as "skip webhook"
    rather than raising.
    """
    if not ObjectId.is_valid(review_id):
        log.warning("Invalid review_id when looking up project_id: %s", review_id)
        return None
    try:
        review = await db["verification_reviews"].find_one(
            {"_id": ObjectId(review_id)},
            {"project_id": 1},
        )
    except Exception:
        log.exception("Failed to look up project_id for review=%s", review_id)
        return None
    if not review:
        log.warning("Review not found when looking up project_id: %s", review_id)
        return None
    return review.get("project_id")


async def _fire_job_done_webhook(
    *,
    db:           AsyncIOMotorDatabase,
    review_id:    str,
    job_id:       str,
    job_kind:     str,
    job_status:   str,                  # "completed" | "failed"
    evaluated_by: str,
    update_type:  str,                  # "job_progress" or "question_regenerated"
    question_id:  Optional[str] = None,
) -> None:
    """
    Fire a webhook signalling job completion. Never raises — webhook
    failures are logged but don't impact job state.
    """
    project_id = await _lookup_project_id(db, review_id)
    if not project_id:
        log.warning(
            "Skipping job-done webhook: no project_id for review=%s job=%s",
            review_id, job_id,
        )
        return
    metadata = {
        "jobId":     job_id,
        "jobKind":   job_kind,
        "jobStatus": job_status,
    }
    if question_id:
        metadata["questionId"] = question_id

    await trigger_verification_review_update_webhook(
        project_id=project_id,
        review_id=review_id,
        user_email=evaluated_by,
        update_type=update_type,        # type: ignore[arg-type]
        metadata=metadata,
    )


# ── Bulk eval ─────────────────────────────────────────────────────────────────

async def run_bulk_eval_job(
    review_id:    str,
    job_id:       str,
    evaluated_by: str,
) -> None:
    """
    Background task: evaluate every LLM-evaluable question in the review.
    Owns the job lifecycle (running → completed | failed).

    Fires a webhook on terminal state so OTHER browser sessions on the
    same project refresh their results. The user who started the job is
    polling /job-status separately and gets the update through that path;
    the webhook is for everyone else.
    """
    client = AsyncIOMotorClient(settings.MONGODB_URL)
    db = client[settings.DATABASE_NAME]
    job_service = VerificationJobService(db)

    job_status = "failed"  # default if we exception out before reaching success
    try:
        await job_service.mark_running(job_id, current_stage="Starting bulk evaluation")
        evaluator = EvaluatorService(db)
        result = await evaluator.evaluate_review_bulk(
            review_id=review_id,
            evaluated_by=evaluated_by,
            job_id=job_id,
        )
        log.info(
            "Bulk eval complete: review=%s questions=%d/%d rows=%d (%d failed) skipped=%d",
            review_id,
            result.questions_total - result.questions_skipped,
            result.questions_total,
            result.rows_total,
            result.rows_failed,
            result.questions_skipped,
        )
        await job_service.mark_completed(job_id)
        job_status = "completed"
    except Exception as e:
        log.exception("Bulk eval failed for review=%s job=%s", review_id, job_id)
        await job_service.mark_failed(job_id, error=str(e))
        job_status = "failed"
    finally:
        # Fire the webhook BEFORE closing the Mongo client so the helper
        # has a live connection if anything wants to read from db. The
        # helper itself only POSTs over HTTP — it doesn't need db — but
        # _lookup_project_id does.
        try:
            await _fire_job_done_webhook(
                db=db,
                review_id=review_id,
                job_id=job_id,
                job_kind="bulk_evaluate",
                job_status=job_status,
                evaluated_by=evaluated_by,
                update_type="job_progress",
            )
        except Exception:
            log.exception(
                "Failed to fire job-done webhook for bulk_evaluate review=%s job=%s",
                review_id, job_id,
            )
        client.close()


# ── Regenerate one question ──────────────────────────────────────────────────

async def run_regenerate_question_job(
    review_id:    str,
    job_id:       str,
    question_id:  str,
    evaluated_by: str,
) -> None:
    """
    Background task: re-evaluate every row of one question. Upsert
    semantics replace any previous results for the same (review,
    question, row).

    On completion fires a `question_regenerated` webhook — more specific
    than `job_progress` so the frontend can render a targeted "results
    updated for this question" hint if desired. The frontend's debounced
    refetch handles either update_type identically (full refresh).
    """
    client = AsyncIOMotorClient(settings.MONGODB_URL)
    db = client[settings.DATABASE_NAME]
    job_service = VerificationJobService(db)

    job_status = "failed"  # default if we exception out before reaching success
    try:
        await job_service.mark_running(
            job_id,
            current_stage=f"Regenerating {question_id}",
        )
        evaluator = EvaluatorService(db)
        result = await evaluator.evaluate_question(
            review_id=review_id,
            question_id=question_id,
            evaluated_by=evaluated_by,
            job_id=job_id,
        )
        # Manually set the question-level progress total since this is a
        # single-question job (not bulk).
        await job_service.update_progress(
            job_id=job_id,
            total=result.rows_total,
            completed=result.rows_succeeded,
            failed=result.rows_failed,
        )
        await job_service.mark_completed(job_id)
        job_status = "completed"
        log.info(
            "Regenerate question complete: review=%s question=%s rows=%d (%d failed)",
            review_id, question_id, result.rows_total, result.rows_failed,
        )
    except Exception as e:
        log.exception(
            "Regenerate question failed: review=%s question=%s job=%s",
            review_id, question_id, job_id,
        )
        await job_service.mark_failed(job_id, error=str(e))
        job_status = "failed"
    finally:
        try:
            await _fire_job_done_webhook(
                db=db,
                review_id=review_id,
                job_id=job_id,
                job_kind="regenerate_question",
                job_status=job_status,
                evaluated_by=evaluated_by,
                update_type="question_regenerated",
                question_id=question_id,
            )
        except Exception:
            log.exception(
                "Failed to fire job-done webhook for regenerate_question review=%s job=%s",
                review_id, job_id,
            )
        client.close()