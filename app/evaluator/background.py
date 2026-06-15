# app/evaluator/background.py

"""
Background-task wrappers for verification evaluation.

These functions are passed to FastAPI's BackgroundTasks. They run AFTER
the HTTP response has been sent, so they don't block the endpoint.

Each wrapper:
    1. Marks the job as running
    2. Calls the orchestrator method
    3. Marks the job as completed or failed based on outcome

The wrappers create their own MotorClient + database handle because the
request-scoped `db` dependency may be torn down before the background
task runs. We open a fresh connection scoped to the task.
"""

from __future__ import annotations

import logging
from typing import Optional

from motor.motor_asyncio import AsyncIOMotorClient

from app.config import settings
from app.evaluator.service import EvaluatorService
from app.services.verification_job_service import VerificationJobService


log = logging.getLogger(__name__)


# ── Bulk eval ─────────────────────────────────────────────────────────────────

async def run_bulk_eval_job(
    review_id:    str,
    job_id:       str,
    evaluated_by: str,
) -> None:
    """
    Background task: evaluate every LLM-evaluable question in the review.
    Owns the job lifecycle (running → completed | failed).
    """
    client = AsyncIOMotorClient(settings.MONGODB_URL)
    db = client[settings.DATABASE_NAME]
    job_service = VerificationJobService(db)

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
    except Exception as e:
        log.exception("Bulk eval failed for review=%s job=%s", review_id, job_id)
        await job_service.mark_failed(job_id, error=str(e))
    finally:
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
    """
    client = AsyncIOMotorClient(settings.MONGODB_URL)
    db = client[settings.DATABASE_NAME]
    job_service = VerificationJobService(db)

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
    finally:
        client.close()