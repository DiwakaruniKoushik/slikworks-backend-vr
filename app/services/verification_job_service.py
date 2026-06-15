# app/services/verification_job_service.py

"""
VerificationJobService — tracks bulk evaluation jobs.

One document per kicked-off evaluation. Same pattern as the FMEA verify
pipeline: caller `create()`s a job, runs the work in a FastAPI
BackgroundTask, and periodically calls `update_progress()` /
`mark_completed()` / `mark_failed()` so the frontend polling endpoint
sees live updates.

This service does NOT execute the work itself — it just records state.
The evaluator service owns the actual computation.
"""

from __future__ import annotations

from datetime import datetime
from typing import List, Optional

from bson import ObjectId
from fastapi import HTTPException
from motor.motor_asyncio import AsyncIOMotorDatabase

from app.models.verification_job import JobKind, JobProgress, JobStatus


COLLECTION = "verification_jobs"


class VerificationJobService:
    def __init__(self, db: AsyncIOMotorDatabase):
        self.db = db
        self.col = db[COLLECTION]

    # ── Indexes ───────────────────────────────────────────────────────────────

    async def ensure_indexes(self) -> None:
        """Idempotent — safe to call on every startup."""
        await self.col.create_index([("review_id", 1), ("started_at", -1)], name="by_review_time")
        # TTL: completed/failed jobs auto-expire after 30 days
        await self.col.create_index(
            "completed_at",
            expireAfterSeconds=60 * 60 * 24 * 30,
            name="job_ttl",
        )

    # ── Create ────────────────────────────────────────────────────────────────

    async def create(
        self,
        *,
        review_id:          str,
        kind:               JobKind,
        started_by:         str,
        total:              int = 0,
        target_question_id: Optional[str] = None,
        target_row_key:     Optional[str] = None,
        llm_provider:       Optional[str] = None,
        llm_model:          Optional[str] = None,
    ) -> dict:
        """Create a new job in `pending` state. Returns the inserted doc."""
        now = datetime.utcnow()
        doc = {
            "review_id":          review_id,
            "kind":               kind,
            "status":             "pending",
            "progress":           {"total": total, "completed": 0, "failed": 0},
            "current_stage":      None,
            "error":              None,
            "started_at":         now,
            "completed_at":       None,
            "started_by":         started_by,
            "target_question_id": target_question_id,
            "target_row_key":     target_row_key,
            "llm_provider":       llm_provider,
            "llm_model":          llm_model,
        }
        result = await self.col.insert_one(doc)
        doc["_id"] = result.inserted_id
        return doc

    # ── Read ──────────────────────────────────────────────────────────────────

    async def get_by_id(self, job_id: str) -> dict:
        if not ObjectId.is_valid(job_id):
            raise HTTPException(status_code=400, detail="Invalid job id")
        doc = await self.col.find_one({"_id": ObjectId(job_id)})
        if not doc:
            raise HTTPException(status_code=404, detail="Job not found")
        return doc

    async def get_latest_for_review(self, review_id: str) -> Optional[dict]:
        """Return the most recent job for a review, or None."""
        return await self.col.find_one(
            {"review_id": review_id},
            sort=[("started_at", -1)],
        )

    # ── State transitions ─────────────────────────────────────────────────────

    async def mark_running(self, job_id: str, current_stage: Optional[str] = None) -> None:
        await self.col.update_one(
            {"_id": ObjectId(job_id)},
            {"$set": {
                "status":        "running",
                "current_stage": current_stage,
            }},
        )

    async def update_progress(
        self,
        job_id: str,
        *,
        completed:     Optional[int] = None,
        failed:        Optional[int] = None,
        total:         Optional[int] = None,
        current_stage: Optional[str] = None,
    ) -> None:
        """Update job progress. Pass only the fields you want to change."""
        updates: dict = {}
        if completed is not None:     updates["progress.completed"] = completed
        if failed is not None:        updates["progress.failed"]    = failed
        if total is not None:         updates["progress.total"]     = total
        if current_stage is not None: updates["current_stage"]      = current_stage
        if not updates:
            return
        await self.col.update_one({"_id": ObjectId(job_id)}, {"$set": updates})

    async def increment_progress(
        self,
        job_id: str,
        *,
        completed: int = 0,
        failed:    int = 0,
    ) -> None:
        """Atomically increment progress counters."""
        inc: dict = {}
        if completed: inc["progress.completed"] = completed
        if failed:    inc["progress.failed"]    = failed
        if not inc:
            return
        await self.col.update_one({"_id": ObjectId(job_id)}, {"$inc": inc})

    async def mark_completed(self, job_id: str) -> None:
        await self.col.update_one(
            {"_id": ObjectId(job_id)},
            {"$set": {
                "status":        "completed",
                "completed_at":  datetime.utcnow(),
                "current_stage": None,
            }},
        )

    async def mark_failed(self, job_id: str, error: str) -> None:
        await self.col.update_one(
            {"_id": ObjectId(job_id)},
            {"$set": {
                "status":        "failed",
                "error":         error,
                "completed_at":  datetime.utcnow(),
            }},
        )

    # ── Response shaping ──────────────────────────────────────────────────────

    @staticmethod
    def to_response_dict(doc: dict) -> dict:
        """Convert a stored job doc into the camelCase API response shape."""
        return {
            "id":                str(doc["_id"]),
            "reviewId":          doc["review_id"],
            "kind":              doc["kind"],
            "status":            doc["status"],
            "progress": {
                "total":         doc.get("progress", {}).get("total", 0),
                "completed":     doc.get("progress", {}).get("completed", 0),
                "failed":        doc.get("progress", {}).get("failed", 0),
            },
            "currentStage":      doc.get("current_stage"),
            "error":             doc.get("error"),
            "startedAt":         doc["started_at"],
            "completedAt":       doc.get("completed_at"),
            "startedBy":         doc["started_by"],
            "targetQuestionId":  doc.get("target_question_id"),
            "targetRowKey":      doc.get("target_row_key"),
            "llmProvider":       doc.get("llm_provider"),
            "llmModel":          doc.get("llm_model"),
        }