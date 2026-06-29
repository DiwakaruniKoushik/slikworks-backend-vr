# app/services/verification_review_service.py

"""
VerificationReviewService — analysis-agnostic CRUD for verification docs.

This service is intentionally generic: it stores criteria + questions and
doesn't care whether the underlying analysis is HARA, FMEA, STPA, etc. The
only analysis-specific code lives in `verification_templates/` and is
referenced by (standard, analysis_type) when creating a new doc.

Collection: `verification_reviews` in fmea_db.
Index: unique on (analysis_type, analysis_id) — one shared doc per analysis.
       project_id (single field) — backs list_for_project.

Concurrency model:
- One shared doc per HARA. Multiple reviewers update the same doc.
- Custom question add/edit/delete operations are atomic via $-positional
  updates. Last-write-wins on question content edits.
"""

from datetime import datetime
from typing import List, Optional
from bson import ObjectId
from fastapi import HTTPException
from motor.motor_asyncio import AsyncIOMotorDatabase

from app.models.verification_review import (
    QuestionScope,
    TemplateCriterion,
    VerificationCriterion,
    VerificationQuestion,
    VerificationReviewInDB,
    VerificationReviewResponse,
)
from app.services.verification_templates import get_template, TemplateNotFoundError


COLLECTION = "verification_reviews"

# Used to look up the source analysis's display name when auto-generating
# the verification review name. The first time we add other analyses (FMEA,
# FMEDA, etc.), extend this map with their collection names.
ANALYSIS_COLLECTIONS = {
    "hara": "hara_studies",
    "fmea":  "analyses",
    # "fmeda": "analyses",      # future
    # "stpa":  "stpa_studies",  # future
}


class VerificationReviewService:
    def __init__(self, db: AsyncIOMotorDatabase):
        self.db = db
        self.col = db[COLLECTION]

    # ── Indexes (called once at startup) ──────────────────────────────────────

    async def ensure_indexes(self) -> None:
        """Idempotent — safe to call on every startup."""
        await self.col.create_index(
            [("analysis_type", 1), ("analysis_id", 1)],
            unique=True,
            name="uniq_analysis",
        )
        await self.col.create_index("project_id", name="by_project")

    # ── Template fetching ─────────────────────────────────────────────────────

    @staticmethod
    def get_template_criteria(
        standard: str,
        analysis_type: str,
        **kwargs,
    ) -> List[TemplateCriterion]:
        """
        Returns the built-in template criteria for the given standard + analysis.

        `**kwargs` is forwarded into the template builder. For FMEA, the route
        layer must pass `fmea_type="system" | "hw" | "sw"` — FMEA's three
        sub-types have different judgement criteria per question.

        Raises HTTPException 404 if the (standard, analysis_type) combination
        isn't registered.
        Raises HTTPException 400 if the template builder rejects the kwargs
        (e.g. invalid fmea_type value).
        """
        try:
            return get_template(standard, analysis_type, **kwargs)
        except TemplateNotFoundError as e:
            raise HTTPException(status_code=404, detail=str(e))
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
    # ── Internal helpers ──────────────────────────────────────────────────────

    @staticmethod
    def _next_custom_question_id(criterion: dict) -> str:
        """
        Returns the next custom question id for a criterion in the form
        `<criterion_id>-CUSTOM-<n>`, where n is 1-based and avoids collisions
        with existing question ids on the criterion.
        """
        criterion_id = criterion["criterion_id"]
        existing_ids = {q.get("question_id") for q in criterion.get("questions", [])}
        n = 1
        while True:
            candidate = f"{criterion_id}-CUSTOM-{n}"
            if candidate not in existing_ids:
                return candidate
            n += 1

    @staticmethod
    def _to_response(doc: dict) -> VerificationReviewResponse:
        """Convert a raw MongoDB doc into a response model."""
        doc = dict(doc)
        if "_id" in doc:
            doc["id"] = str(doc.pop("_id"))

        # Defensive: backfill `name` for any pre-existing docs that don't have it.
        if "name" not in doc or not doc.get("name"):
            doc["name"] = f"{doc.get('analysis_type', 'unknown').upper()} Verification"

        # Defensive: backfill `scope`, `snapshot_fields`, and `judgement_criteria`
        # on any pre-existing questions that don't have them. Per the dev
        # decision to skip a one-shot migration, old reviews start with empty
        # criteria. Users can edit per-question or delete + recreate the review
        # to pick up defaults from the latest template.
        for criterion in doc.get("criteria", []):
            for q in criterion.get("questions", []):
                if "scope" not in q or not q.get("scope"):
                    q["scope"] = "manual_only"
                if "snapshot_fields" not in q:
                    q["snapshot_fields"] = []
                if "judgement_criteria" not in q:
                    q["judgement_criteria"] = []

        return VerificationReviewResponse(**doc)

    async def _get_raw_or_404(self, review_id: str) -> dict:
        try:
            oid = ObjectId(review_id)
        except Exception:
            raise HTTPException(status_code=400, detail="Invalid review id")
        doc = await self.col.find_one({"_id": oid})
        if not doc:
            raise HTTPException(status_code=404, detail="Verification review not found")
        return doc

    async def _fetch_analysis_doc(
        self,
        analysis_type: str,
        analysis_id: str,
        projection: dict,
    ) -> Optional[dict]:
        """
        Fetch the source analysis document with the requested projection.

        Returns None if the analysis isn't registered in ANALYSIS_COLLECTIONS,
        if the id is invalid, or if no doc exists. Callers must handle the
        None case (typically by falling back to a default).

        Centralised here so `_build_default_name` and `_build_template_kwargs`
        share one DB read per `create()` call rather than each doing their own.
        """
        collection_name = ANALYSIS_COLLECTIONS.get(analysis_type)
        if not collection_name:
            return None
        try:
            return await self.db[collection_name].find_one(
                {"_id": ObjectId(analysis_id)},
                projection,
            )
        except Exception:
            return None

    async def _build_template_kwargs(
        self,
        analysis_type: str,
        analysis_doc: Optional[dict],
    ) -> dict:
        """
        Build the per-analysis kwargs to forward into get_template().

        For FMEA: reads fmeaType from the analysis doc. If missing (legacy
        FMEAs from before the field existed, or any other quirk), defaults
        to "system" — matches the FMEA backend's own read-side default in
        `_to_analysis_out`. The migration script eventually backfills this,
        but the safety net here means we don't fail review-create on a
        legacy doc.

        For HARA: no kwargs needed; returns empty dict.

        For unknown analysis types: empty dict (the template builder will
        get nothing extra and will succeed if it doesn't require kwargs,
        or raise if it does).
        """
        if analysis_type == "fmea":
            fmea_type = (analysis_doc or {}).get("fmeaType") or "system"
            return {"fmea_type": fmea_type}
        return {}

    async def _build_default_name(
        self,
        analysis_type: str,
        analysis_doc: Optional[dict],
    ) -> str:
        """
        Build the default verification review name from the already-fetched
        analysis document. Falls back to "<ANALYSIS_TYPE> Verification" if
        the analysis can't be found or has no name.

        Signature changed in chunk 2: now takes the pre-fetched analysis doc
        rather than fetching it itself, so `create()` can share one DB read
        with `_build_template_kwargs`.
        """
        if analysis_doc and analysis_doc.get("name"):
            return f"{analysis_type.upper()} Verification - {analysis_doc['name']}"
        return f"{analysis_type.upper()} Verification"

    # ── Public API ────────────────────────────────────────────────────────────

    async def get_by_analysis(
        self,
        analysis_type: str,
        analysis_id:   str,
    ) -> Optional[VerificationReviewResponse]:
        """Returns the existing verification doc for an analysis, or None."""
        doc = await self.col.find_one({
            "analysis_type": analysis_type,
            "analysis_id":   analysis_id,
        })
        if not doc:
            return None
        return self._to_response(doc)

    async def get_by_id(self, review_id: str) -> VerificationReviewResponse:
        doc = await self._get_raw_or_404(review_id)
        return self._to_response(doc)

    async def list_for_project(
        self,
        project_id: str,
    ) -> List[VerificationReviewResponse]:
        """
        Return every verification review in a project, regardless of which
        analysis type it covers.

        Sorted by updated_at descending (freshest-touched first), matching
        the frontend list-page sort. Pagination not implemented — current
        scale (tens of reviews per project at most) doesn't warrant it; the
        backing index (`by_project` on project_id) keeps the find cheap.

        Replaces the previous frontend pattern of enumerating HARAs + FMEAs
        and calling get_by_analysis per analysis. One DB query instead of
        N+M HTTP round trips from the client.

        Notes:
        - Reads ALL reviews regardless of analysis_type. The frontend can
          filter or group as needed.
        - Each doc passes through `_to_response`, so the same defensive
          backfills applied by get_by_id / get_by_analysis are applied here.
          Older reviews missing `name` / per-question `scope` / etc. surface
          with the same defaults the single-fetch routes use.
        """
        cursor = (
            self.col
                .find({"project_id": project_id})
                .sort("updated_at", -1)
        )
        docs = await cursor.to_list(length=None)
        return [self._to_response(d) for d in docs]

    async def create(
        self,
        project_id:    str,
        analysis_type: str,
        analysis_id:   str,
        standard:      str,
        created_by:    str,
    ) -> VerificationReviewResponse:
        """
        Create a new verification doc in `configuring` state, snapshotting the
        built-in criteria into the doc.

        Each built-in question is persisted with its scope, snapshot_fields, and
        judgement_criteria from the template, so the LLM evaluator can dispatch
        correctly without re-reading the template and so judgement criteria are
        editable per-review without affecting the template or other reviews.

        Idempotent: if a doc already exists for (analysis_type, analysis_id),
        returns the existing doc unchanged.
        """
        existing = await self.col.find_one({
            "analysis_type": analysis_type,
            "analysis_id":   analysis_id,
        })
        if existing:
            return self._to_response(existing)

        # One DB read to source both the default name and any per-analysis
        # template kwargs (e.g. fmeaType for FMEA). The projection asks for
        # `name` (used by _build_default_name for all analyses) and
        # `fmeaType` (consumed by _build_template_kwargs for FMEA; harmless
        # if absent for other analyses).
        analysis_doc = await self._fetch_analysis_doc(
            analysis_type,
            analysis_id,
            projection={"name": 1, "fmeaType": 1},
        )

        template_kwargs = await self._build_template_kwargs(analysis_type, analysis_doc)

        try:
            template = get_template(standard, analysis_type, **template_kwargs)
        except TemplateNotFoundError as e:
            raise HTTPException(status_code=404, detail=str(e))
        except ValueError as e:
            # FMEA template raises ValueError on invalid fmea_type. With the
            # safety-net default in _build_template_kwargs this shouldn't
            # happen, but surface it as a 400 if it does so the caller knows.
            raise HTTPException(status_code=400, detail=str(e))

        default_name = await self._build_default_name(analysis_type, analysis_doc)

        now = datetime.utcnow()

        criteria_docs = []
        for c in template:
            criteria_docs.append({
                "criterion_id": c.criterion_id,
                "name":         c.name,
                "description":  c.description,
                "questions": [
                    {
                        "question_id":        q.question_id,
                        "text":               q.text,
                        "source":             "builtin",
                        "scope":              q.scope,
                        "snapshot_fields":    list(q.snapshot_fields),
                        "judgement_criteria": list(q.judgement_criteria),
                        "added_by":           None,
                        "added_at":           None,
                        "answer":             None,
                        "verdict":            None,
                        "answered_by":        None,
                        "answered_at":        None,
                    }
                    for q in c.questions
                ],
            })

        doc = {
            "analysis_type": analysis_type,
            "analysis_id":   analysis_id,
            "project_id":    project_id,
            "name":          default_name,
            "standard":      standard,
            "status":        "configuring",
            "criteria":      criteria_docs,
            "started_at":    None,
            "completed_at":  None,
            "created_by":    created_by,
            "created_at":    now,
            "updated_by":    created_by,
            "updated_at":    now,
        }

        result = await self.col.insert_one(doc)
        doc["_id"] = result.inserted_id
        return self._to_response(doc)

    # ── Rename + delete ───────────────────────────────────────────────────────

    async def update_name(
        self,
        review_id:  str,
        new_name:   str,
        updated_by: str,
    ) -> VerificationReviewResponse:
        """Rename a verification review."""
        trimmed = new_name.strip()
        if not trimmed:
            raise HTTPException(status_code=400, detail="Name cannot be empty")

        try:
            oid = ObjectId(review_id)
        except Exception:
            raise HTTPException(status_code=400, detail="Invalid review id")

        now = datetime.utcnow()
        result = await self.col.find_one_and_update(
            {"_id": oid},
            {"$set": {
                "name":       trimmed,
                "updated_by": updated_by,
                "updated_at": now,
            }},
            return_document=True,
        )
        if not result:
            raise HTTPException(status_code=404, detail="Verification review not found")
        return self._to_response(result)

    async def delete(self, review_id: str) -> None:
        """Hard-delete a verification review."""
        try:
            oid = ObjectId(review_id)
        except Exception:
            raise HTTPException(status_code=400, detail="Invalid review id")

        result = await self.col.delete_one({"_id": oid})
        if result.deleted_count == 0:
            raise HTTPException(status_code=404, detail="Verification review not found")

    # ── Custom question CRUD ──────────────────────────────────────────────────

    async def add_custom_question(
        self,
        review_id:    str,
        criterion_id: str,
        text:         str,
        scope:        QuestionScope,
        added_by:     str,
    ) -> VerificationReviewResponse:
        """
        Add a custom question to a criterion. Returns the updated doc.

        Reviewer-supplied `scope` declares how the LLM (if configured) will
        evaluate this question. `snapshot_fields` and `judgement_criteria`
        start empty. Users can add criteria via the PUT judgement-criteria
        route after adding the question.

        Built-in questions are immutable; this only adds new questions with
        `source="custom"`.
        """
        doc = await self._get_raw_or_404(review_id)

        criterion = next(
            (c for c in doc.get("criteria", []) if c.get("criterion_id") == criterion_id),
            None,
        )
        if criterion is None:
            raise HTTPException(status_code=404, detail="Criterion not found")

        new_question = {
            "question_id":        self._next_custom_question_id(criterion),
            "text":               text.strip(),
            "source":             "custom",
            "scope":              scope,
            "snapshot_fields":    [],
            "judgement_criteria": [],
            "added_by":           added_by,
            "added_at":           datetime.utcnow(),
            "answer":             None,
            "verdict":            None,
            "answered_by":        None,
            "answered_at":        None,
        }

        now = datetime.utcnow()
        result = await self.col.find_one_and_update(
            {"_id": doc["_id"], "criteria.criterion_id": criterion_id},
            {
                "$push": {"criteria.$.questions": new_question},
                "$set":  {"updated_at": now, "updated_by": added_by},
            },
            return_document=True,
        )
        if not result:
            raise HTTPException(status_code=409, detail="Concurrent update conflict")
        return self._to_response(result)

    async def update_custom_question(
        self,
        review_id:    str,
        criterion_id: str,
        question_id:  str,
        text:         str,
        scope:        Optional[QuestionScope],
        updated_by:   str,
    ) -> VerificationReviewResponse:
        """
        Edit a custom question's text and (optionally) scope. If `scope` is
        None, the existing scope is preserved.

        Rejects with 400 if the question is built-in.
        """
        doc = await self._get_raw_or_404(review_id)

        criterion = next(
            (c for c in doc.get("criteria", []) if c.get("criterion_id") == criterion_id),
            None,
        )
        if criterion is None:
            raise HTTPException(status_code=404, detail="Criterion not found")

        question = next(
            (q for q in criterion.get("questions", []) if q.get("question_id") == question_id),
            None,
        )
        if question is None:
            raise HTTPException(status_code=404, detail="Question not found")
        if question.get("source") == "builtin":
            raise HTTPException(
                status_code=400,
                detail="Built-in questions cannot be edited.",
            )

        now = datetime.utcnow()

        # Build the $set clause: always update text + audit fields; only update
        # scope if the caller supplied a new value.
        set_fields = {
            "criteria.$[c].questions.$[q].text": text.strip(),
            "updated_at": now,
            "updated_by": updated_by,
        }
        if scope is not None:
            set_fields["criteria.$[c].questions.$[q].scope"] = scope

        result = await self.col.find_one_and_update(
            {"_id": doc["_id"]},
            {"$set": set_fields},
            array_filters=[
                {"c.criterion_id": criterion_id},
                {"q.question_id": question_id, "q.source": "custom"},
            ],
            return_document=True,
        )
        if not result:
            raise HTTPException(status_code=409, detail="Concurrent update conflict")
        return self._to_response(result)

    async def delete_custom_question(
        self,
        review_id:    str,
        criterion_id: str,
        question_id:  str,
        updated_by:   str,
    ) -> VerificationReviewResponse:
        """Delete a custom question. Rejects with 400 if built-in."""
        doc = await self._get_raw_or_404(review_id)

        criterion = next(
            (c for c in doc.get("criteria", []) if c.get("criterion_id") == criterion_id),
            None,
        )
        if criterion is None:
            raise HTTPException(status_code=404, detail="Criterion not found")

        question = next(
            (q for q in criterion.get("questions", []) if q.get("question_id") == question_id),
            None,
        )
        if question is None:
            raise HTTPException(status_code=404, detail="Question not found")
        if question.get("source") == "builtin":
            raise HTTPException(
                status_code=400,
                detail="Built-in questions cannot be deleted.",
            )

        now = datetime.utcnow()
        result = await self.col.find_one_and_update(
            {"_id": doc["_id"], "criteria.criterion_id": criterion_id},
            {
                "$pull": {
                    "criteria.$.questions": {
                        "question_id": question_id,
                        "source":      "custom",
                    },
                },
                "$set": {"updated_at": now, "updated_by": updated_by},
            },
            return_document=True,
        )
        if not result:
            raise HTTPException(status_code=409, detail="Concurrent update conflict")
        return self._to_response(result)

    # ── Judgement criteria ────────────────────────────────────────────────────

    async def update_judgement_criteria(
        self,
        review_id:    str,
        criterion_id: str,
        question_id:  str,
        criteria:     List[str],
        updated_by:   str,
    ) -> VerificationReviewResponse:
        """
        Replace a question's judgement_criteria list. Works on BOTH built-in
        and custom questions — judgement criteria are per-review and may be
        customised by the reviewer regardless of question source.

        Empty list is allowed (clears all criteria, LLM falls back to general
        question text + platform guidance). Bullets are stripped of leading
        "•" / "-" markers and surrounding whitespace; blank entries after
        stripping are dropped.
        """
        doc = await self._get_raw_or_404(review_id)

        criterion = next(
            (c for c in doc.get("criteria", []) if c.get("criterion_id") == criterion_id),
            None,
        )
        if criterion is None:
            raise HTTPException(status_code=404, detail="Criterion not found")

        question = next(
            (q for q in criterion.get("questions", []) if q.get("question_id") == question_id),
            None,
        )
        if question is None:
            raise HTTPException(status_code=404, detail="Question not found")

        # Normalise: strip whitespace + leading bullet/dash markers, drop blanks
        cleaned: List[str] = []
        for raw in criteria:
            if not isinstance(raw, str):
                continue
            s = raw.strip().lstrip("•").lstrip("-").strip()
            if s:
                cleaned.append(s)

        now = datetime.utcnow()
        result = await self.col.find_one_and_update(
            {"_id": doc["_id"]},
            {
                "$set": {
                    "criteria.$[c].questions.$[q].judgement_criteria": cleaned,
                    "updated_at": now,
                    "updated_by": updated_by,
                },
            },
            array_filters=[
                {"c.criterion_id": criterion_id},
                {"q.question_id":  question_id},
            ],
            return_document=True,
        )
        if not result:
            raise HTTPException(status_code=409, detail="Concurrent update conflict")
        return self._to_response(result)

    # ── Start verification ────────────────────────────────────────────────────

    async def start(
        self,
        review_id:  str,
        started_by: str,
    ) -> VerificationReviewResponse:
        """
        Transition `configuring → in_progress` and stamp started_at.
        Idempotent: returns the doc unchanged if already started/completed.
        """
        doc = await self._get_raw_or_404(review_id)

        if doc.get("status") in ("in_progress", "completed"):
            return self._to_response(doc)

        now = datetime.utcnow()
        result = await self.col.find_one_and_update(
            {"_id": doc["_id"], "status": "configuring"},
            {
                "$set": {
                    "status":     "in_progress",
                    "started_at": now,
                    "updated_at": now,
                    "updated_by": started_by,
                },
            },
            return_document=True,
        )
        if not result:
            refreshed = await self.col.find_one({"_id": doc["_id"]})
            return self._to_response(refreshed)
        return self._to_response(result)

    # ── Complete / Uncomplete ─────────────────────────────────────────────────

    async def complete(
        self,
        review_id:    str,
        completed_by: str,
    ) -> VerificationReviewResponse:
        """
        Mark the review as `completed`. Stamps `completed_at` and audit fields.

        Preconditions
        -------------
        No automatic checks — the reviewer decides when the review is done.
        That includes leaving questions un-answered or stale; the reviewer
        is responsible for judging whether the work is sufficient.

        Idempotent
        ----------
        Calling on an already-completed review returns the doc unchanged.
        Calling on a `configuring` review (i.e. never started) is treated
        as completing-without-LLM-evaluation, which is valid for purely
        manual reviews.
        """
        doc = await self._get_raw_or_404(review_id)

        if doc.get("status") == "completed":
            return self._to_response(doc)

        now = datetime.utcnow()
        result = await self.col.find_one_and_update(
            {"_id": doc["_id"]},
            {
                "$set": {
                    "status":       "completed",
                    "completed_at": now,
                    "updated_at":   now,
                    "updated_by":   completed_by,
                },
            },
            return_document=True,
        )
        if not result:
            raise HTTPException(status_code=409, detail="Concurrent update conflict")
        return self._to_response(result)

    async def uncomplete(
        self,
        review_id:    str,
        reopened_by:  str,
    ) -> VerificationReviewResponse:
        """
        Revert a completed review back to `in_progress`. Clears `completed_at`.

        Only meaningful when the current status is `completed`. Calling on a
        non-completed review is a no-op (idempotent) — we don't drag a
        `configuring` review forward to `in_progress` here; that's `start()`'s
        job, not this method's.
        """
        doc = await self._get_raw_or_404(review_id)

        if doc.get("status") != "completed":
            # Already non-completed; nothing to do
            return self._to_response(doc)

        now = datetime.utcnow()
        result = await self.col.find_one_and_update(
            {"_id": doc["_id"], "status": "completed"},
            {
                "$set": {
                    "status":     "in_progress",
                    "updated_at": now,
                    "updated_by": reopened_by,
                },
                "$unset": {
                    "completed_at": "",
                },
            },
            return_document=True,
        )
        if not result:
            # Another writer beat us to it; return whatever's there now.
            refreshed = await self.col.find_one({"_id": doc["_id"]})
            return self._to_response(refreshed)
        return self._to_response(result)