# app/services/verification_result_service.py

"""
VerificationResultService — CRUD on `verification_question_results`.

Each row result is uniquely identified by
    (review_id, question_id, row_key)
which is enforced by a unique index. Upsert semantics: re-evaluating the
same row replaces the previous result rather than creating a duplicate.

The service is intentionally thin. Reviewer-facing computation (staleness
diff, effective_verdict, orphan detection) lives on `to_response()` so
storage stays clean and responses stay rich.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from bson import ObjectId
from fastapi import HTTPException
from motor.motor_asyncio import AsyncIOMotorDatabase

from app.models.verification_result import (
    EntityReference,
    QuestionAggregate,
    ReviewerOverride,
    StaleFieldDiff,
    VerificationResultInDB,
    VerificationResultResponse,
)


COLLECTION = "verification_question_results"


# Valid entity_type values, per the EntityReference literal type. Kept here
# (instead of imported) to avoid circular imports with the models module
# and so the coercion table stays close to the code that needs it.
_VALID_ENTITY_TYPES = {
    "hazard", "scenario", "assessment",
    "safety_goal", "vehicle_info", "whole_document",
}

# When the LLM hallucinates an entity_type, map common variants back to
# canonical values. Keys are lowercased + stripped before lookup.
_ENTITY_TYPE_COERCION: Dict[str, str] = {
    # The LLM frequently emits "hazardous_event" when asked about a
    # risk-assessment row — it picks the question's noun ("hazardous event")
    # rather than the row's actual entity type.
    "hazardous_event":   "assessment",
    "hazardous event":   "assessment",
    "risk_assessment":   "assessment",
    "risk assessment":   "assessment",
    # Less common but plausible drifts
    "hazards":           "hazard",
    "scenarios":         "scenario",
    "operating_scenario": "scenario",
    "safety_goals":      "safety_goal",
    "safetygoal":        "safety_goal",
    "document":          "whole_document",
}


def _coerce_entity_type(raw: Any) -> Optional[str]:
    """
    Coerce an LLM-emitted entity_type string into a valid EntityType literal
    or return None if uncoercible. Callers drop references with None.

    Tolerant of: case differences, spaces vs underscores, plurals, and a
    small set of known LLM hallucinations (see _ENTITY_TYPE_COERCION).
    """
    if not isinstance(raw, str):
        return None
    s = raw.strip().lower().replace("-", "_")
    if s in _VALID_ENTITY_TYPES:
        return s
    if s in _ENTITY_TYPE_COERCION:
        return _ENTITY_TYPE_COERCION[s]
    # Last-ditch: try underscoring "hazardous event" -> "hazardous_event"
    s2 = s.replace(" ", "_")
    if s2 in _ENTITY_TYPE_COERCION:
        return _ENTITY_TYPE_COERCION[s2]
    return None


class VerificationResultService:
    def __init__(self, db: AsyncIOMotorDatabase):
        self.db = db
        self.col = db[COLLECTION]

    # ── Indexes ───────────────────────────────────────────────────────────────

    async def ensure_indexes(self) -> None:
        """Idempotent — safe to call on every startup."""
        await self.col.create_index(
            [("review_id", 1), ("question_id", 1), ("row_key", 1)],
            unique=True,
            name="uniq_review_question_row",
        )
        await self.col.create_index(
            [("review_id", 1), ("question_id", 1)],
            name="by_review_question",
        )
        await self.col.create_index("review_id", name="by_review")

    # ── Persistence ───────────────────────────────────────────────────────────

    async def upsert_result(
        self,
        *,
        review_id:           str,
        criterion_id:        str,
        question_id:         str,
        row_key:             str,
        verdict:             str,
        rationale:           str,
        references:          List[Dict[str, str]],
        snapshot:            Dict[str, Any],
        document_updated_at: Optional[datetime],
        evaluated_by:        str,
        tokens_in:           int,
        tokens_out:          int,
        latency_ms:          int,
        content_hash:        Optional[str] = None,
    ) -> dict:
        """
        Upsert one row result. Re-evaluating the same row clears any
        previous reviewer override — the new LLM verdict needs to be
        re-judged by the reviewer.

        References are coerced + filtered at write time so bad LLM output
        never lands on disk. Anything that can't be coerced is dropped.

        Args:
            content_hash:  Only populated for whole_document rows. SHA-256
                           hex digest of the LLM-visible payload (timestamp +
                           audit fields stripped). Used by staleness.py for
                           whole_document staleness detection. None for all
                           other scopes — they use field-by-field snapshot
                           comparison instead.

        Returns the persisted document (raw dict, no Pydantic conversion).
        """
        # Sanitise references before persistence — drop anything we can't
        # coerce to a valid entity_type. This way bad LLM output never
        # reaches downstream code (the response layer just reads the doc).
        clean_refs: List[Dict[str, str]] = []
        for r in (references or []):
            if not isinstance(r, dict):
                continue
            raw_type = r.get("entity_type") or r.get("entityType")
            coerced  = _coerce_entity_type(raw_type)
            if coerced is None:
                # Skip unsanitisable references — better than crashing later
                continue
            entity_id = r.get("entity_id") or r.get("entityId") or ""
            if not isinstance(entity_id, str):
                entity_id = str(entity_id)
            clean_refs.append({
                "entity_type": coerced,
                "entity_id":   entity_id.strip(),
            })

        now = datetime.utcnow()
        doc = {
            "review_id":           review_id,
            "criterion_id":        criterion_id,
            "question_id":         question_id,
            "row_key":             row_key,
            "verdict":             verdict,
            "rationale":           rationale,
            "references":          clean_refs,
            "snapshot":            snapshot,
            "document_updated_at": document_updated_at,
            # content_hash is only set for whole_document rows. Stored as-is
            # on the result document; staleness.py reads it back on GET.
            "content_hash":        content_hash,
            "evaluated_at":        now,
            "evaluated_by":        evaluated_by,
            "tokens_in":           tokens_in,
            "tokens_out":          tokens_out,
            "latency_ms":          latency_ms,
            # Clear override on re-evaluation
            "reviewer_override":   None,
        }

        await self.col.find_one_and_update(
            {
                "review_id":   review_id,
                "question_id": question_id,
                "row_key":     row_key,
            },
            {"$set": doc},
            upsert=True,
            return_document=True,
        )

        # Re-read after upsert so we get the inserted _id
        result = await self.col.find_one({
            "review_id":   review_id,
            "question_id": question_id,
            "row_key":     row_key,
        })
        return result

    # ── Read ──────────────────────────────────────────────────────────────────

    async def get_results_for_question(
        self,
        review_id:   str,
        question_id: str,
    ) -> List[dict]:
        """Fetch all row results for one question of one review."""
        cursor = self.col.find({
            "review_id":   review_id,
            "question_id": question_id,
        })
        return await cursor.to_list(length=None)

    async def get_results_for_review(self, review_id: str) -> List[dict]:
        """Fetch all row results across all questions for a review."""
        cursor = self.col.find({"review_id": review_id})
        return await cursor.to_list(length=None)

    async def get_one(
        self,
        review_id:   str,
        question_id: str,
        row_key:     str,
    ) -> Optional[dict]:
        return await self.col.find_one({
            "review_id":   review_id,
            "question_id": question_id,
            "row_key":     row_key,
        })

    # ── Reviewer override ─────────────────────────────────────────────────────

    async def apply_override(
        self,
        *,
        review_id:    str,
        question_id:  str,
        row_key:      str,
        verdict:      str,
        rationale:    str,
        reviewer:     str,
    ) -> dict:
        """Apply a reviewer override on top of an existing LLM verdict."""
        existing = await self.get_one(review_id, question_id, row_key)
        if existing is None:
            raise HTTPException(
                status_code=404,
                detail=f"No result found for {row_key} in question {question_id}",
            )

        now = datetime.utcnow()
        await self.col.update_one(
            {"_id": existing["_id"]},
            {"$set": {
                "reviewer_override": {
                    "verdict":       verdict,
                    "rationale":     rationale,
                    "overridden_by": reviewer,
                    "overridden_at": now,
                },
            }},
        )
        return await self.col.find_one({"_id": existing["_id"]})

    async def clear_override(
        self,
        *,
        review_id:   str,
        question_id: str,
        row_key:     str,
    ) -> dict:
        existing = await self.get_one(review_id, question_id, row_key)
        if existing is None:
            raise HTTPException(
                status_code=404,
                detail=f"No result found for {row_key}",
            )
        await self.col.update_one(
            {"_id": existing["_id"]},
            {"$set": {"reviewer_override": None}},
        )
        return await self.col.find_one({"_id": existing["_id"]})

    # ── Bulk delete (used when a review is deleted) ──────────────────────────

    async def delete_for_review(self, review_id: str) -> int:
        """Delete every row result for a review. Returns count deleted."""
        result = await self.col.delete_many({"review_id": review_id})
        return result.deleted_count

    # ── Aggregate (used by GET /reviews/{id} to roll up question verdicts) ───

    @staticmethod
    def aggregate_for_question(
        question_id: str,
        results: List[dict],
    ) -> QuestionAggregate:
        """
        Compute aggregate stats for one question from its row results.
        Caller passes the pre-filtered list of results for this question.
        """
        pass_count = fail_count = cond_count = na_count = 0
        stale_count = orphaned_count = 0

        for r in results:
            effective = (
                r.get("reviewer_override", {}).get("verdict")
                if r.get("reviewer_override")
                else r.get("verdict")
            )
            if   effective == "pass":               pass_count += 1
            elif effective == "fail":               fail_count += 1
            elif effective == "conditionally_pass": cond_count += 1
            elif effective == "n/a":                na_count   += 1

            # `stale` and `orphaned` are computed and attached at response
            # time, but if they happen to be present on the input dict
            # (e.g. caller already enriched), respect them here.
            if r.get("stale"):    stale_count    += 1
            if r.get("orphaned"): orphaned_count += 1

        total = len(results)
        if total == 0:
            agg_verdict = "pending"
        elif fail_count > 0:
            agg_verdict = "fail"
        elif cond_count > 0:
            agg_verdict = "conditionally_pass"
        else:
            agg_verdict = "pass"

        return QuestionAggregate(
            question_id=question_id,
            total_rows=total,
            pass_count=pass_count,
            fail_count=fail_count,
            cond_count=cond_count,
            na_count=na_count,
            stale_count=stale_count,
            orphaned_count=orphaned_count,
            aggregate_verdict=agg_verdict,
        )

    # ── Response shaping (computes effective_verdict, stale, orphaned) ───────

    @staticmethod
    def to_response(
        doc: dict,
        *,
        stale:      bool = False,
        stale_diff: Optional[List[StaleFieldDiff]] = None,
        orphaned:   bool = False,
    ) -> VerificationResultResponse:
        """
        Convert a stored result + computed staleness/orphan into the API
        response shape. effective_verdict picks the reviewer override if
        present, else the LLM verdict.

        References are defensively coerced again here even though they
        SHOULD already be valid (sanitised in upsert_result). This protects
        legacy documents written before sanitisation existed — any
        uncoercible reference is silently dropped instead of crashing
        the whole response.
        """
        d = dict(doc)
        d["id"] = str(d.pop("_id"))

        # content_hash is an internal storage field used by staleness
        # detection — strip it before constructing the API response so
        # it doesn't leak into the wire format. (The response model
        # doesn't define it, so Pydantic would ignore it anyway, but
        # popping it is explicit.)
        d.pop("content_hash", None)

        override = d.get("reviewer_override")
        effective = override["verdict"] if override else d.get("verdict")

        # Convert references dicts to EntityReference instances. Skip any
        # that have an uncoercible entity_type. Without this guard, one
        # bad LLM reference in one row poisons the entire GET response.
        refs: List[EntityReference] = []
        for r in (d.get("references") or []):
            if not isinstance(r, dict):
                continue
            raw_type = r.get("entity_type") if "entity_type" in r else r.get("entityType")
            coerced  = _coerce_entity_type(raw_type)
            if coerced is None:
                # Skip — better than 500-ing the whole response
                continue
            entity_id = r.get("entity_id") if "entity_id" in r else r.get("entityId")
            refs.append(EntityReference(
                entity_type=coerced,
                entity_id=str(entity_id or ""),
            ))
        d["references"] = refs

        # Reviewer override → Pydantic instance if present
        if override:
            d["reviewer_override"] = ReviewerOverride(
                verdict=override["verdict"],
                rationale=override["rationale"],
                overridden_by=override.get("overridden_by", override.get("overriddenBy", "")),
                overridden_at=override.get("overridden_at", override.get("overriddenAt")),
            )

        # Computed fields
        d["stale"]             = stale
        d["stale_diff"]        = stale_diff or []
        d["orphaned"]          = orphaned
        d["effective_verdict"] = effective

        return VerificationResultResponse(**d)