# app/services/verification_result_service.py

"""
VerificationResultService — CRUD on `verification_question_results`.

Option C update
---------------
Three changes from the prior version:

  1. upsert_result now writes `analysis_type` + `analysis_id` (denormalized
     from the review doc) plus `stale=False`, `orphaned=False`,
     `stale_diff=[]` — by construction the snapshot just matched the live
     entity, so the flags are zeroed.

  2. to_response no longer accepts staleness kwargs. It reads `stale`,
     `orphaned`, `stale_diff` off the doc directly (with safe defaults
     so pre-backfill docs don't crash).

  3. New method `recompute_for_analysis(analysis_type, analysis_id, loader)`
     does the bulk recompute when the source analysis changes. Uses
     `bulk_write` with `UpdateOne` in batches of 500.

  Note: imports from app.evaluator.staleness happen INSIDE
  recompute_for_analysis (not at module top) to avoid a circular import.
  app.evaluator.__init__ pulls in app.evaluator.service, which imports
  this module — top-level imports here from app.evaluator close the cycle.

Stage 3 update (question-batching)
----------------------------------
upsert_result now accepts an optional `batch_call_id` — a UUID shared by
every verdict doc produced from the same batched LLM call (row_batch or
multi_question). Single-row calls and deterministic verdicts leave it
None. A sparse index on the field supports post-hoc cost reconstruction
(sum tokens across all docs sharing a batch_call_id to recover the exact
call total, since per-doc tokens are a proportional split).
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Dict, List, Optional

from bson import ObjectId
from fastapi import HTTPException
from motor.motor_asyncio import AsyncIOMotorDatabase
from pymongo import UpdateOne

from app.models.verification_result import (
    EntityReference,
    QuestionAggregate,
    ReviewerOverride,
    StaleFieldDiff,
    VerificationResultResponse,
)


log = logging.getLogger(__name__)

COLLECTION = "verification_question_results"

BULK_WRITE_BATCH_SIZE = 500


_VALID_ENTITY_TYPES = {
    "hazard", "scenario", "assessment",
    "safety_goal", "vehicle_info", "whole_document",
    # FMEA entity types (also valid)
    "component", "failure_mode", "effect", "cause", "detection_control",
}

_ENTITY_TYPE_COERCION: Dict[str, str] = {
    "hazardous_event":    "assessment",
    "hazardous event":    "assessment",
    "risk_assessment":    "assessment",
    "risk assessment":    "assessment",
    "hazards":            "hazard",
    "scenarios":          "scenario",
    "operating_scenario": "scenario",
    "safety_goals":       "safety_goal",
    "safetygoal":         "safety_goal",
    "document":           "whole_document",
}


def _coerce_entity_type(raw: Any) -> Optional[str]:
    if not isinstance(raw, str):
        return None
    s = raw.strip().lower().replace("-", "_")
    if s in _VALID_ENTITY_TYPES:
        return s
    if s in _ENTITY_TYPE_COERCION:
        return _ENTITY_TYPE_COERCION[s]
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

        # Option C: drives the bulk recompute query path. Sparse so that
        # pre-backfill docs (analysis_type unset) don't waste space.
        await self.col.create_index(
            [("analysis_type", 1), ("analysis_id", 1)],
            name="by_analysis",
            sparse=True,
        )

        # Stage 3: batch_call_id lookup for post-hoc cost reconstruction.
        # Sparse so single-row and deterministic docs (batch_call_id=None)
        # don't consume index space — only batched calls carry the field.
        # Query pattern: "for this batched call, give me every verdict it
        # produced" so we can recover the exact per-call tokens (which are
        # persisted as a proportional split across the batch's verdict docs).
        await self.col.create_index(
            "batch_call_id",
            name="by_batch_call_id",
            sparse=True,
        )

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
        # Option C — denormalized analysis pointers
        analysis_type:       Optional[str] = None,
        analysis_id:         Optional[str] = None,
        # Stage 3 — group verdicts persisted from the same batched LLM call
        batch_call_id:       Optional[str] = None,
    ) -> dict:
        """
        Upsert one row result. By construction the snapshot just matched
        the live entity, so we write stale=False, orphaned=False,
        stale_diff=[].

        analysis_type and analysis_id are written alongside so the bulk
        recompute can find all results for an analysis in one indexed
        query. They're Optional to preserve call-site flexibility, but
        the evaluator always provides them.

        batch_call_id is populated ONLY for verdicts produced by a
        batched LLM call (row_batch or multi_question). Single-row LLM
        calls and deterministic verdicts leave it None. All verdict docs
        from the same batched call share the same batch_call_id, which
        lets downstream analysis reconstruct the exact per-call tokens
        by summing tokens across docs with the same batch_call_id — since
        the per-doc tokens on batched calls are a proportional split of
        the LLM-reported call total.
        """
        clean_refs: List[Dict[str, str]] = []
        for r in (references or []):
            if not isinstance(r, dict):
                continue
            raw_type = r.get("entity_type") or r.get("entityType")
            coerced  = _coerce_entity_type(raw_type)
            if coerced is None:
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
            "content_hash":        content_hash,
            "evaluated_at":        now,
            "evaluated_by":        evaluated_by,
            "tokens_in":           tokens_in,
            "tokens_out":          tokens_out,
            "latency_ms":          latency_ms,
            "reviewer_override":   None,
            # Option C — flags zeroed at write time
            "stale":               False,
            "orphaned":            False,
            "stale_diff":          [],
            # Option C — denormalized analysis pointers
            "analysis_type":       analysis_type,
            "analysis_id":         analysis_id,
            # Stage 3 — batch grouping. NULL for single-row calls and for
            # deterministic verdicts (no LLM call involved). Populated for
            # row_batch and multi_question calls so downstream analysis can
            # reconstruct actual per-call cost (each verdict doc carries
            # only a proportional share of the call's tokens; the sum of
            # docs sharing a batch_call_id gives the call total).
            "batch_call_id":       batch_call_id,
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
        cursor = self.col.find({
            "review_id":   review_id,
            "question_id": question_id,
        })
        return await cursor.to_list(length=None)

    async def get_results_for_review(self, review_id: str) -> List[dict]:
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

    # ── Bulk delete ──────────────────────────────────────────────────────────

    async def delete_for_review(self, review_id: str) -> int:
        result = await self.col.delete_many({"review_id": review_id})
        return result.deleted_count

    # ── Option C: bulk staleness recompute ───────────────────────────────────

    async def recompute_for_analysis(
        self,
        *,
        analysis_type: str,
        analysis_id:   str,
        loader:        Any,
    ) -> Dict[str, int]:
        """
        Recompute and persist staleness flags for every result of an
        analysis. Called from:
          - The webhook handler when an FMEA/HARA changes (Session 2)
          - The backfill script (Session 1)

        Loads all matching result docs, builds the lookup ONCE, computes
        flags per row in pure Python (no I/O), bulk-writes in batches.

        Returns:
            { "total": N, "stale": S, "orphaned": O, "updated": U }
        """
        # Late import to break the circular dependency. app.evaluator.staleness
        # lives under app.evaluator, whose __init__.py imports
        # app.evaluator.service, which imports this module at top level. A
        # top-level import here would close the cycle at module load time and
        # fail. recompute_for_analysis is called from cold paths (Session-2
        # webhook handler, Session-1 backfill script) so the deferred import
        # cost is negligible.
        from app.evaluator.staleness import (
            build_lookup_for_analysis,
            compute_staleness_from_lookup,
            derive_needed_scopes,
        )

        # Fetch all results for this analysis. Uses the new by_analysis index.
        cursor = self.col.find({
            "analysis_type": analysis_type,
            "analysis_id":   analysis_id,
        })
        results = await cursor.to_list(length=None)

        if not results:
            return {"total": 0, "stale": 0, "orphaned": 0, "updated": 0}

        # Build the lookup once. Only load the scopes we'll actually consult.
        row_keys      = [r.get("row_key", "") for r in results]
        needed_scopes = derive_needed_scopes(row_keys)
        lookup        = await build_lookup_for_analysis(loader, needed_scopes)

        # Compute flags row-by-row (no I/O) and batch the writes.
        operations: List[UpdateOne] = []
        stale_count    = 0
        orphaned_count = 0

        for doc in results:
            stale, diff, orphaned = compute_staleness_from_lookup(doc, lookup)

            # StaleFieldDiff is a Pydantic model; convert to dict for storage.
            diff_dicts = [d.model_dump(by_alias=False) for d in diff]

            # Skip the write if flags are identical to what's already on disk.
            # Common case post-deploy: nothing changed, no writes happen.
            existing_stale     = bool(doc.get("stale", False))
            existing_orphaned  = bool(doc.get("orphaned", False))
            existing_diff      = doc.get("stale_diff") or []
            if (
                stale == existing_stale
                and orphaned == existing_orphaned
                and _diff_dicts_equal(diff_dicts, existing_diff)
            ):
                if stale:    stale_count    += 1
                if orphaned: orphaned_count += 1
                continue

            operations.append(UpdateOne(
                {"_id": doc["_id"]},
                {"$set": {
                    "stale":      stale,
                    "orphaned":   orphaned,
                    "stale_diff": diff_dicts,
                }},
            ))
            if stale:    stale_count    += 1
            if orphaned: orphaned_count += 1

        # Execute in batches.
        updated = 0
        for i in range(0, len(operations), BULK_WRITE_BATCH_SIZE):
            batch = operations[i:i + BULK_WRITE_BATCH_SIZE]
            if not batch:
                continue
            res = await self.col.bulk_write(batch, ordered=False)
            updated += (res.modified_count or 0)

        log.info(
            "Staleness recompute: analysis_type=%s analysis_id=%s "
            "total=%d stale=%d orphaned=%d updated=%d",
            analysis_type, analysis_id, len(results), stale_count, orphaned_count, updated,
        )

        return {
            "total":    len(results),
            "stale":    stale_count,
            "orphaned": orphaned_count,
            "updated":  updated,
        }

    # ── Aggregate ─────────────────────────────────────────────────────────────

    @staticmethod
    def aggregate_for_question(
        question_id: str,
        results: List[dict],
    ) -> QuestionAggregate:
        """
        Compute aggregate stats for one question from its row results.
        Reads stale/orphaned directly off each doc (set at write time and
        by recompute_for_analysis).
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

    # ── Response shaping ─────────────────────────────────────────────────────

    @staticmethod
    def to_response(doc: dict) -> VerificationResultResponse:
        """
        Convert a stored result into the API response shape.

        Option C: staleness fields (stale, orphaned, stale_diff) come from
        the doc directly. effective_verdict is the only computed-on-read
        value remaining.

        Pre-backfill docs may not have stale/orphaned/stale_diff fields;
        Pydantic defaults handle that gracefully.

        Stage 3 note: batch_call_id is internal storage (used for cost
        reconstruction). NOT surfaced in the API response — the frontend
        doesn't need it. If a debug/observability endpoint ever needs it,
        add a dedicated projection there.
        """
        d = dict(doc)
        d["id"] = str(d.pop("_id"))

        # content_hash is internal storage — strip before response.
        d.pop("content_hash", None)
        # batch_call_id is internal storage — strip before response.
        d.pop("batch_call_id", None)

        override = d.get("reviewer_override")
        effective = override["verdict"] if override else d.get("verdict")

        # Coerce references (defensive — covers pre-sanitization legacy docs).
        refs: List[EntityReference] = []
        for r in (d.get("references") or []):
            if not isinstance(r, dict):
                continue
            raw_type = r.get("entity_type") if "entity_type" in r else r.get("entityType")
            coerced  = _coerce_entity_type(raw_type)
            if coerced is None:
                continue
            entity_id = r.get("entity_id") if "entity_id" in r else r.get("entityId")
            refs.append(EntityReference(
                entity_type=coerced,
                entity_id=str(entity_id or ""),
            ))
        d["references"] = refs

        if override:
            d["reviewer_override"] = ReviewerOverride(
                verdict=override["verdict"],
                rationale=override["rationale"],
                overridden_by=override.get("overridden_by", override.get("overriddenBy", "")),
                overridden_at=override.get("overridden_at", override.get("overriddenAt")),
            )

        # Convert stale_diff list-of-dicts → list of StaleFieldDiff instances.
        # Pre-backfill docs have stale_diff missing; default to [].
        raw_diff = d.get("stale_diff") or []
        diff_models: List[StaleFieldDiff] = []
        for sd in raw_diff:
            if isinstance(sd, dict):
                diff_models.append(StaleFieldDiff(
                    field=sd.get("field", ""),
                    snapshot_value=sd.get("snapshot_value", sd.get("snapshotValue")),
                    current_value=sd.get("current_value",  sd.get("currentValue")),
                ))
        d["stale_diff"] = diff_models

        # stale / orphaned default to False for pre-backfill docs
        d["stale"]    = bool(d.get("stale", False))
        d["orphaned"] = bool(d.get("orphaned", False))

        # effective_verdict is the only computed-on-read survivor
        d["effective_verdict"] = effective

        return VerificationResultResponse(**d)


# ── Helpers ──────────────────────────────────────────────────────────────────

def _diff_dicts_equal(a: List[Dict[str, Any]], b: List[Any]) -> bool:
    """
    Compare two stale_diff lists for equality.
    Tolerates `b` being either list-of-dicts (from Mongo) or list-of-
    StaleFieldDiff (shouldn't happen on read but defensive).
    """
    if len(a) != len(b):
        return False

    def _key(d):
        if isinstance(d, dict):
            return (
                d.get("field"),
                d.get("snapshot_value", d.get("snapshotValue")),
                d.get("current_value",  d.get("currentValue")),
            )
        return (d.field, d.snapshot_value, d.current_value)

    return sorted([_key(x) for x in a]) == sorted([_key(y) for y in b])