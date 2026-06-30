# scripts/backfill_staleness_flags.py

"""
Backfill staleness flags + denormalized analysis pointers on all
verification result documents.

What this script does
---------------------
For every doc in `verification_question_results`:

  1. If the doc is missing `analysis_type` / `analysis_id`, look them up
     via review_id → verification_reviews → analysisType/analysisId, and
     write them onto the result doc.

  2. Group results by (analysis_type, analysis_id). For each group:
       - Instantiate the right data loader (FMEA or HARA).
       - Call VerificationResultService.recompute_for_analysis() which
         builds the lookup, diffs each row, and bulk-writes flags.

Run order
---------
Run this ONCE after deploying the Option C backend changes. Until it
finishes, existing result docs return `stale=False`, `orphaned=False`
on GET (Pydantic defaults). The backfill brings them to accurate state.

Usage
-----
    python scripts/backfill_staleness_flags.py \
        --uri "mongodb+srv://..." \
        --db fmea_db \
        --dry-run

    # When happy:
    python scripts/backfill_staleness_flags.py \
        --uri "mongodb+srv://..." \
        --db fmea_db \
        --yes

Falls back to MONGODB_URI / MONGODB_DATABASE env vars when --uri / --db
are absent.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
from typing import Dict, List, Tuple

from bson import ObjectId
from motor.motor_asyncio import AsyncIOMotorClient
from pymongo import UpdateOne


LOG = logging.getLogger("backfill_staleness_flags")


# ── CLI ──────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Backfill staleness flags + analysis pointers on verification results.",
    )
    p.add_argument("--uri",        default=None, help="MongoDB connection URI (or set MONGODB_URI env var)")
    p.add_argument("--db",         default=None, help="Database name (or set MONGODB_DATABASE env var)")
    p.add_argument("--collection", default="verification_question_results", help="Results collection name")
    p.add_argument("--reviews-collection", default="verification_reviews", help="Reviews collection name")
    p.add_argument("--dry-run",    action="store_true", help="Compute but don't write")
    p.add_argument("--yes",        action="store_true", help="Skip interactive confirmation")
    p.add_argument("--verbose",    action="store_true", help="DEBUG-level logging")
    return p.parse_args()


def _mask_uri(uri: str) -> str:
    """Mask credentials in a Mongo URI for safe logging."""
    if not uri or "@" not in uri:
        return uri
    head, tail = uri.rsplit("@", 1)
    if "://" not in head:
        return uri
    scheme, _ = head.split("://", 1)
    return f"{scheme}://***:***@{tail}"


# ── Step 1: backfill analysis_type / analysis_id from review docs ────────────

async def _backfill_analysis_pointers(
    db,
    results_coll_name: str,
    reviews_coll_name: str,
    dry_run: bool,
) -> int:
    """Returns the number of result docs that got analysis_type/id written."""
    results_col = db[results_coll_name]
    reviews_col = db[reviews_coll_name]

    # Find docs missing the pointer fields.
    query = {
        "$or": [
            {"analysis_type": {"$exists": False}},
            {"analysis_type": None},
            {"analysis_id":   {"$exists": False}},
            {"analysis_id":   None},
        ],
    }
    cursor = results_col.find(query, {"_id": 1, "review_id": 1})
    docs   = await cursor.to_list(length=None)

    if not docs:
        LOG.info("All result docs already have analysis_type/analysis_id. Skipping step 1.")
        return 0

    LOG.info("Found %d result docs missing analysis pointers.", len(docs))

    # Build a review_id → (analysis_type, analysis_id) map. Reviews store
    # the camelCase aliases (analysisType/analysisId) per the verification
    # review model — try both spellings to be safe.
    review_ids = list({d["review_id"] for d in docs if d.get("review_id")})
    review_object_ids = []
    for rid in review_ids:
        if ObjectId.is_valid(rid):
            review_object_ids.append(ObjectId(rid))

    review_map: Dict[str, Tuple[str, str]] = {}
    if review_object_ids:
        rcursor = reviews_col.find(
            {"_id": {"$in": review_object_ids}},
            {"_id": 1, "analysis_type": 1, "analysis_id": 1,
                       "analysisType":  1, "analysisId":  1},
        )
        async for r in rcursor:
            rid = str(r["_id"])
            atype = r.get("analysis_type") or r.get("analysisType")
            aid   = r.get("analysis_id")   or r.get("analysisId")
            if atype and aid:
                review_map[rid] = (atype, str(aid))

    # Group result docs by (analysis_type, analysis_id) for bulk writes.
    ops: List[UpdateOne] = []
    written = 0
    skipped = 0
    for d in docs:
        rid = d.get("review_id")
        mapping = review_map.get(rid) if rid else None
        if not mapping:
            skipped += 1
            continue
        atype, aid = mapping
        ops.append(UpdateOne(
            {"_id": d["_id"]},
            {"$set": {"analysis_type": atype, "analysis_id": aid}},
        ))
        written += 1

    if skipped:
        LOG.warning(
            "Skipped %d result docs because their review_id couldn't be "
            "resolved to (analysis_type, analysis_id). These docs will not "
            "be reachable by recompute. Check for deleted reviews.",
            skipped,
        )

    if dry_run:
        LOG.info("[dry-run] Would write analysis pointers on %d docs.", written)
        return written

    # Execute in batches of 500.
    BATCH = 500
    for i in range(0, len(ops), BATCH):
        batch = ops[i:i + BATCH]
        if not batch:
            continue
        await results_col.bulk_write(batch, ordered=False)

    LOG.info("Wrote analysis pointers on %d result docs.", written)
    return written


# ── Step 2: recompute staleness per analysis ─────────────────────────────────

async def _recompute_all_analyses(db, dry_run: bool) -> Dict[str, int]:
    """
    Group results by (analysis_type, analysis_id) and run the bulk recompute
    on each group. Returns totals.
    """
    # Late imports so the script doesn't pull in the FastAPI app on argparse.
    from app.evaluator.service import get_loader_for_analysis
    from app.services.verification_result_service import VerificationResultService

    result_service = VerificationResultService(db)

    pipeline = [
        {"$match": {
            "analysis_type": {"$ne": None},
            "analysis_id":   {"$ne": None},
        }},
        {"$group": {
            "_id": {
                "analysis_type": "$analysis_type",
                "analysis_id":   "$analysis_id",
            },
            "count": {"$sum": 1},
        }},
    ]
    groups = await result_service.col.aggregate(pipeline).to_list(length=None)

    if not groups:
        LOG.info("No result groups found. Nothing to recompute.")
        return {"groups": 0, "total": 0, "stale": 0, "orphaned": 0, "updated": 0}

    LOG.info("Found %d analysis groups to recompute.", len(groups))

    totals = {"groups": 0, "total": 0, "stale": 0, "orphaned": 0, "updated": 0}
    for g in groups:
        atype = g["_id"]["analysis_type"]
        aid   = g["_id"]["analysis_id"]
        count = g["count"]

        try:
            loader = get_loader_for_analysis(atype, db, aid)
        except ValueError as e:
            LOG.warning("Skipping unknown analysis_type=%s: %s", atype, e)
            continue

        if dry_run:
            LOG.info(
                "[dry-run] Would recompute analysis_type=%s analysis_id=%s (%d results)",
                atype, aid, count,
            )
            totals["groups"] += 1
            totals["total"]  += count
            continue

        try:
            res = await result_service.recompute_for_analysis(
                analysis_type=atype,
                analysis_id=aid,
                loader=loader,
            )
        except Exception:
            LOG.exception(
                "Recompute failed for analysis_type=%s analysis_id=%s",
                atype, aid,
            )
            continue

        totals["groups"]   += 1
        totals["total"]    += res["total"]
        totals["stale"]    += res["stale"]
        totals["orphaned"] += res["orphaned"]
        totals["updated"]  += res["updated"]

    return totals


# ── Main ─────────────────────────────────────────────────────────────────────

async def _main(args: argparse.Namespace) -> int:
    uri = args.uri or os.environ.get("MONGODB_URI")
    db_name = args.db or os.environ.get("MONGODB_DATABASE")

    if not uri:
        LOG.error("--uri or MONGODB_URI must be set")
        return 2
    if not db_name:
        LOG.error("--db or MONGODB_DATABASE must be set")
        return 2

    LOG.info("Connecting to %s", _mask_uri(uri))
    LOG.info("Database: %s", db_name)
    LOG.info("Results collection: %s", args.collection)
    LOG.info("Reviews collection: %s", args.reviews_collection)
    LOG.info("Dry-run: %s", args.dry_run)

    if not args.dry_run and not args.yes:
        try:
            confirm = input("This will WRITE to the database. Continue? (yes/N): ").strip().lower()
        except EOFError:
            confirm = ""
        if confirm != "yes":
            LOG.info("Aborted by user.")
            return 1

    client = AsyncIOMotorClient(uri)
    try:
        db = client[db_name]

        LOG.info("Step 1: backfilling analysis_type / analysis_id on result docs")
        written = await _backfill_analysis_pointers(
            db, args.collection, args.reviews_collection, args.dry_run,
        )
        LOG.info("Step 1 done — pointers written on %d docs.", written)

        LOG.info("Step 2: recomputing staleness per analysis")
        totals = await _recompute_all_analyses(db, args.dry_run)
        LOG.info(
            "Step 2 done — groups=%d total=%d stale=%d orphaned=%d updated=%d",
            totals["groups"], totals["total"], totals["stale"],
            totals["orphaned"], totals["updated"],
        )

        return 0
    finally:
        client.close()


def main() -> int:
    args = _parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
    )
    return asyncio.run(_main(args))


if __name__ == "__main__":
    sys.exit(main())