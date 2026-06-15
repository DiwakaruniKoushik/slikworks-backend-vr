# app/main.py

"""
FastAPI application entry point for slikworks-verificationreview-backend.

Mounts verification review routes under:
    /api/v1/projects/{project_id}/verification-reviews/...

Every route in that router is gated by `require_reviewer_or_admin` (see
app/deps.py), so editors and non-members cannot read or write verification
data even if they discover the URL.
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import settings
from app.db import connect_to_mongo, close_mongo_connection, get_database
from app.services.verification_review_service import VerificationReviewService
from app.services.verification_result_service import VerificationResultService
from app.services.verification_job_service import VerificationJobService
from app.api.v1 import verification_review


@asynccontextmanager
async def lifespan(app: FastAPI):
    # ── Startup ───────────────────────────────────────────────────────────────
    await connect_to_mongo()

    # Ensure indexes on all verification collections
    db = await get_database()
    await VerificationReviewService(db).ensure_indexes()
    await VerificationResultService(db).ensure_indexes()
    await VerificationJobService(db).ensure_indexes()

    yield

    # ── Shutdown ──────────────────────────────────────────────────────────────
    await close_mongo_connection()


app = FastAPI(
    title="SlikWorks Verification Review Backend",
    description=(
        "Standalone verification review service for ISO 26262, ISO 21448, "
        "ISO 12100 and future standards. Supports HARA today, with FMEA / "
        "STPA / TARA / FTA pluggable via the template registry."
    ),
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# All verification routes live under a project-scoped prefix so the
# `require_reviewer_or_admin` dependency can read `project_id` from the path.
app.include_router(
    verification_review.router,
    prefix="/api/v1/projects/{project_id}/verification-reviews",
    tags=["verification-review"],
)


@app.get("/")
async def root():
    return {"message": "Verification Review Backend is running"}


@app.get("/health")
async def health_check():
    return {"status": "healthy", "service": "verification-review"}