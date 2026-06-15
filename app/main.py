# app/main.py

"""
FastAPI application entry point for slikworks-verificationreview-backend.

Mounts verification review routes under:
    /api/v1/projects/{project_id}/verification-reviews/...

Every route in that router is gated by `require_reviewer_or_admin` (see
app/deps.py), so editors and non-members cannot read or write verification
data even if they discover the URL.

Reverse proxy notes
-------------------
On Railway (and most managed platforms), the FastAPI app sits behind an
HTTPS-terminating proxy. The app receives plain HTTP requests, but the
real client URL uses HTTPS. Without telling Starlette this, the trailing-
slash redirect built into FastAPI rewrites:

    POST https://.../verification-reviews/  →  Location: http://.../verification-reviews

The browser then refuses the HTTPS → HTTP downgrade and silently drops
the request. The frontend appears to hang.

The ProxyHeadersMiddleware below reads `X-Forwarded-Proto: https` (set by
Railway's edge) and updates the request's scheme so all redirects use
`https://`. Same pattern is recommended by Uvicorn's --proxy-headers flag,
but doing it as middleware works regardless of how Uvicorn is started.
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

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

# ── Middleware (order matters — last added runs first per request) ──────────
#
# 1. ProxyHeadersMiddleware (innermost — runs first to fix the scheme)
#    trusts X-Forwarded-Proto from Railway's edge, so request.url is https://
#    by the time CORS sees it. Without this, redirects use http:// and the
#    browser refuses HTTPS → HTTP downgrade.
#
# 2. CORSMiddleware (outermost — adds headers to the final response)
#    handles preflight OPTIONS requests and adds access-control-* headers.
#
# `trusted_hosts="*"` is fine here because Railway always terminates TLS
# and our service is only reachable through Railway's edge — we never
# accept direct connections from arbitrary hosts.

app.add_middleware(
    ProxyHeadersMiddleware,
    trusted_hosts="*",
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