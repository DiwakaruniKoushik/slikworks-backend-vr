"""
Configuration for slikworks-verificationreview-backend.

Strict rules:
- NO hardcoded secrets, URLs, keys, or environment-specific values.
- Every secret is loaded from env vars with NO fallback.
- Startup-time validation: if any required env var is missing the app
  refuses to start and prints a clear list of what's missing.
- Non-secret defaults (e.g. LLM_MODEL) are allowed since they aren't
  credentials.
"""

# IMPORTANT — load .env BEFORE any os.getenv() call below.
# Railway / production sets env vars directly and load_dotenv is a no-op.
from dotenv import load_dotenv
load_dotenv()

import os
import sys
from typing import List, Optional
from pydantic_settings import BaseSettings


# ── Required env var names ────────────────────────────────────────────────────
# If any of these are missing at startup, the app refuses to start.

_REQUIRED_ENV_VARS = [
    "MONGODB_URL",
    "DATABASE_NAME",
    "SUPABASE_URL",
    "SUPABASE_ANON_KEY",
    "PORT",
]


def _check_required_env_vars() -> None:
    """Fail fast if any required env var is missing."""
    missing = [name for name in _REQUIRED_ENV_VARS if not os.getenv(name)]
    if missing:
        print("=" * 70, file=sys.stderr)
        print("FATAL: Missing required environment variables:", file=sys.stderr)
        for name in missing:
            print(f"  - {name}", file=sys.stderr)
        print("", file=sys.stderr)
        print("Set these in your .env file (local) or Railway env vars (deployed).", file=sys.stderr)
        print("See .env.example for the full list of variables.", file=sys.stderr)
        print("=" * 70, file=sys.stderr)
        sys.exit(1)


# Run the check before instantiating Settings, so failures are immediate
# and clear rather than buried inside Pydantic validation errors.
_check_required_env_vars()


class Settings(BaseSettings):
    """
    All environment-aware config. Secrets and URLs come from env vars only.

    Required env vars (validated above):
        MONGODB_URL, DATABASE_NAME, SUPABASE_URL, SUPABASE_ANON_KEY, PORT

    Optional env vars:
        ENVIRONMENT                local | preview | production (default: local)
        RAILWAY_ENVIRONMENT        set automatically by Railway
        ALLOWED_ORIGINS            comma-separated list of CORS origins
        ANTHROPIC_API_KEY          only needed when LLM features are wired up
        LLM_MODEL                  defaults to claude-sonnet-4-20250514
        INTERNAL_SECRET            shared secret for backend-to-backend calls
        COLLABORATION_BACKEND_URL  URL of the project-level backend, used to
                                   trigger WebSocket broadcasts for realtime
                                   verification updates. When unset, webhooks
                                   are skipped (frontend won't receive realtime
                                   updates but the feature still works).
    """

    # ── Environment detection ─────────────────────────────────────────────────
    ENVIRONMENT:         str = os.getenv("ENVIRONMENT", "local")
    RAILWAY_ENVIRONMENT: str = os.getenv("RAILWAY_ENVIRONMENT", "")

    # ── MongoDB ───────────────────────────────────────────────────────────────
    MONGODB_URL:   str = os.getenv("MONGODB_URL")
    DATABASE_NAME: str = os.getenv("DATABASE_NAME")

    # ── Supabase auth ─────────────────────────────────────────────────────────
    SUPABASE_URL:      str             = os.getenv("SUPABASE_URL")
    SUPABASE_ANON_KEY: str             = os.getenv("SUPABASE_ANON_KEY")
    SUPABASE_JWT_SECRET: Optional[str] = os.getenv("SUPABASE_JWT_SECRET")

    # ── API ───────────────────────────────────────────────────────────────────
    API_V1_PREFIX: str = "/api/v1"
    SERVICE_PORT:  int = int(os.getenv("PORT"))

    # ── CORS ──────────────────────────────────────────────────────────────────
    # All origins come from ALLOWED_ORIGINS env var (comma-separated).
    # No baked-in defaults — set them per environment in Railway / .env.
    @property
    def allowed_origins(self) -> List[str]:
        raw = os.getenv("ALLOWED_ORIGINS", "")
        if not raw.strip():
            return []
        return [o.strip() for o in raw.split(",") if o.strip()]

    ALLOWED_ORIGINS: str = ""

    # ── LLM (deferred — wire up later) ────────────────────────────────────────
    ANTHROPIC_API_KEY: Optional[str] = os.getenv("ANTHROPIC_API_KEY")
    LLM_MODEL:         str           = os.getenv("LLM_MODEL", "claude-sonnet-4-20250514")

    # ── Backend-to-backend auth (for future internal calls) ───────────────────
    INTERNAL_SECRET: Optional[str] = os.getenv("INTERNAL_SECRET")

    # ── Collaboration backend (for triggering realtime WebSocket broadcasts) ──
    # URL of the project-level backend. When verification mutations happen, we
    # POST to {COLLABORATION_BACKEND_URL}/api/v1/webhooks/verification-review-updated
    # and the project-level backend fans the event out to all WebSocket clients
    # in the affected project's room. When unset, webhook calls are skipped
    # silently — the verification feature works, but other browser sessions
    # won't see changes in realtime until they refresh.
    COLLABORATION_BACKEND_URL: Optional[str] = os.getenv("COLLABORATION_BACKEND_URL")

    class Config:
        env_file       = ".env"
        case_sensitive = True
        extra          = "allow"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.ALLOWED_ORIGINS = self.allowed_origins

        env = self.RAILWAY_ENVIRONMENT or self.ENVIRONMENT
        print("Verification Review Backend Configuration:")
        print(f"   Environment:        {env}")
        print(f"   MongoDB URI:        {self._mask_uri(self.MONGODB_URL)}")
        print(f"   Database:           {self.DATABASE_NAME}")
        print(f"   Service Port:       {self.SERVICE_PORT}")
        print(f"   CORS Origins:       {len(self.ALLOWED_ORIGINS)} configured")
        print(f"   Supabase URL:       {self.SUPABASE_URL}")
        print(f"   Anthropic Key:      {'set' if self.ANTHROPIC_API_KEY else 'not set (LLM disabled)'}")
        print(f"   Internal Secret:    {'set' if self.INTERNAL_SECRET else 'not set'}")
        print(f"   Collab Backend:     {self.COLLABORATION_BACKEND_URL or 'not set (realtime disabled)'}")

    @staticmethod
    def _mask_uri(uri: str) -> str:
        if "mongodb://" not in uri and "mongodb+srv://" not in uri:
            return uri
        parts = uri.split("@")
        if len(parts) > 1:
            scheme = "mongodb+srv" if uri.startswith("mongodb+srv") else "mongodb"
            return f"{scheme}://***@{parts[1]}"
        return uri


settings = Settings()