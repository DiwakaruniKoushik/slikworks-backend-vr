"""
Dependency Injection for the Verification Review Backend.

Mirrors the HARA backend's auth pattern verbatim (Supabase JWT verification
+ MongoDB user resolution) and adds project-level role checks that gate
every verification route appropriately:

  - require_member            → any accepted project member (admin/editor/reviewer)
                                Used for GET routes (read-only access).
  - require_reviewer_or_admin → reviewer or admin only.
                                Used for POST/PATCH/DELETE (write access).

Editors thus get read-only access to verification reviews — they can see
what reviewers flagged so they know what to fix in the underlying HARA —
but cannot mutate the verification doc.
"""

from motor.motor_asyncio import AsyncIOMotorDatabase
from fastapi import Depends, Header, HTTPException, Path
from datetime import datetime
from bson import ObjectId
import logging

from app.db import get_database
from app.config import settings

logger = logging.getLogger(__name__)


# ============================================================================
# DATABASE DEPENDENCY
# ============================================================================

async def get_db() -> AsyncIOMotorDatabase:
    """Get database connection."""
    return await get_database()


# ============================================================================
# SUPABASE AUTHENTICATION (mirrored from HARA backend)
# ============================================================================

async def verify_supabase_token(
    authorization: str = Header(None),
) -> dict:
    """
    Verify Supabase JWT token using the Supabase Python SDK.

    Returns:
        dict: {"id": "<supabase_user_id>", "email": "user@example.com"}

    Raises:
        HTTPException 401 if the token is invalid, expired, or missing.
    """
    if not authorization:
        raise HTTPException(status_code=401, detail="Authorization header missing")

    try:
        scheme, token = authorization.split()
        if scheme.lower() != "bearer":
            raise HTTPException(status_code=401, detail="Invalid auth scheme")
    except ValueError:
        raise HTTPException(status_code=401, detail="Invalid auth header")

    try:
        from supabase import create_client, Client

        supabase: Client = create_client(
            settings.SUPABASE_URL,
            settings.SUPABASE_ANON_KEY,
        )

        response = supabase.auth.get_user(token)

        if not response or not response.user:
            raise HTTPException(status_code=401, detail="Invalid or expired token")

        return {
            "id":    response.user.id,
            "email": response.user.email,
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=401, detail=f"Token verification failed: {str(e)}")


async def get_mongo_user_id(
    user: dict = Depends(verify_supabase_token),
) -> str:
    """
    Resolve a Supabase user to a MongoDB user document, creating or
    migrating the record if needed. Shares the same `users` collection
    with the HARA / FMEA / FMEDA backends.

    Returns:
        str: MongoDB ObjectId of the user, as a string.
    """
    supabase_user_id = user["id"]
    email            = user["email"]

    db = await get_database()

    mongo_user = await db.users.find_one({"supabaseId": supabase_user_id})
    if mongo_user:
        return str(mongo_user["_id"])

    # Migration path for legacy users that pre-date Supabase
    old_user = await db.users.find_one({
        "email":      email,
        "supabaseId": {"$exists": False},
    })
    if old_user:
        await db.users.update_one(
            {"_id": old_user["_id"]},
            {"$set": {
                "supabaseId":  supabase_user_id,
                "migratedAt":  datetime.utcnow(),
            }},
        )
        old_user_id = str(old_user["_id"])
        logger.info(f"[VERIFY] Linked old user {old_user_id} to Supabase {supabase_user_id}")
        return old_user_id

    # Brand-new user (rare — usually created by FMEA backend first)
    new_user = {
        "supabaseId":  supabase_user_id,
        "email":       email,
        "name":        email.split("@")[0],
        "createdAt":   datetime.utcnow(),
        "lastLoginAt": datetime.utcnow(),
    }
    result = await db.users.insert_one(new_user)
    mongo_id = str(result.inserted_id)
    logger.info(f"[VERIFY] Created MongoDB user {mongo_id} for Supabase {supabase_user_id}")
    return mongo_id


# ============================================================================
# PROJECT ROLE CHECKS
# ============================================================================
#
# Two layers of gating, chosen per route:
#
#   require_member            → admin | editor | reviewer (read access)
#   require_reviewer_or_admin → admin | reviewer          (write access)
#
# Both reject:
#   - 400 if project_id is malformed
#   - 404 if the project doesn't exist
#   - 403 if the user is not an accepted member (status must be "accepted")
#
# Project owner is treated as admin regardless of members[] — same convention
# used by the project-level backend.
#
# The members[] shape comes from the project-level backend:
#     projects.<doc>.members[]: {
#         "email":  str,
#         "userId": <Mongo ObjectId or str>,
#         "role":   "admin" | "editor" | "reviewer",
#         "status": "pending" | "accepted" | "rejected",
#         ...
#     }


class ProjectRoleContext(dict):
    """
    Returned by role dependencies. Carries the authenticated user's
    Supabase identity, MongoDB user id, and resolved project role so routes
    don't have to look any of it up again.

    Access pattern in routes:
        ctx = Depends(require_member)               # or require_reviewer_or_admin
        ctx["email"], ctx["mongo_user_id"], ctx["role"], ctx["project_id"]
    """
    pass


async def _resolve_project_role(
    project_id:    str,
    user:          dict,
    mongo_user_id: str,
    db:            AsyncIOMotorDatabase,
) -> str:
    """
    Internal: resolve the user's role on the project, or raise HTTPException.
    Returns one of "admin" | "editor" | "reviewer". Does not enforce role
    restrictions — the caller decides which roles are acceptable.
    """
    try:
        project = await db.projects.find_one({"_id": ObjectId(project_id)})
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid project ID")

    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    members = project.get("members", []) or []

    is_owner = str(project.get("userId", "")) == mongo_user_id

    member_entry = next(
        (m for m in members
         if m.get("userId") == mongo_user_id and m.get("status") == "accepted"),
        None,
    )

    if is_owner:
        return "admin"
    if member_entry is None:
        raise HTTPException(
            status_code=403,
            detail="You are not a member of this project.",
        )

    role = member_entry.get("role")
    if role not in ("admin", "editor", "reviewer"):
        raise HTTPException(
            status_code=403,
            detail="Unknown role on this project.",
        )
    return role


async def require_member(
    project_id: str = Path(..., description="Project ID from the route path"),
    user:       dict = Depends(verify_supabase_token),
    db:         AsyncIOMotorDatabase = Depends(get_db),
) -> ProjectRoleContext:
    """
    Authorize the current user as ANY accepted member of the project
    (admin, editor, or reviewer).

    Used for GET routes — editors get read-only access to verification
    reviews so they can see what reviewers flagged and act on it in the
    underlying HARA.
    """
    mongo_user_id = await get_mongo_user_id(user)
    role = await _resolve_project_role(project_id, user, mongo_user_id, db)

    ctx = ProjectRoleContext()
    ctx["supabase_id"]   = user["id"]
    ctx["email"]         = user["email"]
    ctx["mongo_user_id"] = mongo_user_id
    ctx["role"]          = role
    ctx["project_id"]    = project_id
    return ctx


async def require_reviewer_or_admin(
    project_id: str = Path(..., description="Project ID from the route path"),
    user:       dict = Depends(verify_supabase_token),
    db:         AsyncIOMotorDatabase = Depends(get_db),
) -> ProjectRoleContext:
    """
    Authorize the current user as a reviewer or admin on the given project.
    Editors are rejected (403) — they have read-only access via require_member.

    Used for POST/PATCH/DELETE routes (writes).
    """
    mongo_user_id = await get_mongo_user_id(user)
    role = await _resolve_project_role(project_id, user, mongo_user_id, db)

    if role not in ("reviewer", "admin"):
        raise HTTPException(
            status_code=403,
            detail="This action requires reviewer or admin role.",
        )

    ctx = ProjectRoleContext()
    ctx["supabase_id"]   = user["id"]
    ctx["email"]         = user["email"]
    ctx["mongo_user_id"] = mongo_user_id
    ctx["role"]          = role
    ctx["project_id"]    = project_id
    return ctx