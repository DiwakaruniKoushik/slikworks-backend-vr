# app/utils/webhook_helper.py

"""
Webhook helper for triggering real-time WebSocket broadcasts via the
project-level (collaboration) backend.

Mirrors the HARA backend's `trigger_hara_update_webhook` pattern: POSTs
a payload to the collaboration backend, which then broadcasts a
`verification_review:updated` event to every WebSocket client in the
project's room.

Strict design rules:
- Never raise. Webhook failures are non-fatal. The mutation already
  succeeded by the time we POST; failing to notify other clients is
  a degraded but acceptable state.
- Bounded timeout (5 seconds). The route handler waits for this; we
  don't want a slow collaboration backend to pile up requests.
- No-op gracefully when COLLABORATION_BACKEND_URL is unset (local dev,
  test environments where the collaboration backend isn't running).
"""

import logging
from typing import Any, Dict, Literal, Optional

import httpx

from app.config import settings


logger = logging.getLogger(__name__)


# UpdateType taxonomy — must match what the project-level backend's
# VerificationReviewUpdatedWebhook accepts.
UpdateType = Literal[
    "started",            # review transitioned configuring → in_progress + job queued
    "completed",          # review marked completed
    "uncompleted",        # review reopened (completed → in_progress)
    "rename",             # review renamed
    "question_added",     # custom question added
    "question_updated",   # custom question text/scope changed
    "question_deleted",   # custom question removed
    "question_regenerated",  # one question's rows re-evaluated (job finished)
    "row_regenerated",    # one row re-evaluated (synchronous)
    "override_applied",   # reviewer override set on a row
    "override_cleared",   # reviewer override removed from a row
    "job_progress",       # background job updated progress (running / completed / failed)
    "general",            # catch-all for anything not listed above
]


async def trigger_verification_review_update_webhook(
    *,
    project_id:  str,
    review_id:   str,
    user_email:  str,
    update_type: UpdateType,
    metadata:    Optional[Dict[str, Any]] = None,
) -> None:
    """
    Notify the collaboration backend that a verification review has changed.
    The collaboration backend broadcasts the event to all WebSocket clients
    in the project's room.

    Args:
        project_id:  Mongo ObjectId (as string) of the project this review belongs to
        review_id:   Mongo ObjectId (as string) of the verification review that changed
        user_email:  Email of the user who triggered the change (so other clients
                     can show "Bob updated the review" toasts if they want)
        update_type: One of the UpdateType literals above
        metadata:    Optional extra fields (questionId, rowKey, jobId, etc.)
                     that the frontend handler may use for filtering.
                     Flattened into the broadcast payload at the top level.

    Returns nothing. Never raises — webhook failures are logged but do not
    propagate to the caller.
    """
    logger.debug(
        "Trigger verification review webhook: project=%s review=%s type=%s user=%s",
        project_id, review_id, update_type, user_email,
    )

    base_url = getattr(settings, "COLLABORATION_BACKEND_URL", None)
    if not base_url:
        logger.warning(
            "COLLABORATION_BACKEND_URL not configured — skipping webhook "
            "(project=%s review=%s type=%s)",
            project_id, review_id, update_type,
        )
        return

    webhook_url = f"{base_url.rstrip('/')}/api/v1/webhooks/verification-review-updated"

    payload: Dict[str, Any] = {
        "projectId":  project_id,
        "reviewId":   review_id,
        "updatedBy":  user_email,
        "updateType": update_type,
    }
    if metadata:
        for key, value in metadata.items():
            if value is not None and key not in payload:
                payload[key] = value

    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            response = await client.post(webhook_url, json=payload)

        if response.status_code == 200:
            logger.info(
                "Verification review webhook OK: project=%s review=%s type=%s user=%s",
                project_id, review_id, update_type, user_email,
            )
        else:
            logger.warning(
                "Verification review webhook returned %s: %s",
                response.status_code, response.text,
            )

    except httpx.ConnectError as e:
        logger.error("Cannot connect to collaboration backend: %s", e)
    except httpx.TimeoutException:
        logger.error(
            "Verification review webhook timeout for project=%s review=%s",
            project_id, review_id,
        )
    except Exception as e:
        logger.error("Failed to trigger verification review webhook: %s", e)