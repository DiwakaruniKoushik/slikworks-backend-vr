# app/evaluator/content_hash.py

"""
Content-hash computation for whole_document staleness detection.

The principle: a row's staleness should fire when the *content the LLM
saw* changes — not when an unrelated timestamp or audit field gets
bumped. Per-entity snapshots already enforce this by projecting only
LLM-visible fields. For whole_document we use a hash of the same.

Why a hash and not field-by-field comparison:
    - The whole_document payload is large and nested (4 lists + vehicle
      info + assumptions + counts). Field-by-field would produce dozens
      of diff entries that don't help the reviewer.
    - The reviewer's question for whole_document is binary: "is what
      the LLM saw still current?" A single hash answers exactly that.
    - Per-scope rows cover field-level diffs at their own granularity.

Hashing rules:
    - Canonical JSON: sort_keys=True, separators=(",", ":")
    - Exclude timestamp & audit fields (see _STRIP_KEYS below) — these
      vary independently of LLM-visible content (HARA updated_at bumps
      on autosave, status change, banner dismissal, etc.)
    - Hash only the LLM-visible payload, not the wire envelope

Determinism: the same row contents produce the same digest across runs
and machines. ObjectIds and datetimes (which can appear inside nested
content) are stringified via the json default fallback.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict


# Top-level keys that vary independently of LLM-visible content. These
# get stripped from the row dict before hashing so a routine HARA save
# (which bumps updated_at) doesn't flip the hash.
_STRIP_KEYS = frozenset({
    "row_key_id",
    "hara_updated_at",
    "created_at",
    "updated_at",
    "project_id",
    "created_by",
    "updated_by",
    "snapshot",          # per-entity snapshot; not used for whole_document
    "content_hash",      # don't hash the hash field itself
})


def compute_whole_document_content_hash(row: Dict[str, Any]) -> str:
    """
    Compute the canonical content hash for a whole_document row.

    Returns a hex SHA-256 digest of the LLM-visible payload, with
    timestamp and audit fields stripped. Deterministic — the same row
    contents produce the same digest across runs and machines.
    """
    payload = {k: v for k, v in row.items() if k not in _STRIP_KEYS}
    canonical = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        default=_json_fallback,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _json_fallback(o: Any) -> Any:
    """
    Handle types json.dumps doesn't natively support. Stringify ObjectId,
    datetime, and anything else opaque — str() output is stable for these
    types given the same underlying value, so the hash stays deterministic.

    We intentionally don't try to be clever (e.g. converting datetimes to
    ISO strings) because the strip set already removes the timestamp
    fields that matter; anything else that survives to here is content,
    and a stable str() is fine.
    """
    return str(o)