# app/evaluator/verdict_schema.py

"""
JSON Schema for the LLM's verdict response.

Passed to `LLMClient.complete(response_schema=VERDICT_SCHEMA)`. The
concrete client (Anthropic tool_use, OpenAI json_schema) enforces this
shape so the response is always valid JSON matching the schema.

Two shapes exist:
  - VERDICT_SCHEMA        (single verdict — one row per LLM call)
  - BATCH_VERDICT_SCHEMA  (array of verdicts — N rows per LLM call, used
                           by the batched per_row evaluator to amortize
                           fixed prompt overhead across many rows)

Both share the same underlying single-verdict shape. The batch schema
wraps it in an array under `verdicts` and adds a `row_id` field to each
element so the evaluator can match verdicts back to their input rows
regardless of order.
"""

from __future__ import annotations

from typing import Any, Dict


# ── Rationale length cap ─────────────────────────────────────────────────────
#
# Hard ceiling on rationale length. The LLM tends toward 3-paragraph essays
# even when told to be concise, especially for fail/conditional verdicts where
# both "what's missing" and "what to change" need to be stated. 400 chars is
# enough for a tight 2-3 sentence explanation but pushes back on essays.
#
# When the LLM hits the limit the schema validator will reject — we'd rather
# have a retry than a wall of text. In practice, with explicit length guidance
# in the rubric, the LLM stays well under this limit.
_RATIONALE_MAX_CHARS = 400


# ── Reference item schema (shared by single + batch) ─────────────────────────
#
# Extracted to a constant so the single-verdict and batch-verdict schemas
# can never drift on the reference shape.

_REFERENCE_ITEM_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "entityType": {
            "type": "string",
            "enum": [
                # HARA entities
                "hazard",
                "scenario",
                "assessment",
                "safety_goal",
                "vehicle_info",
                # FMEA entities — emitted by FMEA prompt builders only.
                # HARA prompts continue to use the HARA types above.
                "component",
                "failure_mode",
                "effect",
                "cause",
                "detection_control",
                "safety_measure",
                "system_effect",
                "assumption",
                "template",
                # Cross-analysis catch-all
                "whole_document",
            ],
        },
        "entityId": {
            "type": "string",
            "description": (
                "Human-readable ID like 'H001', 'OS1', 'SG-002', "
                "'H001:OS1' for assessments, or 'whole_document'."
            ),
        },
    },
    "required": ["entityType", "entityId"],
    "additionalProperties": False,
}


# ── The single-verdict schema (unchanged from Stage 1) ───────────────────────

VERDICT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "verdict": {
            "type": "string",
            "enum": ["pass", "fail", "conditionally_pass", "n/a"],
            "description": (
                "pass — fully satisfies the question.\n"
                "fail — does not satisfy. Rationale must explain what's missing.\n"
                "conditionally_pass — partially satisfies. Rationale must explain what's borderline.\n"
                "n/a — question is not applicable to this row/analysis."
            ),
        },
        "rationale": {
            "type": "string",
            "minLength": 1,
            "maxLength": _RATIONALE_MAX_CHARS,
            "description": (
                "Concise explanation of the verdict. "
                "PASS: one tight sentence stating that it satisfies the question. "
                "FAIL / CONDITIONALLY_PASS: 2-3 sentences total — what's missing or "
                "borderline, plus what would need to change. "
                "N/A: one sentence stating why the question doesn't apply. "
                "Hard limit: 400 characters. No bullet points, no paragraphs."
            ),
        },
        "references": {
            "type": "array",
            "description": (
                "Analysis entities the rationale cites, for deep-link rendering. "
                "Empty list is acceptable for whole_document verdicts that "
                "don't reference specific rows."
            ),
            "items": _REFERENCE_ITEM_SCHEMA,
        },
    },
    "required": ["verdict", "rationale", "references"],
    "additionalProperties": False,
}


# ── The batched-verdict schema (Stage 2) ─────────────────────────────────────
#
# Response shape when the evaluator sends N rows in one LLM call and asks
# for N verdicts back. Each verdict must carry a `row_id` field matching
# the input row's identifier (detection_control_id for FMEA per_row rows)
# so the caller can associate verdicts with rows without relying on order.
#
# The individual-verdict shape is identical to VERDICT_SCHEMA except for
# the added row_id field. `verdict`, `rationale`, and `references` mean
# exactly what they mean in the single-verdict schema — this is not a
# comparison task, each verdict evaluates one row on its own merits.
#
# `minItems: 1` — an empty batch response is a bug, not a valid outcome.
# The caller only invokes the batch builder for non-empty row batches.

BATCH_VERDICT_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "verdicts": {
            "type": "array",
            "minItems": 1,
            "description": (
                "Array of verdicts, one per row in the batch. Every input "
                "row's identifier MUST appear as row_id in exactly one "
                "verdict. Order is not significant — the caller matches "
                "by row_id, not by position."
            ),
            "items": {
                "type": "object",
                "properties": {
                    "row_id": {
                        "type": "string",
                        "minLength": 1,
                        "description": (
                            "The input row's identifier "
                            "(detection_control_id for FMEA per_row). "
                            "Copy verbatim from the row block in the prompt."
                        ),
                    },
                    "verdict": {
                        "type": "string",
                        "enum": ["pass", "fail", "conditionally_pass", "n/a"],
                    },
                    "rationale": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": _RATIONALE_MAX_CHARS,
                        "description": (
                            "Row-specific rationale, same length/style rules "
                            "as the single-verdict schema. Hard limit: 400 chars."
                        ),
                    },
                    "references": {
                        "type": "array",
                        "description": (
                            "Row-specific entity references for deep-linking. "
                            "Empty list is acceptable when the verdict doesn't "
                            "cite a specific entity beyond the row itself."
                        ),
                        "items": _REFERENCE_ITEM_SCHEMA,
                    },
                },
                "required": ["row_id", "verdict", "rationale", "references"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["verdicts"],
    "additionalProperties": False,
}


# ── Shared verdict rubric (single-verdict path) ──────────────────────────────

VERDICT_RUBRIC = """\
Verdict rubric:

- "pass": The question is fully satisfied. Rationale = ONE tight sentence
  confirming the satisfaction. Do not enumerate every field that matches —
  state the conclusion. Example: "All three classification parameters
  present and consistent with the assigned ASIL." NOT "Severity is S2 which
  is appropriate for the collision type described in the rationale, and
  exposure is E3 which the user provided correctly, and controllability is..."

- "fail": The question is NOT satisfied. Rationale = 2-3 sentences total:
  one stating what is missing or wrong, one stating what the reviewer needs
  to change. Get to the point — no preamble like "Upon reviewing the data..."
  Example: "Severity is missing for H001:OS-002. Reviewer must assign one of
  S0-S3 per ISO 26262-3 Table 1, considering crash type and likely delta-v."
  NOT a multi-paragraph essay restating the ISO clause.

- "conditionally_pass": Partially satisfied — defensible but borderline.
  Rationale = 2-3 sentences total: one stating what's borderline, one
  stating what would tighten it to a clean pass. Same tone as fail.

- "n/a": The question is genuinely not applicable to this row or analysis
  (e.g. a safety-goal-scope question on a HARA with no safety goals).
  Rationale = ONE sentence explaining why it doesn't apply.

LENGTH CAP: rationale must be under 400 characters. Be concise. The reviewer
needs an actionable answer, not an essay. No bullet points, no headings,
no multi-paragraph explanations.

For "fail" and "conditionally_pass", include the most relevant analysis
entities you reference in the `references` array so the reviewer can
deep-link to them.
"""


# ── Batched-verdict rubric (Stage 2 batched path) ────────────────────────────
#
# Same content rules as VERDICT_RUBRIC. Adds the mandatory row_id contract
# and the ordering-doesn't-matter clarification, so the LLM emits a valid
# batched response even without needing to re-derive those rules from the
# schema alone.

BATCH_VERDICT_RUBRIC = """\
Batched verdict rubric:

You are evaluating multiple rows in one call. Return one verdict per row,
using the SAME rules as single-row evaluation for verdict / rationale /
references. Rows are INDEPENDENT — do not compare rows against each other,
and do not let one row's content influence another row's verdict.

ROW MATCHING — CRITICAL:
Each verdict MUST include a "row_id" field carrying the detection_control_id
of the row it evaluates. Copy the value verbatim from the row block in the
prompt. The caller matches verdicts to rows by row_id, not by position, so
you may emit verdicts in any order. Every row in the prompt must receive
exactly one verdict — no skipping, no duplicates.

PER-VERDICT CONTENT RULES (identical to single-row):

- "pass": The question is fully satisfied for this row. Rationale = ONE
  tight sentence confirming the satisfaction. State the conclusion, don't
  enumerate every field.

- "fail": The question is NOT satisfied for this row. Rationale = 2-3
  sentences total: what is missing/wrong on this row, plus what the
  reviewer needs to change. Get to the point.

- "conditionally_pass": Partially satisfied on this row — defensible but
  borderline. Rationale = 2-3 sentences total: what's borderline, what
  would tighten it to a clean pass.

- "n/a": Question is not applicable to this row. Rationale = ONE sentence
  explaining why.

LENGTH CAP per rationale: under 400 characters. Rationales must be
row-specific — do not reuse the same rationale text across multiple rows.
If two rows genuinely deserve the same verdict for the same reason, still
write each rationale with the row's own specifics (component name, row
number, etc.) so the reviewer sees which row the finding refers to.

For "fail" and "conditionally_pass" verdicts, include this row's most
relevant entities in the `references` array so the reviewer can deep-link.
"""