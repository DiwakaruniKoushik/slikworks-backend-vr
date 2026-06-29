# app/evaluator/verdict_schema.py

"""
JSON Schema for the LLM's verdict response.

Passed to `LLMClient.complete(response_schema=VERDICT_SCHEMA)`. The
concrete client (Anthropic tool_use, OpenAI json_schema) enforces this
shape so the response is always valid JSON matching the schema.

This is the canonical shape — every prompt builder across every scope
asks for the same response shape. That keeps the evaluator orchestrator
and the UI rendering uniform.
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


# ── The verdict schema ────────────────────────────────────────────────────────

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
            "items": {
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
            },
        },
    },
    "required": ["verdict", "rationale", "references"],
    "additionalProperties": False,
}


# ── Shared verdict rubric (included in every prompt) ──────────────────────────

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