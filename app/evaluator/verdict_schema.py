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
                "n/a — question is not applicable to this row/HARA."
            ),
        },
        "rationale": {
            "type": "string",
            "minLength": 1,
            "description": (
                "Explanation of the verdict. One sentence for pass. "
                "Detailed paragraph for fail/conditional describing what's "
                "missing or borderline and what would need to change."
            ),
        },
        "references": {
            "type": "array",
            "description": (
                "HARA entities the rationale cites, for deep-link rendering. "
                "Empty list is acceptable for whole_document verdicts that "
                "don't reference specific rows."
            ),
            "items": {
                "type": "object",
                "properties": {
                    "entityType": {
                        "type": "string",
                        "enum": [
                            "hazard",
                            "scenario",
                            "assessment",
                            "safety_goal",
                            "vehicle_info",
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
- "pass": The question is fully satisfied. Provide ONE concise sentence as rationale.
- "fail": The question is NOT satisfied. Provide a detailed paragraph explaining:
    (a) what specifically is missing or incorrect,
    (b) what the reviewer would need to change for this to pass.
- "conditionally_pass": Partially satisfied — defensible but borderline.
  Provide a detailed paragraph explaining what's borderline and what
  improvement would make it a clean pass.
- "n/a": The question is genuinely not applicable to this row or HARA
  (e.g. a safety-goal-scope question on a HARA with no safety goals).
  Briefly explain why it doesn't apply.

For "fail" and "conditionally_pass", include the most relevant HARA
entities you reference in the `references` array so the reviewer can
deep-link to them.
"""