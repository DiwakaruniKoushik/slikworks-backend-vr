# app/evaluator/__init__.py

"""
Verification evaluator package.

Public entry points:
    EvaluatorService          — orchestrates evaluation end-to-end
    HaraDataLoader            — fetches HARA entities by scope
    row_key                   — build + parse row keys
    VERDICT_SCHEMA            — JSON Schema for LLM responses
    SYSTEM_PROMPT             — universal system prompt
    BUILDERS                  — per-scope prompt builder dispatch
    compute_staleness         — diff stored snapshot vs live HARA entity
"""

from app.evaluator import row_key
from app.evaluator.data_loaders import HaraDataLoader, HaraNotFoundError
from app.evaluator.prompts import BUILDERS, SYSTEM_PROMPT
from app.evaluator.service import (
    BulkEvaluationResult,
    EvaluatorService,
    QuestionEvaluationResult,
)
from app.evaluator.staleness import compute_staleness
from app.evaluator.verdict_schema import VERDICT_RUBRIC, VERDICT_SCHEMA


__all__ = [
    "EvaluatorService",
    "QuestionEvaluationResult",
    "BulkEvaluationResult",
    "HaraDataLoader",
    "HaraNotFoundError",
    "row_key",
    "VERDICT_SCHEMA",
    "VERDICT_RUBRIC",
    "SYSTEM_PROMPT",
    "BUILDERS",
    "compute_staleness",
]