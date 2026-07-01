# app/evaluator/service.py

"""
EvaluatorService — orchestrates verification evaluation.

Given a verification review + a question, this service:
    1. Looks up the question's scope from the review doc
    2. Loads the right analysis data slice via the per-analysis data loader
    3. Builds per-row prompts via the dispatched prompt builder (when needed)
    4. Calls the configured LLMClient for each row, in parallel
       (capped by EVAL_MAX_CONCURRENCY)
    5. Persists each result via VerificationResultService

For bulk evaluation, `evaluate_review_bulk` evaluates multiple questions
IN PARALLEL (capped by EVAL_MAX_QUESTION_CONCURRENCY), and within each
question every row also runs in parallel (capped by EVAL_MAX_CONCURRENCY).
Peak in-flight LLM calls = EVAL_MAX_QUESTION_CONCURRENCY × EVAL_MAX_CONCURRENCY.
Defaults: 3 × 10 = 30 in-flight, which is balanced for Qwen3 via OpenRouter.

`manual_only` scope is SKIPPED by both single-question and bulk
evaluation. The question remains pending until a reviewer answers it
via the override endpoint.

Concurrency knobs:
    EVAL_MAX_CONCURRENCY            — in-flight LLM calls per question (default 10)
    EVAL_MAX_QUESTION_CONCURRENCY   — concurrent questions in bulk eval (default 3)
    EVAL_BATCH_SIZE                 — rows per row-batched LLM call (default 1 = disabled)
    EVAL_QUESTION_BATCH             — 1 to enable question-batching (default 0)

Batching modes
--------------
Three evaluation modes exist for per_row LLM questions. Precedence (see
evaluate_review_bulk):

    1. EVAL_QUESTION_BATCH=1 → multi-question path (Stage 3, active).
       For each FMEA per_row row, all LLM questions in the multi-question
       set (F-1.3, F-2.2, F-3.2) are evaluated in ONE call. Questions
       outside the set (F-3.1) stay on the single-row path with their
       existing dispatch. Deterministic questions unaffected.

    2. EVAL_BATCH_SIZE>1 AND builder registered → row-batching path
       (Stage 2, currently parked). N rows per one LLM call, one question
       at a time. Timeouts on slow providers make this unreliable.

    3. Otherwise → single-row path (baseline). One LLM call per (row,
       question).

Setting both flags active is a misconfiguration — the multi-question
path wins and a WARNING is logged at startup. Rollback to any prior
mode is a single env-var change; no code redeploy.

Batch failure handling
----------------------
Both batched paths fall back to the single-row path on failure:
    - row-batching: missing/unmatched verdicts retry individually
    - multi-question: unmatched verdicts retry individually
The single-row path is preserved verbatim as the fallback surface for
both — do not restructure without updating both batched code paths.

Analysis dispatch
-----------------
Data loader + prompt builder selection both key off `review.analysis_type`.
Registered: "hara", "fmea". Unknown analysis types raise HTTP 500.

`get_loader_for_analysis` is public (no leading underscore) because the
Option-C backfill script imports it directly — see
scripts/backfill_staleness_flags.py.

Deterministic-only scopes
-------------------------
Some (analysis_type, scope) combinations have NO registered LLM prompt
builder by design — every question at that scope is deterministic. The
canonical example is ("fmea", "per_component"): F-2.1 is the sole
per_component question and is fully deterministic.

Persisted staleness (Option C)
------------------------------
Both upsert paths (deterministic + LLM) write `analysis_type` and
`analysis_id` so the bulk staleness-recompute path can find all results
for an analysis in a single indexed query.

Telemetry (Stage 3)
-------------------
Every persisted verdict — single, row_batch, multi_question, fallback,
deterministic — routes through the TokenTracker for both a structured
log line and an atomic rollup on the verification_reviews document.
See app/evaluator/token_tracker.py for the fields captured.
"""

from __future__ import annotations

import asyncio
import logging
import os
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

from bson import ObjectId
from fastapi import HTTPException
from motor.motor_asyncio import AsyncIOMotorDatabase

from app.evaluator import row_key as rowkey
from app.evaluator.data_loaders import (
    HaraDataLoader,
    HaraNotFoundError,
    FmeaDataLoader,
    FmeaNotFoundError,
)
from app.evaluator.deterministic_checks import try_deterministic_verdict
from app.evaluator.fmea_deterministic_checks import try_fmea_deterministic_verdict
from app.evaluator.prompts import (
    SYSTEM_PROMPT,
    get_builder,
    get_batch_builder,
    get_multi_question_builder,
    get_multi_question_ids,
)
from app.evaluator.token_tracker import (
    CallRecord,
    TokenTracker,
    new_batch_call_id,
)
from app.evaluator.verdict_schema import (
    VERDICT_SCHEMA,
    BATCH_VERDICT_SCHEMA,
    MULTI_QUESTION_VERDICT_SCHEMA,
)
from app.evaluator.cost_report import print_and_log_cost_report
from app.llm import LLMClient, LLMError, LLMMessage, get_llm_client
from app.services.verification_job_service import VerificationJobService
from app.services.verification_result_service import VerificationResultService


log = logging.getLogger(__name__)


# ── Data loader dispatch ─────────────────────────────────────────────────────

def get_loader_for_analysis(
    analysis_type: str,
    db: AsyncIOMotorDatabase,
    analysis_id: str,
):
    """
    Return the right data loader for the analysis type.

    Currently registered:
        - "hara" → HaraDataLoader
        - "fmea" → FmeaDataLoader

    Public (no leading underscore) so the Option-C backfill script can
    import this dispatch helper directly. Raises ValueError for unknown
    analysis types — callers convert to HTTP 500.
    """
    if analysis_type == "hara":
        return HaraDataLoader(db, analysis_id)
    if analysis_type == "fmea":
        return FmeaDataLoader(db, analysis_id)
    raise ValueError(
        f"No data loader registered for analysis_type={analysis_type!r}"
    )


# ── Configuration ─────────────────────────────────────────────────────────────

DEFAULT_MAX_CONCURRENCY          = 10   # per-question (row-level)
DEFAULT_MAX_QUESTION_CONCURRENCY = 3    # bulk-eval (question-level)
DEFAULT_BATCH_SIZE               = 1    # 1 = row-batching disabled

# Per-call output token cap for SINGLE-ROW LLM calls. Each single-row verdict
# fits comfortably in 1024 tokens (short rationale + up to 5 references).
MAX_TOKENS = 1024

# Per-call output token cap for ROW-BATCHED LLM calls. Sized to fit
# EVAL_BATCH_SIZE verdicts × ~150 tokens per verdict, with headroom.
BATCH_MAX_TOKENS = 4096

# Per-call output token cap for MULTI-QUESTION LLM calls. Sized as
# 3 × MAX_TOKENS + headroom, since one call produces up to 3 verdicts
# for the multi-question set (F-1.3, F-2.2, F-3.2). Provider constrained-
# decoding overhead + occasional longer rationales justify the buffer.
MULTI_QUESTION_MAX_TOKENS = 3072

# LLM call timeout for multi-question calls. At current OpenRouter speed
# (~13.7 tok/s worst case) 3 verdicts × ~200 tokens ≈ 45s; we set 180s
# to leave generous headroom while still bounding pathological cases.
MULTI_QUESTION_TIMEOUT_SECONDS = 180.0


def _max_concurrency() -> int:
    """Per-question row-level concurrency."""
    raw = os.getenv("EVAL_MAX_CONCURRENCY")
    if not raw:
        return DEFAULT_MAX_CONCURRENCY
    try:
        return max(1, int(raw))
    except ValueError:
        return DEFAULT_MAX_CONCURRENCY


def _max_question_concurrency() -> int:
    """Bulk-eval question-level concurrency."""
    raw = os.getenv("EVAL_MAX_QUESTION_CONCURRENCY")
    if not raw:
        return DEFAULT_MAX_QUESTION_CONCURRENCY
    try:
        return max(1, int(raw))
    except ValueError:
        return DEFAULT_MAX_QUESTION_CONCURRENCY


def _batch_size() -> int:
    """
    Per-batch row count for row-batching (Stage 2). EVAL_BATCH_SIZE=1
    (default) disables row-batching entirely. Currently parked because
    the provider is too slow for reliable output-token throughput.
    """
    raw = os.getenv("EVAL_BATCH_SIZE")
    if not raw:
        return DEFAULT_BATCH_SIZE
    try:
        return max(1, int(raw))
    except ValueError:
        return DEFAULT_BATCH_SIZE


def _question_batch_enabled() -> bool:
    """
    Toggle for multi-question batching (Stage 3). EVAL_QUESTION_BATCH=1
    (or "true"/"yes") enables the multi-question path for FMEA per_row.

    If both EVAL_QUESTION_BATCH=1 AND EVAL_BATCH_SIZE>1 are set, the
    multi-question path wins — the misconfiguration is logged in
    evaluate_review_bulk when both flags are active.
    """
    raw = os.getenv("EVAL_QUESTION_BATCH", "").strip().lower()
    return raw in {"1", "true", "yes", "on"}


# ── Result shapes ─────────────────────────────────────────────────────────────

@dataclass
class QuestionEvaluationResult:
    """Summary of evaluating one question across all its rows."""
    question_id:    str
    scope:          str
    rows_total:     int
    rows_succeeded: int
    rows_failed:    int
    skipped_reason: Optional[str] = None     # "manual_only" | "no_rows" | "handled_by_multi_question" | None


@dataclass
class BulkEvaluationResult:
    """Summary of evaluating all LLM-evaluable questions in a review."""
    review_id:        str
    questions_total:  int
    rows_total:       int
    rows_succeeded:   int
    rows_failed:      int
    questions_skipped: int
    
    

# ── Service ──────────────────────────────────────────────────────────────────

class EvaluatorService:
    """
    Orchestrates verification evaluation. Stateless — safe to instantiate
    per request. The underlying LLM client is a module-level singleton.
    """

    def __init__(self, db: AsyncIOMotorDatabase):
        self.db = db
        self.result_service = VerificationResultService(db)
        self.job_service    = VerificationJobService(db)
        self.tracker        = TokenTracker(db)

    # ── Public API ────────────────────────────────────────────────────────────

    async def evaluate_question(
        self,
        *,
        review_id:    str,
        question_id:  str,
        evaluated_by: str,
        job_id:       Optional[str] = None,
        skip_if_in_multi_question_set: bool = False,
    ) -> QuestionEvaluationResult:
        """
        Evaluate one question across all its rows, persisting each result.

        If the question has scope=manual_only, skips entirely.

        Job tracking: if `job_id` is provided, increments job progress as
        rows complete.

        Dispatch model
        --------------
        Deterministic fast path runs per-row inside _evaluate_one_row for
        every question. For rows that fall through to the LLM path:
            - Row-batching: if EVAL_BATCH_SIZE>1 and batched builder
              registered → _evaluate_row_batch.
            - Single-row: otherwise → _evaluate_one_row.

        The multi-question path is NOT invoked from here — it lives at
        the bulk-eval level (see evaluate_review_bulk) because it needs
        to gather multiple questions for a single row into one call.

        skip_if_in_multi_question_set
        -----------------------------
        When bulk eval is running with EVAL_QUESTION_BATCH=1, it evaluates
        the multi-question set (F-1.3, F-2.2, F-3.2 for FMEA) via the
        multi-question path and then calls evaluate_question for the
        REMAINING questions with skip_if_in_multi_question_set=True. This
        flag makes evaluate_question return an early skip result if the
        question is in the multi-question set (so we don't double-evaluate).

        The single-row endpoints and any direct callers keep the default
        (False) — they should still evaluate multi-question-set questions
        via the single-row path when the flag is off (i.e. when called
        outside a bulk run).
        """
        review, criterion, question = await self._lookup_question(review_id, question_id)
        scope = question.get("scope")

        if scope == "manual_only":
            log.info("Skipping question %s (manual_only)", question_id)
            return QuestionEvaluationResult(
                question_id=question_id,
                scope=scope,
                rows_total=0,
                rows_succeeded=0,
                rows_failed=0,
                skipped_reason="manual_only",
            )

        # Analysis-type-aware dispatch.
        analysis_type = review.get("analysis_type")
        if not analysis_type:
            raise HTTPException(
                status_code=500,
                detail=f"Review {review_id} has no analysis_type",
            )

        # If bulk eval handled this question via multi-question path, skip.
        if skip_if_in_multi_question_set:
            multi_qids = get_multi_question_ids(analysis_type)
            if question_id in multi_qids:
                log.info(
                    "Question %s handled by multi-question path — skipping "
                    "per-question single-row dispatch",
                    question_id,
                )
                return QuestionEvaluationResult(
                    question_id=question_id,
                    scope=scope,
                    rows_total=0,
                    rows_succeeded=0,
                    rows_failed=0,
                    skipped_reason="handled_by_multi_question",
                )

        # Single-row builder lookup. May be None for deterministic-only scopes.
        builder: Optional[Callable[..., str]] = None
        try:
            builder = get_builder(analysis_type, scope)
        except KeyError:
            log.info(
                "No LLM builder for analysis_type=%s scope=%s — relying on "
                "deterministic fast path for question %s.",
                analysis_type, scope, question_id,
            )

        # Row-batching builder (Stage 2). None means row-batching not
        # available for this scope.
        batch_builder: Optional[Callable[..., str]] = get_batch_builder(
            analysis_type, scope,
        )

        analysis_id = review.get("analysis_id")
        if not analysis_id:
            raise HTTPException(
                status_code=500,
                detail=f"Review {review_id} has no analysis_id",
            )

        try:
            loader = get_loader_for_analysis(analysis_type, self.db, analysis_id)
        except ValueError as e:
            raise HTTPException(status_code=500, detail=str(e))

        try:
            rows, document_updated_at = await self._load_rows_for_scope(loader, scope)
        except (HaraNotFoundError, FmeaNotFoundError) as e:
            raise HTTPException(status_code=404, detail=str(e))

        if not rows:
            log.info(
                "Question %s has no rows in scope %s — skipping",
                question_id, scope,
            )
            return QuestionEvaluationResult(
                question_id=question_id,
                scope=scope,
                rows_total=0,
                rows_succeeded=0,
                rows_failed=0,
                skipped_reason="no_rows",
            )

        criterion_id       = criterion["criterion_id"]
        question_text      = question["text"]
        judgement_criteria = question.get("judgement_criteria") or []

        llm = get_llm_client()
        evaluated_by_label = f"llm:{llm.provider}:{llm.model}"

        # ── Row-batching vs single-row dispatch (unchanged from Stage 2) ────
        batch_size = _batch_size()
        should_batch = (
            batch_builder is not None
            and builder is not None
            and batch_size > 1
            and scope == "per_row"
        )

        if should_batch:
            log.info(
                "Evaluating question %s with row-batching: %d rows, "
                "batch_size=%d, expected batches=%d",
                question_id, len(rows), batch_size,
                (len(rows) + batch_size - 1) // batch_size,
            )
            succeeded, failed = await self._evaluate_question_batched(
                llm=llm,
                review_id=review_id,
                criterion_id=criterion_id,
                question_id=question_id,
                question_text=question_text,
                scope=scope,
                single_row_builder=builder,
                batch_builder=batch_builder,
                rows=rows,
                document_updated_at=document_updated_at,
                evaluated_by_label=evaluated_by_label,
                job_id=job_id,
                judgement_criteria=judgement_criteria,
                analysis_type=analysis_type,
                analysis_id=analysis_id,
                batch_size=batch_size,
            )
        else:
            # Single-row path
            sem = asyncio.Semaphore(_max_concurrency())
            tasks = [
                self._evaluate_one_row(
                    sem=sem,
                    llm=llm,
                    review_id=review_id,
                    criterion_id=criterion_id,
                    question_id=question_id,
                    question_text=question_text,
                    scope=scope,
                    builder=builder,
                    row=row,
                    document_updated_at=document_updated_at,
                    evaluated_by_label=evaluated_by_label,
                    job_id=job_id,
                    judgement_criteria=judgement_criteria,
                    analysis_type=analysis_type,
                    analysis_id=analysis_id,
                )
                for row in rows
            ]
            results = await asyncio.gather(*tasks, return_exceptions=False)
            succeeded = sum(1 for ok in results if ok)
            failed    = len(results) - succeeded

        return QuestionEvaluationResult(
            question_id=question_id,
            scope=scope,
            rows_total=len(rows),
            rows_succeeded=succeeded,
            rows_failed=failed,
            skipped_reason=None,
        )

    async def evaluate_review_bulk(
        self,
        *,
        review_id:    str,
        evaluated_by: str,
        job_id:       str,
    ) -> BulkEvaluationResult:
        """
        Evaluate every LLM-evaluable question in the review. Skips
        manual_only questions automatically.

        Multi-question dispatch (Stage 3)
        ---------------------------------
        When EVAL_QUESTION_BATCH=1 AND the review's analysis_type has a
        registered multi-question builder (currently: FMEA), the
        multi-question set of per_row questions (F-1.3, F-2.2, F-3.2)
        is handled by a separate row-per-call orchestrator BEFORE the
        per-question loop. That orchestrator iterates per_row rows and
        makes one LLM call per row that returns N verdicts. The
        per-question loop then runs with skip_if_in_multi_question_set=
        True so those questions aren't double-evaluated.

        If EVAL_QUESTION_BATCH is off, the multi-question path is not
        entered and every question runs through evaluate_question
        exactly as before.

        Config precedence
        -----------------
        If both EVAL_QUESTION_BATCH=1 and EVAL_BATCH_SIZE>1 are set, the
        multi-question path wins for questions in its set. Row-batching
        still applies to questions NOT in the multi-question set (e.g.
        F-3.1). A WARNING is logged when both flags are on so the
        misconfiguration is visible.
        """
        review = await self._lookup_review(review_id)

        all_questions: List[Tuple[dict, dict]] = []
        for criterion in review.get("criteria", []):
            for q in criterion.get("questions", []):
                all_questions.append((criterion, q))

        evaluable = [
            (c, q) for (c, q) in all_questions
            if q.get("scope") != "manual_only"
        ]
        skipped = len(all_questions) - len(evaluable)

        analysis_type = review.get("analysis_type")
        analysis_id   = review.get("analysis_id")
        multi_qids    = get_multi_question_ids(analysis_type) if analysis_type else []
        multi_builder = get_multi_question_builder(analysis_type) if analysis_type else None

        question_batch_on = _question_batch_enabled()
        row_batch_size    = _batch_size()

        if question_batch_on and row_batch_size > 1:
            log.warning(
                "Both EVAL_QUESTION_BATCH=1 and EVAL_BATCH_SIZE=%d are set. "
                "Multi-question path wins for questions %s; row-batching "
                "applies only to questions outside that set.",
                row_batch_size, multi_qids,
            )

        # Multi-question path is active iff:
        #   - env flag is on
        #   - a multi-question builder is registered for this analysis
        #   - the multi-question qid list is non-empty
        multi_question_active = bool(
            question_batch_on and multi_builder is not None and multi_qids
        )

        q_concurrency = _max_question_concurrency()
        log.info(
            "Bulk eval starting: review=%s, %d questions total, %d to evaluate "
            "(question-concurrency=%d, row-concurrency=%d, batch_size=%d, "
            "multi_question_active=%s, multi_qids=%s), %d skipped (manual)",
            review_id, len(all_questions), len(evaluable),
            q_concurrency, _max_concurrency(), row_batch_size,
            multi_question_active, multi_qids, skipped,
        )

        # Set the job's total to the count of evaluable questions.
        # NOTE: for progress tracking we count every question, including
        # those handled by the multi-question path. The multi-question
        # dispatcher marks those questions "done" via job_service just
        # like the per-question path does.
        await self.job_service.update_progress(
            job_id=job_id,
            total=len(evaluable),
            completed=0,
        )

        counter_lock = asyncio.Lock()
        rows_total = rows_succeeded = rows_failed = 0
        questions_done = 0

        # ── Multi-question path (runs BEFORE the per-question loop) ─────────
        if multi_question_active:
            # Find the review's per_row questions that are in the multi-question set.
            multi_question_entries: List[Tuple[dict, dict]] = []
            for (c, q) in evaluable:
                if q.get("scope") == "per_row" and q.get("question_id") in multi_qids:
                    multi_question_entries.append((c, q))

            if multi_question_entries:
                # Run the multi-question orchestrator for these questions.
                try:
                    mq_result = await self._evaluate_per_row_multi_question(
                        review_id=review_id,
                        analysis_type=analysis_type,
                        analysis_id=analysis_id,
                        multi_builder=multi_builder,
                        criteria_and_questions=multi_question_entries,
                        job_id=job_id,
                    )
                    async with counter_lock:
                        rows_total     += mq_result["rows_total"]
                        rows_succeeded += mq_result["rows_succeeded"]
                        rows_failed    += mq_result["rows_failed"]
                        # Each question in the multi-question set counts
                        # as "done" once the multi-question pass completes.
                        questions_done += len(multi_question_entries)
                    try:
                        await self.job_service.update_progress(
                            job_id=job_id,
                            completed=questions_done,
                        )
                    except Exception:
                        pass
                except Exception:
                    log.exception(
                        "Multi-question orchestrator failed for review %s; "
                        "questions in the set will be attempted via the "
                        "per-question fallback loop.",
                        review_id,
                    )
                    # Fall through: the per-question loop below will run
                    # these questions via the single-row path. That path
                    # already handles deterministic and LLM per_row rows.

        # ── Per-question loop (unchanged, plus skip flag) ───────────────────
        question_sem = asyncio.Semaphore(q_concurrency)

        async def _run_question(criterion: dict, question: dict) -> None:
            nonlocal rows_total, rows_succeeded, rows_failed, questions_done
            qid   = question["question_id"]
            scope = question.get("scope")

            async with question_sem:
                try:
                    await self.job_service.update_progress(
                        job_id=job_id,
                        current_stage=f"Evaluating {qid} ({scope})",
                    )
                except Exception:
                    pass

                try:
                    res = await self.evaluate_question(
                        review_id=review_id,
                        question_id=qid,
                        evaluated_by=evaluated_by,
                        job_id=job_id,
                        skip_if_in_multi_question_set=multi_question_active,
                    )
                    if res.skipped_reason == "handled_by_multi_question":
                        # Already counted above; skip double-count.
                        return
                    async with counter_lock:
                        rows_total     += res.rows_total
                        rows_succeeded += res.rows_succeeded
                        rows_failed    += res.rows_failed
                except Exception:
                    log.exception("Question %s evaluation failed", qid)
                    async with counter_lock:
                        rows_failed += 1

                async with counter_lock:
                    questions_done += 1
                    done_snapshot = questions_done
                try:
                    await self.job_service.update_progress(
                        job_id=job_id,
                        completed=done_snapshot,
                    )
                except Exception:
                    pass
        try:
            await asyncio.gather(
                *[_run_question(c, q) for (c, q) in evaluable],
                return_exceptions=False,
            )

            return BulkEvaluationResult(
                review_id=review_id,
                questions_total=len(all_questions),
                rows_total=rows_total,
                rows_succeeded=rows_succeeded,
                rows_failed=rows_failed,
                questions_skipped=skipped,
            )
            
        finally:
            # Cost report — emitted on success AND partial failure.
            # Never raises; never blocks the return value / exception.
            await print_and_log_cost_report(self.db, review_id)
    
    # ── Multi-question orchestrator (Stage 3 — new) ──────────────────────────

    async def _evaluate_per_row_multi_question(
        self,
        *,
        review_id:                str,
        analysis_type:            str,
        analysis_id:              str,
        multi_builder:            Callable[..., str],
        criteria_and_questions:   List[Tuple[dict, dict]],
        job_id:                   Optional[str],
    ) -> Dict[str, int]:
        """
        Multi-question evaluation for per_row scope. For each row of the
        FMEA form sheet, invoke the multi-question builder ONCE and
        persist all N verdicts (one per question in the multi-question
        set) from a single LLM call.

        Args:
            criteria_and_questions: List of (criterion_doc, question_doc)
                tuples for the multi-question set. Every entry must have
                scope="per_row" and question_id in the multi-question
                set for analysis_type. Caller (evaluate_review_bulk)
                filters this list.

        Returns:
            {
                "rows_total":      total (row × question) verdict slots attempted,
                "rows_succeeded":  successful verdict persists,
                "rows_failed":     failed verdict persists (from any path),
            }

        Fallback path
        -------------
        Any row that can't be fully persisted from the batched response
        (unmatched question_id, JSON parse failure, LLM error, timeout)
        falls back to individual _evaluate_one_row calls for the missing
        questions on that row. Correctness is preserved at the cost of
        extra retry calls.

        Concurrency
        -----------
        One semaphore caps in-flight multi-question calls at
        EVAL_MAX_CONCURRENCY (default 10). Each call is one HTTP request
        to the LLM; peak in-flight rows equals the semaphore value.
        """
        if not criteria_and_questions:
            return {"rows_total": 0, "rows_succeeded": 0, "rows_failed": 0}

        # Load per_row rows once — same rows for every question in the set.
        try:
            loader = get_loader_for_analysis(analysis_type, self.db, analysis_id)
        except ValueError as e:
            raise HTTPException(status_code=500, detail=str(e))

        try:
            rows, _document_updated_at = await self._load_rows_for_scope(loader, "per_row")
        except (HaraNotFoundError, FmeaNotFoundError) as e:
            raise HTTPException(status_code=404, detail=str(e))

        if not rows:
            log.info(
                "Multi-question orchestrator: no per_row rows for review %s — nothing to do",
                review_id,
            )
            return {"rows_total": 0, "rows_succeeded": 0, "rows_failed": 0}

        # Look up single-row builder + judgement criteria dict once.
        # Single-row builder is the fallback surface if the batched call
        # fails on any row.
        try:
            single_row_builder = get_builder(analysis_type, "per_row")
        except KeyError:
            # This shouldn't happen — a multi-question builder exists but
            # no single-row builder does. Surface as config error and
            # bail out; the per-question fallback loop in
            # evaluate_review_bulk will attempt these questions again.
            raise HTTPException(
                status_code=500,
                detail=(
                    f"Multi-question builder registered for analysis_type="
                    f"{analysis_type!r} but no single-row builder for "
                    f"({analysis_type!r}, 'per_row'). Configuration error."
                ),
            )

        # Map question_id → (criterion_id, question_text, judgement_criteria).
        # Also collect the ordered list of question dicts the multi-question
        # prompt builder expects (only question_id + question_text needed by
        # the builder itself; criteria are passed via judgement_criteria_by_qid).
        question_meta: Dict[str, Dict[str, Any]] = {}
        questions_for_builder: List[Dict[str, Any]] = []
        criteria_by_qid: Dict[str, List[str]] = {}
        for (crit, q) in criteria_and_questions:
            qid = q["question_id"]
            question_meta[qid] = {
                "criterion_id":       crit["criterion_id"],
                "question_text":      q["text"],
                "judgement_criteria": q.get("judgement_criteria") or [],
            }
            questions_for_builder.append({
                "question_id":   qid,
                "question_text": q["text"],
            })
            criteria_by_qid[qid] = q.get("judgement_criteria") or []

        llm = get_llm_client()
        evaluated_by_label = f"llm:{llm.provider}:{llm.model}"

        sem = asyncio.Semaphore(_max_concurrency())

        tasks = [
            self._evaluate_row_multi_question(
                sem=sem,
                llm=llm,
                review_id=review_id,
                row=row,
                multi_builder=multi_builder,
                single_row_builder=single_row_builder,
                questions_for_builder=questions_for_builder,
                criteria_by_qid=criteria_by_qid,
                question_meta=question_meta,
                evaluated_by_label=evaluated_by_label,
                analysis_type=analysis_type,
                analysis_id=analysis_id,
                job_id=job_id,
            )
            for row in rows
        ]

        results = await asyncio.gather(*tasks, return_exceptions=False)

        # Each row task returns (succeeded, failed) counts summed across
        # the multi-question set.
        rows_succeeded = sum(s for (s, _) in results)
        rows_failed    = sum(f for (_, f) in results)
        rows_total     = len(rows) * len(questions_for_builder)

        log.info(
            "Multi-question orchestrator complete: review=%s rows=%d "
            "questions_per_row=%d verdicts_total=%d succeeded=%d failed=%d",
            review_id, len(rows), len(questions_for_builder),
            rows_total, rows_succeeded, rows_failed,
        )

        return {
            "rows_total":     rows_total,
            "rows_succeeded": rows_succeeded,
            "rows_failed":    rows_failed,
        }

    async def _evaluate_row_multi_question(
        self,
        *,
        sem:                      asyncio.Semaphore,
        llm:                      LLMClient,
        review_id:                str,
        row:                      Dict[str, Any],
        multi_builder:            Callable[..., str],
        single_row_builder:       Callable[..., str],
        questions_for_builder:    List[Dict[str, Any]],
        criteria_by_qid:          Dict[str, List[str]],
        question_meta:            Dict[str, Dict[str, Any]],
        evaluated_by_label:       str,
        analysis_type:            str,
        analysis_id:              str,
        job_id:                   Optional[str],
    ) -> Tuple[int, int]:
        """
        Evaluate ONE row against the multi-question set via a single
        LLM call. Persists each verdict individually with proportional
        token attribution + a shared batch_call_id.

        Returns (succeeded, failed) counts across the multi-question set.

        Failure paths:
            - LLM error / timeout / rate-limit → fallback: individual
              single-row evaluations for every question in the set.
            - Structured output failed (parsed_json None) → same fallback.
            - Response missing some question_ids → matched verdicts
              persisted; unmatched question_ids retry individually.
            - Duplicate question_id in response → keep first, log warning.
            - Extra unknown question_id → discard with warning.
        """
        async with sem:
            scope = "per_row"
            row_key_str = self._build_row_key(scope, row)
            batch_call_id = new_batch_call_id()

            all_qids = [q["question_id"] for q in questions_for_builder]

            # Attempt the batched multi-question call.
            try:
                user_prompt = multi_builder(
                    row=row,
                    questions=questions_for_builder,
                    judgement_criteria_by_qid=criteria_by_qid,
                )

                response = await llm.complete(
                    messages=[
                        LLMMessage(role="system", content=SYSTEM_PROMPT),
                        LLMMessage(role="user",   content=user_prompt),
                    ],
                    max_tokens=MULTI_QUESTION_MAX_TOKENS,
                    temperature=0.0,
                    response_schema=MULTI_QUESTION_VERDICT_SCHEMA,
                    timeout_seconds=MULTI_QUESTION_TIMEOUT_SECONDS,
                )

                if response.parsed_json is None:
                    log.warning(
                        "Multi-question call for row %s: no structured "
                        "output. Falling back to single-row for all %d questions.",
                        row_key_str, len(all_qids),
                    )
                    # Record the wasted call in telemetry so the token
                    # budget still reflects reality.
                    await self.tracker.record_call(
                        review_id=review_id,
                        record=CallRecord(
                            call_type="multi_question",
                            question_ids=all_qids,
                            row_count=1,
                            provider=llm.provider,
                            model=llm.model,
                            tokens_in=response.tokens_in,
                            tokens_out=response.tokens_out,
                            latency_ms=response.latency_ms,
                            batch_call_id=batch_call_id,
                            finish_reason=(response.raw_metadata or {}).get("finish_reason"),
                        ),
                    )
                    return await self._fallback_multi_question_to_single(
                        llm=llm,
                        review_id=review_id,
                        row=row,
                        single_row_builder=single_row_builder,
                        qids=all_qids,
                        question_meta=question_meta,
                        evaluated_by_label=evaluated_by_label,
                        analysis_type=analysis_type,
                        analysis_id=analysis_id,
                        job_id=job_id,
                        reason="no_structured_output",
                    )

            except LLMError as e:
                log.warning(
                    "Multi-question call for row %s: LLM error: %s. "
                    "Falling back to single-row for all %d questions.",
                    row_key_str, e, len(all_qids),
                )
                # No response object — record a 0-token call so we can
                # count the failure in telemetry.
                await self.tracker.record_call(
                    review_id=review_id,
                    record=CallRecord(
                        call_type="multi_question",
                        question_ids=all_qids,
                        row_count=1,
                        provider=llm.provider,
                        model=llm.model,
                        tokens_in=0,
                        tokens_out=0,
                        latency_ms=0,
                        batch_call_id=batch_call_id,
                        finish_reason="error",
                    ),
                )
                return await self._fallback_multi_question_to_single(
                    llm=llm,
                    review_id=review_id,
                    row=row,
                    single_row_builder=single_row_builder,
                    qids=all_qids,
                    question_meta=question_meta,
                    evaluated_by_label=evaluated_by_label,
                    analysis_type=analysis_type,
                    analysis_id=analysis_id,
                    job_id=job_id,
                    reason="llm_error",
                )
            except Exception:
                log.exception(
                    "Multi-question call for row %s: unexpected error. "
                    "Falling back to single-row for all %d questions.",
                    row_key_str, len(all_qids),
                )
                await self.tracker.record_call(
                    review_id=review_id,
                    record=CallRecord(
                        call_type="multi_question",
                        question_ids=all_qids,
                        row_count=1,
                        provider=llm.provider,
                        model=llm.model,
                        tokens_in=0,
                        tokens_out=0,
                        latency_ms=0,
                        batch_call_id=batch_call_id,
                        finish_reason="error",
                    ),
                )
                return await self._fallback_multi_question_to_single(
                    llm=llm,
                    review_id=review_id,
                    row=row,
                    single_row_builder=single_row_builder,
                    qids=all_qids,
                    question_meta=question_meta,
                    evaluated_by_label=evaluated_by_label,
                    analysis_type=analysis_type,
                    analysis_id=analysis_id,
                    job_id=job_id,
                    reason="unexpected_error",
                )

            # ── Match verdicts to questions ──────────────────────────────────
            verdicts_array = response.parsed_json.get("verdicts", []) or []
            all_qids_set   = set(all_qids)

            # First pass: filter to legitimate matched verdicts.
            matched_verdicts: Dict[str, Dict[str, Any]] = {}
            for v in verdicts_array:
                qid = v.get("question_id")
                if not qid or qid not in all_qids_set:
                    log.warning(
                        "Multi-question call for row %s: unknown question_id "
                        "%r in verdict; discarding.",
                        row_key_str, qid,
                    )
                    continue
                if qid in matched_verdicts:
                    log.warning(
                        "Multi-question call for row %s: duplicate "
                        "question_id %r; keeping first.",
                        row_key_str, qid,
                    )
                    continue
                matched_verdicts[qid] = v

            n_matched = len(matched_verdicts)

            # Record the batched call in telemetry BEFORE persisting so the
            # log line's running total reflects this call. n_matched drives
            # the per-question token split inside record_call.
            await self.tracker.record_call(
                review_id=review_id,
                record=CallRecord(
                    call_type="multi_question",
                    question_ids=list(matched_verdicts.keys()) or all_qids,
                    row_count=1,
                    provider=llm.provider,
                    model=llm.model,
                    tokens_in=response.tokens_in,
                    tokens_out=response.tokens_out,
                    latency_ms=response.latency_ms,
                    batch_call_id=batch_call_id,
                    finish_reason=(response.raw_metadata or {}).get("finish_reason"),
                ),
            )

            # Token attribution split across matched verdicts.
            if n_matched > 0:
                per_q_tokens_in  = response.tokens_in  // n_matched
                per_q_tokens_out = response.tokens_out // n_matched
                remainder_in     = response.tokens_in  - per_q_tokens_in  * n_matched
                remainder_out    = response.tokens_out - per_q_tokens_out * n_matched
                per_q_latency_ms = response.latency_ms
            else:
                per_q_tokens_in = per_q_tokens_out = 0
                remainder_in    = remainder_out    = 0
                per_q_latency_ms = 0

            succeeded = 0
            failed    = 0
            remaining = n_matched
            for qid, v in matched_verdicts.items():
                is_last = (remaining == 1)
                ok = await self._persist_verdict_from_multi_question(
                    review_id=review_id,
                    row=row,
                    qid=qid,
                    verdict_dict=v,
                    question_meta=question_meta,
                    evaluated_by_label=evaluated_by_label,
                    analysis_type=analysis_type,
                    analysis_id=analysis_id,
                    batch_call_id=batch_call_id,
                    tokens_in=per_q_tokens_in  + (remainder_in  if is_last else 0),
                    tokens_out=per_q_tokens_out + (remainder_out if is_last else 0),
                    latency_ms=per_q_latency_ms,
                    job_id=job_id,
                )
                if ok:
                    succeeded += 1
                    remaining -= 1
                else:
                    failed += 1
                    # Don't remaining-- here; failed verdict retries via
                    # fallback below and would double-count remainder.

            # ── Handle unmatched question_ids via single-row retry ───────────
            unmatched_qids = [q for q in all_qids if q not in matched_verdicts]
            if unmatched_qids:
                log.warning(
                    "Multi-question call for row %s: %d of %d questions "
                    "unmatched in batch response; retrying individually. Missing: %s",
                    row_key_str, len(unmatched_qids), len(all_qids), unmatched_qids,
                )
                retry_s, retry_f = await self._fallback_multi_question_to_single(
                    llm=llm,
                    review_id=review_id,
                    row=row,
                    single_row_builder=single_row_builder,
                    qids=unmatched_qids,
                    question_meta=question_meta,
                    evaluated_by_label=evaluated_by_label,
                    analysis_type=analysis_type,
                    analysis_id=analysis_id,
                    job_id=job_id,
                    reason="unmatched_in_multi_question_response",
                )
                succeeded += retry_s
                failed    += retry_f

            return succeeded, failed

    async def _persist_verdict_from_multi_question(
        self,
        *,
        review_id:           str,
        row:                 Dict[str, Any],
        qid:                 str,
        verdict_dict:        Dict[str, Any],
        question_meta:       Dict[str, Dict[str, Any]],
        evaluated_by_label:  str,
        analysis_type:       str,
        analysis_id:         str,
        batch_call_id:       str,
        tokens_in:           int,
        tokens_out:          int,
        latency_ms:          int,
        job_id:              Optional[str],
    ) -> bool:
        """
        Persist one verdict from a multi-question response. Returns True
        on success, False on failure. Failures don't raise — the caller
        retries the (row, qid) pair individually via the single-row path.
        """
        row_key_str = self._build_row_key("per_row", row)
        meta = question_meta.get(qid)
        if meta is None:
            log.error(
                "Multi-question persist: no meta for qid %s (row %s). "
                "Configuration error — question was in the response but "
                "not in the multi-question set at dispatch time.",
                qid, row_key_str,
            )
            if job_id:
                await self.job_service.increment_progress(job_id, failed=1)
            return False

        verdict   = verdict_dict.get("verdict")
        rationale = verdict_dict.get("rationale", "")
        refs_raw  = verdict_dict.get("references", []) or []

        if not verdict:
            log.warning(
                "Multi-question verdict for row %s question %s missing verdict field",
                row_key_str, qid,
            )
            if job_id:
                await self.job_service.increment_progress(job_id, failed=1)
            return False

        refs = [
            {
                "entity_type": r.get("entityType") or r.get("entity_type"),
                "entity_id":   r.get("entityId")   or r.get("entity_id"),
            }
            for r in refs_raw
            if r.get("entityType") or r.get("entity_type")
        ]

        try:
            await self.result_service.upsert_result(
                review_id=review_id,
                criterion_id=meta["criterion_id"],
                question_id=qid,
                row_key=row_key_str,
                verdict=verdict,
                rationale=rationale,
                references=refs,
                snapshot=row.get("snapshot", {}) or {},
                # per_row scope — no document_updated_at, no content_hash.
                document_updated_at=None,
                content_hash=None,
                evaluated_by=evaluated_by_label,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                latency_ms=latency_ms,
                analysis_type=analysis_type,
                analysis_id=analysis_id,
                batch_call_id=batch_call_id,
            )
            return True
        except Exception:
            log.exception(
                "Row %s question %s: persist failed for multi-question verdict",
                row_key_str, qid,
            )
            if job_id:
                await self.job_service.increment_progress(job_id, failed=1)
            return False

    async def _fallback_multi_question_to_single(
        self,
        *,
        llm:                 LLMClient,
        review_id:           str,
        row:                 Dict[str, Any],
        single_row_builder:  Callable[..., str],
        qids:                List[str],
        question_meta:       Dict[str, Dict[str, Any]],
        evaluated_by_label:  str,
        analysis_type:       str,
        analysis_id:         str,
        job_id:              Optional[str],
        reason:              str,
    ) -> Tuple[int, int]:
        """
        Retry a multi-question failure by evaluating each (row, qid) via
        the single-row path. Call type is tagged multi_question_fallback
        in telemetry so cost analysis can distinguish "successful batched
        call" from "successful call after batch failure".
        """
        log.info(
            "Falling back to single-row for multi-question row (%d questions, reason=%s)",
            len(qids), reason,
        )
        # Fresh semaphore — we're already inside a semaphore hold in the
        # caller; using a nested semaphore would deadlock at high load.
        sem = asyncio.Semaphore(_max_concurrency())

        async def _one(qid: str) -> bool:
            meta = question_meta.get(qid)
            if meta is None:
                log.error("Fallback: no meta for qid %s", qid)
                return False
            return await self._evaluate_one_row(
                sem=sem,
                llm=llm,
                review_id=review_id,
                criterion_id=meta["criterion_id"],
                question_id=qid,
                question_text=meta["question_text"],
                scope="per_row",
                builder=single_row_builder,
                row=row,
                document_updated_at=None,
                evaluated_by_label=evaluated_by_label,
                job_id=job_id,
                judgement_criteria=meta["judgement_criteria"],
                analysis_type=analysis_type,
                analysis_id=analysis_id,
                call_type_override="multi_question_fallback",
            )

        results = await asyncio.gather(*[_one(q) for q in qids], return_exceptions=False)
        succeeded = sum(1 for ok in results if ok)
        failed    = len(results) - succeeded
        return succeeded, failed

    # ── Row-batching orchestrator (Stage 2 — unchanged except for telemetry) ─

    async def _evaluate_question_batched(
        self,
        *,
        llm:                 LLMClient,
        review_id:           str,
        criterion_id:        str,
        question_id:         str,
        question_text:       str,
        scope:               str,
        single_row_builder:  Callable[..., str],
        batch_builder:       Callable[..., str],
        rows:                List[Dict[str, Any]],
        document_updated_at: Optional[Any],
        evaluated_by_label:  str,
        job_id:              Optional[str],
        judgement_criteria:  List[str],
        analysis_type:       str,
        analysis_id:         str,
        batch_size:          int,
    ) -> Tuple[int, int]:
        """
        Row-batching orchestrator — unchanged from Stage 2. Splits deterministic
        rows off for individual evaluation, chunks the rest into row-batches.
        """
        deterministic_rows: List[Dict[str, Any]] = []
        llm_rows: List[Dict[str, Any]] = []
        for row in rows:
            det = try_deterministic_verdict(question_id, scope, row)
            if det is None:
                det = try_fmea_deterministic_verdict(question_id, scope, row)
            if det is not None:
                deterministic_rows.append(row)
            else:
                llm_rows.append(row)

        sem = asyncio.Semaphore(_max_concurrency())

        det_tasks = [
            self._evaluate_one_row(
                sem=sem,
                llm=llm,
                review_id=review_id,
                criterion_id=criterion_id,
                question_id=question_id,
                question_text=question_text,
                scope=scope,
                builder=single_row_builder,
                row=row,
                document_updated_at=document_updated_at,
                evaluated_by_label=evaluated_by_label,
                job_id=job_id,
                judgement_criteria=judgement_criteria,
                analysis_type=analysis_type,
                analysis_id=analysis_id,
            )
            for row in deterministic_rows
        ]

        batches: List[List[Dict[str, Any]]] = [
            llm_rows[i : i + batch_size]
            for i in range(0, len(llm_rows), batch_size)
        ]

        batch_tasks = [
            self._evaluate_row_batch(
                sem=sem,
                llm=llm,
                review_id=review_id,
                criterion_id=criterion_id,
                question_id=question_id,
                question_text=question_text,
                scope=scope,
                batch_builder=batch_builder,
                single_row_builder=single_row_builder,
                batch=batch,
                document_updated_at=document_updated_at,
                evaluated_by_label=evaluated_by_label,
                job_id=job_id,
                judgement_criteria=judgement_criteria,
                analysis_type=analysis_type,
                analysis_id=analysis_id,
            )
            for batch in batches
        ]

        det_results, batch_results = await asyncio.gather(
            asyncio.gather(*det_tasks, return_exceptions=False),
            asyncio.gather(*batch_tasks, return_exceptions=False),
        )

        det_succeeded = sum(1 for ok in det_results if ok)
        det_failed    = len(det_results) - det_succeeded

        batch_succeeded = sum(s for (s, _) in batch_results)
        batch_failed    = sum(f for (_, f) in batch_results)

        return det_succeeded + batch_succeeded, det_failed + batch_failed

    # ── Per-batch execution (Stage 2 — telemetry hooks added) ────────────────

    async def _evaluate_row_batch(
        self,
        *,
        sem:                 asyncio.Semaphore,
        llm:                 LLMClient,
        review_id:           str,
        criterion_id:        str,
        question_id:         str,
        question_text:       str,
        scope:               str,
        batch_builder:       Callable[..., str],
        single_row_builder:  Callable[..., str],
        batch:               List[Dict[str, Any]],
        document_updated_at: Optional[Any],
        evaluated_by_label:  str,
        job_id:              Optional[str],
        judgement_criteria:  List[str],
        analysis_type:       str,
        analysis_id:         str,
    ) -> Tuple[int, int]:
        """
        Row-batch evaluation. Same shape as Stage 2 with telemetry hooks
        added — every batched call is recorded in the token tracker with
        call_type="row_batch" and a batch_call_id shared by all matched
        verdicts.
        """
        async with sem:
            batch_call_id = new_batch_call_id()

            rows_by_id: Dict[str, Dict[str, Any]] = {}
            for r in batch:
                row_id = r.get("detection_control_id")
                if row_id:
                    rows_by_id[row_id] = r

            if len(rows_by_id) != len(batch):
                log.warning(
                    "Batch for question %s has rows missing detection_control_id "
                    "(%d ids for %d rows). Falling back to single-row evaluation.",
                    question_id, len(rows_by_id), len(batch),
                )
                return await self._fallback_batch_to_single(
                    llm=llm,
                    review_id=review_id,
                    criterion_id=criterion_id,
                    question_id=question_id,
                    question_text=question_text,
                    scope=scope,
                    single_row_builder=single_row_builder,
                    rows=batch,
                    document_updated_at=document_updated_at,
                    evaluated_by_label=evaluated_by_label,
                    job_id=job_id,
                    judgement_criteria=judgement_criteria,
                    analysis_type=analysis_type,
                    analysis_id=analysis_id,
                    reason="missing_row_ids",
                )

            try:
                user_prompt = batch_builder(
                    question_id=question_id,
                    question_text=question_text,
                    rows=batch,
                    judgement_criteria=judgement_criteria,
                )

                response = await llm.complete(
                    messages=[
                        LLMMessage(role="system", content=SYSTEM_PROMPT),
                        LLMMessage(role="user",   content=user_prompt),
                    ],
                    max_tokens=BATCH_MAX_TOKENS,
                    temperature=0.0,
                    response_schema=BATCH_VERDICT_SCHEMA,
                    timeout_seconds=240.0,
                )

                if response.parsed_json is None:
                    log.warning(
                        "Batch for question %s: LLM returned no structured "
                        "output. Falling back to single-row for all %d rows.",
                        question_id, len(batch),
                    )
                    await self.tracker.record_call(
                        review_id=review_id,
                        record=CallRecord(
                            call_type="row_batch",
                            question_ids=[question_id],
                            row_count=len(batch),
                            provider=llm.provider,
                            model=llm.model,
                            tokens_in=response.tokens_in,
                            tokens_out=response.tokens_out,
                            latency_ms=response.latency_ms,
                            batch_call_id=batch_call_id,
                            finish_reason=(response.raw_metadata or {}).get("finish_reason"),
                        ),
                    )
                    return await self._fallback_batch_to_single(
                        llm=llm,
                        review_id=review_id,
                        criterion_id=criterion_id,
                        question_id=question_id,
                        question_text=question_text,
                        scope=scope,
                        single_row_builder=single_row_builder,
                        rows=batch,
                        document_updated_at=document_updated_at,
                        evaluated_by_label=evaluated_by_label,
                        job_id=job_id,
                        judgement_criteria=judgement_criteria,
                        analysis_type=analysis_type,
                        analysis_id=analysis_id,
                        reason="no_structured_output",
                    )

            except LLMError as e:
                log.warning(
                    "Batch for question %s: LLM error: %s. Falling back to "
                    "single-row for all %d rows.",
                    question_id, e, len(batch),
                )
                await self.tracker.record_call(
                    review_id=review_id,
                    record=CallRecord(
                        call_type="row_batch",
                        question_ids=[question_id],
                        row_count=len(batch),
                        provider=llm.provider,
                        model=llm.model,
                        tokens_in=0,
                        tokens_out=0,
                        latency_ms=0,
                        batch_call_id=batch_call_id,
                        finish_reason="error",
                    ),
                )
                return await self._fallback_batch_to_single(
                    llm=llm,
                    review_id=review_id,
                    criterion_id=criterion_id,
                    question_id=question_id,
                    question_text=question_text,
                    scope=scope,
                    single_row_builder=single_row_builder,
                    rows=batch,
                    document_updated_at=document_updated_at,
                    evaluated_by_label=evaluated_by_label,
                    job_id=job_id,
                    judgement_criteria=judgement_criteria,
                    analysis_type=analysis_type,
                    analysis_id=analysis_id,
                    reason="llm_error",
                )
            except Exception:
                log.exception(
                    "Batch for question %s: unexpected error. Falling back "
                    "to single-row for all %d rows.",
                    question_id, len(batch),
                )
                await self.tracker.record_call(
                    review_id=review_id,
                    record=CallRecord(
                        call_type="row_batch",
                        question_ids=[question_id],
                        row_count=len(batch),
                        provider=llm.provider,
                        model=llm.model,
                        tokens_in=0,
                        tokens_out=0,
                        latency_ms=0,
                        batch_call_id=batch_call_id,
                        finish_reason="error",
                    ),
                )
                return await self._fallback_batch_to_single(
                    llm=llm,
                    review_id=review_id,
                    criterion_id=criterion_id,
                    question_id=question_id,
                    question_text=question_text,
                    scope=scope,
                    single_row_builder=single_row_builder,
                    rows=batch,
                    document_updated_at=document_updated_at,
                    evaluated_by_label=evaluated_by_label,
                    job_id=job_id,
                    judgement_criteria=judgement_criteria,
                    analysis_type=analysis_type,
                    analysis_id=analysis_id,
                    reason="unexpected_error",
                )

            # Match verdicts to rows.
            verdicts_array = response.parsed_json.get("verdicts", []) or []

            matched_row_ids: set = set()
            succeeded = 0
            failed = 0

            n_matched = 0
            for v in verdicts_array:
                rid = v.get("row_id")
                if rid and rid in rows_by_id and rid not in matched_row_ids:
                    n_matched += 1

            # Record the batched call in telemetry with the matched-row count
            # so per-row token attribution is meaningful.
            await self.tracker.record_call(
                review_id=review_id,
                record=CallRecord(
                    call_type="row_batch",
                    question_ids=[question_id],
                    row_count=n_matched or len(batch),
                    provider=llm.provider,
                    model=llm.model,
                    tokens_in=response.tokens_in,
                    tokens_out=response.tokens_out,
                    latency_ms=response.latency_ms,
                    batch_call_id=batch_call_id,
                    finish_reason=(response.raw_metadata or {}).get("finish_reason"),
                ),
            )

            if n_matched > 0:
                per_row_tokens_in  = response.tokens_in  // n_matched
                per_row_tokens_out = response.tokens_out // n_matched
                remainder_in  = response.tokens_in  - per_row_tokens_in  * n_matched
                remainder_out = response.tokens_out - per_row_tokens_out * n_matched
                per_row_latency_ms = response.latency_ms
            else:
                per_row_tokens_in = per_row_tokens_out = 0
                remainder_in = remainder_out = 0
                per_row_latency_ms = 0

            remaining_to_persist = n_matched
            for v in verdicts_array:
                rid = v.get("row_id")
                if not rid or rid not in rows_by_id:
                    log.warning(
                        "Batch for question %s: unknown row_id %r in verdict; discarding.",
                        question_id, rid,
                    )
                    continue
                if rid in matched_row_ids:
                    log.warning(
                        "Batch for question %s: duplicate row_id %r; keeping first.",
                        question_id, rid,
                    )
                    continue

                row = rows_by_id[rid]
                is_last = remaining_to_persist == 1

                ok = await self._persist_verdict_from_batch(
                    review_id=review_id,
                    criterion_id=criterion_id,
                    question_id=question_id,
                    scope=scope,
                    row=row,
                    verdict_dict=v,
                    document_updated_at=document_updated_at,
                    evaluated_by_label=evaluated_by_label,
                    analysis_type=analysis_type,
                    analysis_id=analysis_id,
                    batch_call_id=batch_call_id,
                    tokens_in=per_row_tokens_in + (remainder_in if is_last else 0),
                    tokens_out=per_row_tokens_out + (remainder_out if is_last else 0),
                    latency_ms=per_row_latency_ms,
                    job_id=job_id,
                )
                if ok:
                    succeeded += 1
                    matched_row_ids.add(rid)
                    remaining_to_persist -= 1
                else:
                    failed += 1

            unmatched = [
                r for rid, r in rows_by_id.items()
                if rid not in matched_row_ids
            ]
            if unmatched:
                log.warning(
                    "Batch for question %s: %d of %d rows unmatched after "
                    "batch response; retrying individually.",
                    question_id, len(unmatched), len(batch),
                )
                retry_s, retry_f = await self._fallback_batch_to_single(
                    llm=llm,
                    review_id=review_id,
                    criterion_id=criterion_id,
                    question_id=question_id,
                    question_text=question_text,
                    scope=scope,
                    single_row_builder=single_row_builder,
                    rows=unmatched,
                    document_updated_at=document_updated_at,
                    evaluated_by_label=evaluated_by_label,
                    job_id=job_id,
                    judgement_criteria=judgement_criteria,
                    analysis_type=analysis_type,
                    analysis_id=analysis_id,
                    reason="unmatched_in_batch_response",
                )
                succeeded += retry_s
                failed    += retry_f

            return succeeded, failed

    async def _fallback_batch_to_single(
        self,
        *,
        llm:                 LLMClient,
        review_id:           str,
        criterion_id:        str,
        question_id:         str,
        question_text:       str,
        scope:               str,
        single_row_builder:  Callable[..., str],
        rows:                List[Dict[str, Any]],
        document_updated_at: Optional[Any],
        evaluated_by_label:  str,
        job_id:              Optional[str],
        judgement_criteria:  List[str],
        analysis_type:       str,
        analysis_id:         str,
        reason:              str,
    ) -> Tuple[int, int]:
        """
        Retry a row-batch (or its unmatched subset) via the single-row
        path. Call type is tagged row_batch_fallback in telemetry.
        """
        log.info(
            "Falling back to single-row evaluation for question %s (%d rows, reason=%s)",
            question_id, len(rows), reason,
        )
        sem = asyncio.Semaphore(_max_concurrency())
        tasks = [
            self._evaluate_one_row(
                sem=sem,
                llm=llm,
                review_id=review_id,
                criterion_id=criterion_id,
                question_id=question_id,
                question_text=question_text,
                scope=scope,
                builder=single_row_builder,
                row=row,
                document_updated_at=document_updated_at,
                evaluated_by_label=evaluated_by_label,
                job_id=job_id,
                judgement_criteria=judgement_criteria,
                analysis_type=analysis_type,
                analysis_id=analysis_id,
                call_type_override="row_batch_fallback",
            )
            for row in rows
        ]
        results = await asyncio.gather(*tasks, return_exceptions=False)
        succeeded = sum(1 for ok in results if ok)
        failed    = len(results) - succeeded
        return succeeded, failed

    async def _persist_verdict_from_batch(
        self,
        *,
        review_id:           str,
        criterion_id:        str,
        question_id:         str,
        scope:               str,
        row:                 Dict[str, Any],
        verdict_dict:        Dict[str, Any],
        document_updated_at: Optional[Any],
        evaluated_by_label:  str,
        analysis_type:       str,
        analysis_id:         str,
        batch_call_id:       str,
        tokens_in:           int,
        tokens_out:          int,
        latency_ms:          int,
        job_id:              Optional[str],
    ) -> bool:
        """
        Persist one verdict from a row-batch response. Same shape as
        Stage 2, with batch_call_id threaded through to upsert_result.
        """
        row_key_str = self._build_row_key(scope, row)

        verdict   = verdict_dict.get("verdict")
        rationale = verdict_dict.get("rationale", "")
        refs_raw  = verdict_dict.get("references", []) or []

        if not verdict:
            log.warning(
                "Batch verdict for row %s (question %s) missing verdict field",
                row_key_str, question_id,
            )
            if job_id:
                await self.job_service.increment_progress(job_id, failed=1)
            return False

        refs = [
            {
                "entity_type": r.get("entityType") or r.get("entity_type"),
                "entity_id":   r.get("entityId")   or r.get("entity_id"),
            }
            for r in refs_raw
            if r.get("entityType") or r.get("entity_type")
        ]

        content_hash = row.get("content_hash") if scope == "whole_document" else None

        try:
            await self.result_service.upsert_result(
                review_id=review_id,
                criterion_id=criterion_id,
                question_id=question_id,
                row_key=row_key_str,
                verdict=verdict,
                rationale=rationale,
                references=refs,
                snapshot=row.get("snapshot", {}) or {},
                document_updated_at=document_updated_at if scope == "whole_document" else None,
                content_hash=content_hash,
                evaluated_by=evaluated_by_label,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                latency_ms=latency_ms,
                analysis_type=analysis_type,
                analysis_id=analysis_id,
                batch_call_id=batch_call_id,
            )
            return True
        except Exception:
            log.exception(
                "Row %s for question %s: persist failed for batched verdict",
                row_key_str, question_id,
            )
            if job_id:
                await self.job_service.increment_progress(job_id, failed=1)
            return False

    # ── Per-row execution (baseline path, telemetry hooks added) ─────────────

    async def _evaluate_one_row(
        self,
        *,
        sem:                 asyncio.Semaphore,
        llm:                 LLMClient,
        review_id:           str,
        criterion_id:        str,
        question_id:         str,
        question_text:       str,
        scope:               str,
        builder:             Any,
        row:                 Dict[str, Any],
        document_updated_at: Optional[Any],
        evaluated_by_label:  str,
        job_id:              Optional[str],
        judgement_criteria:  Optional[List[str]] = None,
        analysis_type:       Optional[str]       = None,
        analysis_id:         Optional[str]       = None,
        call_type_override:  Optional[str]       = None,
    ) -> bool:
        """
        Evaluate one row via the single-row path. Returns True on success.

        call_type_override:
            Normally telemetry tags calls made here as "single" (LLM) or
            "deterministic" (deterministic verdict). Callers coming from
            a fallback path pass "row_batch_fallback" or
            "multi_question_fallback" so the cost report can distinguish
            "call that started on the single-row path" from "call that
            landed here after a batch failure".
        """
        async with sem:
            row_key_str = self._build_row_key(scope, row)

            # Deterministic fast path
            deterministic = try_deterministic_verdict(question_id, scope, row)
            if deterministic is None:
                deterministic = try_fmea_deterministic_verdict(question_id, scope, row)

            if deterministic is not None:
                verdict, rationale, refs = deterministic
                if question_id.startswith("F-"):
                    evaluator_label = "deterministic:fmea-builtin"
                else:
                    evaluator_label = "deterministic:iso26262-table-4"

                try:
                    await self.result_service.upsert_result(
                        review_id=review_id,
                        criterion_id=criterion_id,
                        question_id=question_id,
                        row_key=row_key_str,
                        verdict=verdict,
                        rationale=rationale,
                        references=refs,
                        snapshot=row.get("snapshot", {}) or {},
                        document_updated_at=None,
                        content_hash=None,
                        evaluated_by=evaluator_label,
                        tokens_in=0,
                        tokens_out=0,
                        latency_ms=0,
                        analysis_type=analysis_type,
                        analysis_id=analysis_id,
                    )
                    # Deterministic telemetry — recorded as "deterministic"
                    # regardless of override so cost analysis can filter these
                    # out cleanly from LLM calls.
                    await self.tracker.record_call(
                        review_id=review_id,
                        record=CallRecord(
                            call_type="deterministic",
                            question_ids=[question_id],
                            row_count=1,
                            provider="",
                            model="",
                            tokens_in=0,
                            tokens_out=0,
                            latency_ms=0,
                        ),
                    )
                    return True
                except Exception:
                    log.exception(
                        "Row %s for deterministic question %s: persist failed",
                        row_key_str, question_id,
                    )
                    if job_id:
                        await self.job_service.increment_progress(job_id, failed=1)
                    return False

            # LLM path
            if builder is None:
                log.error(
                    "Row %s for question %s: no LLM builder registered for "
                    "analysis_type/scope, and deterministic fast path declined "
                    "this row. Configuration error.",
                    row_key_str, question_id,
                )
                if job_id:
                    await self.job_service.increment_progress(job_id, failed=1)
                return False

            try:
                user_prompt = builder(
                    question_id=question_id,
                    question_text=question_text,
                    row=row,
                    judgement_criteria=judgement_criteria,
                )

                response = await llm.complete(
                    messages=[
                        LLMMessage(role="system", content=SYSTEM_PROMPT),
                        LLMMessage(role="user",   content=user_prompt),
                    ],
                    max_tokens=MAX_TOKENS,
                    temperature=0.0,
                    response_schema=VERDICT_SCHEMA,
                )

                if response.parsed_json is None:
                    log.warning(
                        "Row %s for question %s: LLM returned no structured output",
                        row_key_str, question_id,
                    )
                    if job_id:
                        await self.job_service.increment_progress(job_id, failed=1)
                    # Record the wasted call so cost telemetry stays accurate.
                    await self.tracker.record_call(
                        review_id=review_id,
                        record=CallRecord(
                            call_type=call_type_override or "single",
                            question_ids=[question_id],
                            row_count=1,
                            provider=llm.provider,
                            model=llm.model,
                            tokens_in=response.tokens_in,
                            tokens_out=response.tokens_out,
                            latency_ms=response.latency_ms,
                            finish_reason=(response.raw_metadata or {}).get("finish_reason"),
                        ),
                    )
                    return False

                verdict   = response.parsed_json.get("verdict")
                rationale = response.parsed_json.get("rationale", "")
                refs_raw  = response.parsed_json.get("references", []) or []

                refs = [
                    {
                        "entity_type": r.get("entityType") or r.get("entity_type"),
                        "entity_id":   r.get("entityId")   or r.get("entity_id"),
                    }
                    for r in refs_raw
                    if r.get("entityType") or r.get("entity_type")
                ]

                content_hash = row.get("content_hash") if scope == "whole_document" else None

                await self.result_service.upsert_result(
                    review_id=review_id,
                    criterion_id=criterion_id,
                    question_id=question_id,
                    row_key=row_key_str,
                    verdict=verdict,
                    rationale=rationale,
                    references=refs,
                    snapshot=row.get("snapshot", {}) or {},
                    document_updated_at=document_updated_at if scope == "whole_document" else None,
                    content_hash=content_hash,
                    evaluated_by=evaluated_by_label,
                    tokens_in=response.tokens_in,
                    tokens_out=response.tokens_out,
                    latency_ms=response.latency_ms,
                    analysis_type=analysis_type,
                    analysis_id=analysis_id,
                )
                # Successful LLM call — telemetry
                await self.tracker.record_call(
                    review_id=review_id,
                    record=CallRecord(
                        call_type=call_type_override or "single",
                        question_ids=[question_id],
                        row_count=1,
                        provider=llm.provider,
                        model=llm.model,
                        tokens_in=response.tokens_in,
                        tokens_out=response.tokens_out,
                        latency_ms=response.latency_ms,
                        finish_reason=(response.raw_metadata or {}).get("finish_reason"),
                    ),
                )
                return True

            except LLMError as e:
                log.warning(
                    "Row %s for question %s: LLM error: %s",
                    row_key_str, question_id, e,
                )
                if job_id:
                    await self.job_service.increment_progress(job_id, failed=1)
                await self.tracker.record_call(
                    review_id=review_id,
                    record=CallRecord(
                        call_type=call_type_override or "single",
                        question_ids=[question_id],
                        row_count=1,
                        provider=llm.provider,
                        model=llm.model,
                        tokens_in=0,
                        tokens_out=0,
                        latency_ms=0,
                        finish_reason="error",
                    ),
                )
                return False
            except Exception:
                log.exception(
                    "Row %s for question %s: unexpected error",
                    row_key_str, question_id,
                )
                if job_id:
                    await self.job_service.increment_progress(job_id, failed=1)
                return False

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _build_row_key(scope: str, row: Dict[str, Any]) -> str:
        if scope == "per_hazard":
            return rowkey.hazard_key(row["row_key_id"])
        if scope == "per_scenario":
            return rowkey.scenario_key(row["row_key_id"])
        if scope == "per_risk_assessment":
            return rowkey.assessment_key(row["row_key_id_a"], row["row_key_id_b"])
        if scope == "per_safety_goal":
            return rowkey.safety_goal_key(row["row_key_id"])
        if scope == "per_row":
            return rowkey.per_row_key(row["row_key_id"])
        if scope == "per_component":
            return rowkey.component_key(row["row_key_id"])
        if scope == "whole_document":
            return rowkey.whole_document_key()
        raise ValueError(f"Cannot build row_key for unknown scope: {scope!r}")

    @staticmethod
    async def _load_rows_for_scope(loader, scope: str):
        # HARA scopes
        if scope == "per_hazard":
            return await loader.load_per_hazard_rows(), None
        if scope == "per_scenario":
            return await loader.load_per_scenario_rows(), None
        if scope == "per_risk_assessment":
            return await loader.load_per_risk_assessment_rows(), None
        if scope == "per_safety_goal":
            return await loader.load_per_safety_goal_rows(), None
        # FMEA scopes
        if scope == "per_row":
            return await loader.load_per_row_rows(), None
        if scope == "per_component":
            return await loader.load_per_component_rows(), None
        # Cross-analysis
        if scope == "whole_document":
            row = await loader.load_whole_document_row()
            return [row], row.get("hara_updated_at") or row.get("document_updated_at")
        raise ValueError(f"Unknown scope: {scope!r}")

    async def _lookup_review(self, review_id: str) -> dict:
        if not ObjectId.is_valid(review_id):
            raise HTTPException(status_code=400, detail="Invalid review id")
        review = await self.db["verification_reviews"].find_one({"_id": ObjectId(review_id)})
        if not review:
            raise HTTPException(status_code=404, detail="Verification review not found")
        return review

    async def _lookup_question(
        self,
        review_id:   str,
        question_id: str,
    ) -> Tuple[dict, dict, dict]:
        review = await self._lookup_review(review_id)
        for c in review.get("criteria", []):
            for q in c.get("questions", []):
                if q.get("question_id") == question_id:
                    return review, c, q
        raise HTTPException(
            status_code=404,
            detail=f"Question {question_id} not found in review {review_id}",
        )