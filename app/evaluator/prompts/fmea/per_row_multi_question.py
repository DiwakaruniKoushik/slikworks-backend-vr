# app/evaluator/prompts/fmea/per_row_multi_question.py

"""
Multi-question prompt builder for FMEA `per_row` scope.

One LLM call evaluates a SINGLE row against MULTIPLE questions — the
inverse of per_row_batch.py (which sends N rows for ONE question). This
amortizes the row context (Component → FM → Effect → Cause → DC chain
plus all ratings and rationales) across multiple questions, since each
per-question call would otherwise re-send the same expensive row block.

Covered questions (subset of per_row.py's LLM questions):
    F-1.3 — derivation of prevention/detection/mitigation measures
    F-2.2 — consequence evaluation
    F-3.2 — systematic fault identification

F-3.1 is deliberately EXCLUDED from the multi-question batch:
    - F-3.1 has a fmea_type guard (System/SW FMEAs get forced n/a via a
      stripped-down prompt). Mixing that guard into a multi-question batch
      would require the LLM to switch modes mid-prompt ("for these 3
      questions do full evaluation; for F-3.1 return n/a unless HW"). That
      is a fragile prompt on the same slow provider that already can't
      handle its current load.
    - F-3.1 stays on the single-row LLM path (per_row.py) with its guard
      intact.

Design vs. per_row_batch.py:
    - Reuses PER_ROW_CONVENTIONS from per_row.py so evaluation conventions
      cannot diverge across the three builders (single / row-batch /
      multi-question).
    - Question guidance blocks (QUESTION_GUIDANCE from per_row.py) are
      concatenated after the shared row block, each prefixed with a
      "── QUESTION F-X.Y ──" header so the LLM can visually parse where
      each question begins.
    - Judgement criteria are passed as a dict keyed by question_id; each
      question's criteria block is rendered next to that question's
      guidance.
    - Each verdict in the response MUST carry a `question_id` field so
      the evaluator can match verdicts back to their input questions.
      Order-independent matching is intentional — some LLMs reorder
      outputs, especially under structured decoding pressure.

Row identification:
    The row is identified by its detection_control_id, shown once at the
    top of the prompt. All references in verdicts should cite that row
    (typically via entity_type="detection_control", entity_id=<the id>).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from app.evaluator.prompts.base import wrap_user_prompt
from app.evaluator.prompts.fmea.per_row import (
    PER_ROW_CONVENTIONS,
    QUESTION_GUIDANCE,
)


# ── Questions covered by this builder ────────────────────────────────────────
#
# The orchestrator uses this constant to know which per_row LLM questions
# get grouped into a multi-question batch. Any per_row LLM question NOT in
# this set stays on the single-row LLM path.
#
# F-3.1 is excluded — see module docstring.

MULTI_QUESTION_IDS: List[str] = ["F-1.3", "F-2.2", "F-3.2"]


# ── Row block rendering (shared shape with per_row.py) ───────────────────────
#
# Same layout as per_row.py's data block — a per-row builder and a
# multi-question builder should present the same row data in the same
# shape, differing only in how many questions follow.

def _render_row_block(row: Dict[str, Any]) -> str:
    """
    Render the single row's data block. This is the same shape used by
    the single-row per_row.py builder, so the LLM sees an identical row
    presentation regardless of which builder produced the prompt.
    """
    def _show(v: Any) -> str:
        if v is None:
            return "(missing)"
        s = str(v).strip()
        return s if s else "(empty)"

    # Safety measures block — inline names for clarity
    sm_ids   = row.get("safety_measure_ids") or []
    sm_names = row.get("safety_measure_names") or []
    if sm_ids:
        sm_lines = [
            f"    - {sm_id}: {name}"
            for sm_id, name in zip(sm_ids, sm_names)
        ]
        sm_block = "\n".join(sm_lines)
    else:
        sm_block = "    (no safety measures linked to this detection control)"

    return f"""\
FMEA CONTEXT:
  FMEA type:    {row.get('fmea_type') or '—'}
  Row number:   {row.get('row_number') or '—'}

────────────────────────────────────────────────────────────────────
ROW IDENTIFIER (use for references[]):
  detection_control_id: {row.get('detection_control_id') or '—'}

────────────────────────────────────────────────────────────────────
COMPONENT:
  id:          {row.get('component_id') or '—'}
  name:        {row.get('component_name') or '—'}
  type:        {row.get('component_type') or '—'}

FAILURE MODE:
  id:          {row.get('failure_mode_id') or '—'}
  name:        {row.get('failure_mode') or '—'}
  description: {_show(row.get('failure_mode_description'))}

EFFECT (drives severity):
  id:                 {row.get('effect_id') or '—'}
  system_effect_id:   {row.get('system_effect_id') or '—'}
  system_effect_name: {row.get('system_effect_name') or '—'}
  severity:           {_show(row.get('severity'))}
  severity_rationale: {_show(row.get('severity_rationale'))}

CAUSE (drives occurrence):
  id:                          {row.get('cause_id') or '—'}
  description:                 {_show(row.get('cause_description'))}
  occurrence:                  {_show(row.get('occurrence'))}
  design_prevention_control:   {_show(row.get('design_prevention_control'))}
    (NOTE: design_prevention_control serves as the occurrence rationale
     in SLIKWORKS — Cause has no separate occurrence_rationale field.)

DETECTION CONTROL (drives detectability):
  id:                          {row.get('detection_control_id') or '—'}
  name:                        {_show(row.get('detection_control_name'))}
  safety_measures (by id and name):
{sm_block}
  detectability:               {_show(row.get('detectability'))}
  detectability_rationale:     {_show(row.get('detectability_rationale'))}

RISK:
  rpn:                  {_show(row.get('rpn'))}
  action_priority:      {_show(row.get('action_priority'))}
  status:               {_show(row.get('status'))}
  recommended_action:   {_show(row.get('recommended_action'))}
"""


# ── Per-question block rendering ─────────────────────────────────────────────

def _render_question_block(
    question_id:        str,
    question_text:      str,
    judgement_criteria: Optional[List[str]],
) -> str:
    """
    Render one question's block: header, question text, evaluation focus
    (from QUESTION_GUIDANCE), and judgement criteria (if provided).

    Question guidance is imported from per_row.py verbatim — the same
    evaluation focus applies whether the question is evaluated alone or
    in a multi-question batch.
    """
    parts: List[str] = []

    parts.append(f"──────────────── QUESTION {question_id} ────────────────")
    parts.append(f"QUESTION TEXT: {question_text}")

    guidance = QUESTION_GUIDANCE.get(question_id, "").strip()
    if guidance:
        parts.append("")
        parts.append(guidance)

    if judgement_criteria:
        parts.append("")
        parts.append(f"JUDGEMENT CRITERIA for {question_id}:")
        for c in judgement_criteria:
            parts.append(f"  - {c}")

    return "\n".join(parts)


# ── Builder ──────────────────────────────────────────────────────────────────

def build_multi_question_user_prompt(
    *,
    row:                Dict[str, Any],
    questions:          List[Dict[str, Any]],
    judgement_criteria_by_qid: Optional[Dict[str, List[str]]] = None,
) -> str:
    """
    Build the user prompt for evaluating ONE row against MULTIPLE
    per_row questions in a single LLM call.

    Args:
        row:       The per_row data dict (as produced by
                   FmeaDataLoader.load_per_row_rows()).
        questions: List of question dicts, each with keys:
                       - "question_id" (str, e.g. "F-1.3")
                       - "question_text" (str, the template text)
                   Order in the list determines the display order in the
                   prompt but does NOT constrain response order — the LLM
                   may emit verdicts in any order and the caller matches
                   by question_id.
        judgement_criteria_by_qid:
                   Optional dict mapping question_id → list of criteria
                   bullets. Missing keys / None → no criteria block for
                   that question (LLM falls back to guidance + question
                   text).

    Returns:
        A user prompt string. The prompt asks the LLM for an array of
        verdicts (one per question), each tagged with the question_id.

    Raises:
        ValueError: if questions is empty, or if any question dict is
        missing question_id / question_text. Empty questions is a bug —
        the orchestrator should not invoke this builder without any
        questions to evaluate.
    """
    if not questions:
        raise ValueError(
            "build_multi_question_user_prompt called with empty questions "
            "list. The evaluator should skip empty groups, not invoke the "
            "builder."
        )

    # Validate question dicts up front — a missing question_id would
    # produce an unmatched verdict later, so fail fast here.
    for q in questions:
        if not q.get("question_id") or not q.get("question_text"):
            raise ValueError(
                f"question dict is missing question_id or question_text: {q!r}"
            )

    criteria_by_qid = judgement_criteria_by_qid or {}

    # Assemble the prompt in three parts:
    #   1) Header + conventions (shared per_row conventions)
    #   2) The row block (shown ONCE — the whole point of this builder)
    #   3) The question blocks (one per question, each with its own
    #      guidance and criteria)

    question_ids = [q["question_id"] for q in questions]
    question_id_list = ", ".join(question_ids)

    header = f"""\
{PER_ROW_CONVENTIONS}

────────────────────────────────────────────────────────────────────
MULTI-QUESTION EVALUATION: 1 ROW × {len(questions)} QUESTIONS

You are evaluating a SINGLE form-sheet row against {len(questions)}
independent questions in one call. The row is shown ONCE below,
followed by each question with its own evaluation focus and criteria.

Questions to evaluate: {question_id_list}

RESPONSE SHAPE — CRITICAL:
Return exactly {len(questions)} verdicts in a "verdicts" array. Each
verdict MUST carry a "question_id" field matching the question it
evaluates (e.g. "F-1.3"). Response order does not matter — the caller
matches verdicts to questions by question_id. Every question_id above
must appear in exactly one verdict; no skipping, no duplicates.

QUESTIONS ARE INDEPENDENT:
Each question asks about a different aspect of this row. Evaluate each
one against its own criteria and guidance. Do not let one question's
verdict influence another. Do not reuse rationale text — each rationale
must speak to its own question's evaluation focus.

The row is shown once; each question's guidance follows.
"""

    row_block = f"""\
────────────────────────────────────────────────────────────────────
ROW:

{_render_row_block(row)}
"""

    # Render each question block. wrap_user_prompt already appends the
    # criteria for a SINGLE question, so we don't use it here — we render
    # per-question criteria inline instead so each question's block is
    # self-contained.
    question_blocks: List[str] = []
    for q in questions:
        qid           = q["question_id"]
        qtext         = q["question_text"]
        qcriteria     = criteria_by_qid.get(qid)
        question_blocks.append(_render_question_block(qid, qtext, qcriteria))

    questions_section = "\n\n".join(question_blocks)

    data_block = f"""\
{header}
{row_block}
────────────────────────────────────────────────────────────────────
QUESTIONS:

{questions_section}
"""

    # NOTE on wrap_user_prompt usage:
    # The single-row and row-batch builders use wrap_user_prompt to append
    # a single question's text + criteria after the data block. Here the
    # multi-question prompt already embeds every question's text + criteria
    # INSIDE the data block (each question has its own block), so we call
    # wrap_user_prompt with a placeholder question_id/text and no criteria.
    # The rubric appended by wrap_user_prompt still applies — but for the
    # multi-question path we want the multi-question rubric instead of the
    # single-verdict rubric. The service layer handles this by passing the
    # MULTI_QUESTION_VERDICT_SCHEMA to the LLM client, which enforces the
    # verdicts-array shape; the rubric text is prepended by the caller
    # (service.py) via the system prompt or via a wrapper. Kept explicit
    # here so future maintainers see the intent.
    return wrap_user_prompt(
        question_id="MULTI",
        question_text=(
            f"Multi-question evaluation: {question_id_list} against a single row."
        ),
        data_block=data_block,
        judgement_criteria=None,  # criteria already embedded per-question above
    )