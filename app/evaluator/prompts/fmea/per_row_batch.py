# app/evaluator/prompts/fmea/per_row_batch.py

"""
Batched prompt builder for FMEA `per_row` scope.

Handles the same LLM-evaluated per-row questions as per_row.py, but
processes multiple rows in a single LLM call to amortize fixed
overhead (system prompt, question text, criteria, rubric) across
many rows.

Covered questions (same as per_row.py):
    F-1.3 — derivation of prevention/detection/mitigation measures
    F-2.2 — consequence evaluation
    F-3.1 — quantitative data for HW architectural metrics
            (System/SW FMEAs: forced n/a for all rows in the batch)
    F-3.2 — systematic fault identification

The single-row builder in per_row.py remains registered and is used:
    - When EVAL_BATCH_SIZE == 1 (batching disabled)
    - As the fallback for partial batch failures (LLM returned fewer
      verdicts than rows sent → the missing rows retry individually)

Design:
    - Reuses PER_ROW_CONVENTIONS + QUESTION_GUIDANCE from per_row.py
      via import, so the two builders can never diverge on evaluation
      focus or citation conventions.
    - Row data blocks are numbered ("── ROW 1 ──", "── ROW 2 ──", ...)
      so the LLM can produce verdicts in the same order it saw the rows,
      even though verdicts are matched back by row_id, not position.
    - Each verdict in the response must carry a `row_id` field so the
      evaluator can match verdicts to the input rows. Order-independent
      matching is intentional — some LLMs reorder outputs.
    - Rationales stay row-specific. The batch prompt is asking the LLM
      to evaluate each row on its own merits; it is NOT asking the LLM
      to compare rows against each other (that's F-3.6's territory, now
      whole_document scope).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from app.evaluator.prompts.base import wrap_user_prompt
from app.evaluator.prompts.fmea.per_row import (
    PER_ROW_CONVENTIONS,
    QUESTION_GUIDANCE,
)


# ── F-3.1 fmea_type guard for batched evaluation ─────────────────────────────
#
# In single-row mode, the F-3.1 builder short-circuits System/SW rows with
# a "return n/a" prompt. In batched mode, all rows in a batch share the same
# fmea_type (fmea_type is a document-level property, not a per-row property),
# so we can make the guard decision at batch level: if the batch is System
# or SW, return an all-n/a prompt for the whole batch.

def _build_f31_batch_na_prompt(rows: List[Dict[str, Any]], fmea_type: str) -> str:
    """
    Build the F-3.1 batch prompt for System/SW FMEAs. Every row in the
    batch must receive an n/a verdict. Kept in one prompt (not
    short-circuited in service.py) so the LLM's structured response
    goes through the same batched schema as HW rows.
    """
    type_label = "System" if fmea_type == "system" else "Software"

    row_ids = [r.get("detection_control_id") or "" for r in rows]
    row_id_lines = "\n".join(
        f"  - Row {r.get('row_number') or '—'}: detection_control_id = {rid}"
        for r, rid in zip(rows, row_ids)
    )

    return f"""\
THIS IS A FORCED n/a EVALUATION FOR EVERY ROW IN THIS BATCH.

The current FMEA is a {type_label} FMEA. ISO 26262 §8.4.3.1 concerns the
quantitative data needed to support hardware architectural metrics and
random hardware failure evaluation per ISO 26262-5. This question is
HW-FMEA-specific:

  - System FMEAs aggregate quantitative inputs from the underlying HW
    FMEAs; quantitative HW-failure evaluation belongs in those HW FMEAs.
  - SW FMEAs concern systematic software faults, not random hardware
    failures, so rate-based quantitative evaluation does not apply.

Return exactly {len(rows)} verdicts, ONE PER ROW LISTED BELOW, in the
following shape:

  {{
    "verdicts": [
      {{
        "row_id": "<detection_control_id from the row>",
        "verdict": "n/a",
        "rationale": "Not applicable to {type_label} FMEA — random hardware failure quantification per ISO 26262-5 is HW-FMEA-specific.",
        "references": [{{"entityType": "detection_control", "entityId": "<detection_control_id>"}}]
      }},
      ... (one per row) ...
    ]
  }}

Rows to include in the response (use these exact detection_control_id
values as row_id in each verdict):

{row_id_lines}
"""


# ── Batch data block rendering ───────────────────────────────────────────────
#
# Each row is rendered as a compact block with all the fields the LLM needs
# to make its judgement. Field names and layout match per_row.py's data block
# for consistency — a per-row evaluator prompt and a batch evaluator prompt
# should present the SAME row data in the SAME shape, differing only in
# quantity.

def _render_row_block(row: Dict[str, Any], index_1based: int) -> str:
    """
    Render one row of a batch. Uses the same layout as per_row.py's
    build_user_prompt data block. Prefixes with "── ROW N ──" so the
    LLM can visually parse where each row begins.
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
            f"      - {sm_id}: {name}"
            for sm_id, name in zip(sm_ids, sm_names)
        ]
        sm_block = "\n".join(sm_lines)
    else:
        sm_block = "      (no safety measures linked to this detection control)"

    return f"""\
──────────────── ROW {index_1based} ────────────────
  Row number:              {row.get('row_number') or '—'}
  detection_control_id:    {row.get('detection_control_id') or '—'}
    (this is the row_id you MUST use for this row's verdict)

  COMPONENT:
    id:                    {row.get('component_id') or '—'}
    name:                  {row.get('component_name') or '—'}
    type:                  {row.get('component_type') or '—'}

  FAILURE MODE:
    id:                    {row.get('failure_mode_id') or '—'}
    name:                  {row.get('failure_mode') or '—'}
    description:           {_show(row.get('failure_mode_description'))}

  EFFECT (drives severity):
    id:                    {row.get('effect_id') or '—'}
    system_effect_id:      {row.get('system_effect_id') or '—'}
    system_effect_name:    {row.get('system_effect_name') or '—'}
    severity:              {_show(row.get('severity'))}
    severity_rationale:    {_show(row.get('severity_rationale'))}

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
    rpn:                         {_show(row.get('rpn'))}
    action_priority:             {_show(row.get('action_priority'))}
    status:                      {_show(row.get('status'))}
    recommended_action:          {_show(row.get('recommended_action'))}
"""


# ── Builder ──────────────────────────────────────────────────────────────────

def build_batch_user_prompt(
    *,
    question_id:        str,
    question_text:      str,
    rows:               List[Dict[str, Any]],
    judgement_criteria: Optional[List[str]] = None,
) -> str:
    """
    Build the user prompt for a batched per-row FMEA verification question.

    Args:
        question_id:        F-1.3 / F-2.2 / F-3.1 / F-3.2
        question_text:      The question text (from the template)
        rows:               List of per_row data dicts as produced by
                            FmeaDataLoader.load_per_row_rows()
        judgement_criteria: The question's criteria (type-specific)

    Returns:
        A user prompt string. The prompt asks the LLM for an array of
        verdicts, one per row, each tagged with the row's
        detection_control_id.

    Special case for F-3.1:
        If the batch's fmea_type is System or SW, the whole batch is
        forced to n/a via a short-circuit prompt. HW batches get the
        standard evaluation prompt.

    Raises:
        ValueError: if rows is empty. The caller should not invoke the
        batch builder with an empty row list — that's a bug.
    """
    if not rows:
        raise ValueError(
            "build_batch_user_prompt called with empty rows list. "
            "The evaluator should skip empty batches, not invoke the builder."
        )

    # F-3.1 fmea_type guard — all rows in a batch share fmea_type since
    # it's a document-level property. Check the first row.
    if question_id == "F-3.1":
        fmea_type = (rows[0].get("fmea_type") or "").lower()
        if fmea_type in ("system", "sw"):
            data_block = _build_f31_batch_na_prompt(rows, fmea_type)
            return wrap_user_prompt(
                question_id=question_id,
                question_text=question_text,
                data_block=data_block,
                judgement_criteria=None,  # n/a path skips criteria
            )

    # Standard batched evaluation path.

    # Header + convention block (same as single-row builder — reuses the
    # imported PER_ROW_CONVENTIONS so the two builders can never disagree
    # on what the LLM is supposed to do at the row level).
    header = f"""\
{PER_ROW_CONVENTIONS}

────────────────────────────────────────────────────────────────────
BATCHED EVALUATION: {len(rows)} ROWS

You are evaluating {len(rows)} form-sheet rows in a single call. Each row
is a complete detection control with its full Component → Failure Mode
→ Effect → Cause → Detection Control chain. Rows are independent — a
verdict on one row must not depend on the content of any other row in
this batch. This is NOT a comparison task.

RESPONSE SHAPE — CRITICAL:
Return exactly {len(rows)} verdicts in a "verdicts" array. Each verdict
MUST carry a "row_id" field matching the detection_control_id of the
row it evaluates. Row order in the response does not have to match the
order below — the caller matches verdicts to rows by row_id, not
position. Every row's detection_control_id shown below must appear as
row_id in exactly one verdict.

Every row is evaluated against the SAME question and the SAME criteria
shown once below. Do not restate the question or criteria per row.
"""

    row_blocks = "\n".join(
        _render_row_block(r, i + 1) for i, r in enumerate(rows)
    )

    data_block = f"""\
{header}
────────────────────────────────────────────────────────────────────
ROWS TO EVALUATE:

{row_blocks}
"""

    # Append the same per-question guidance the single-row builder uses.
    # The guidance is written per-row ("Judge whether THIS row..."), which
    # reads correctly for batched evaluation too — the LLM interprets
    # "this row" as "each row in the batch."
    guidance = QUESTION_GUIDANCE.get(question_id, "")
    if guidance:
        data_block = data_block + "\n" + guidance

    return wrap_user_prompt(
        question_id=question_id,
        question_text=question_text,
        data_block=data_block,
        judgement_criteria=judgement_criteria,
    )