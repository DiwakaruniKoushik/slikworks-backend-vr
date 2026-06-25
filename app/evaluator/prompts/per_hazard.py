# app/evaluator/prompts/per_hazard.py

"""
Prompt builder for `per_hazard` scope.

One LLM call per hazard. The data block describes ONE hazard plus the
operating scenarios it's linked to. This scope covers ISO 26262
questions like 7.4.2.2.2 ("Are all hazards defined in terms of the
conditions or behaviour that can be observed at the vehicle level?")
and 7.4.2.2.3 ("Are all hazardous events determined for relevant
combinations of operational situations and hazards?").
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from app.evaluator.prompts.base import wrap_user_prompt


def build_user_prompt(
    *,
    question_id:        str,
    question_text:      str,
    row:                Dict[str, Any],
    judgement_criteria: Optional[List[str]] = None,
) -> str:
    """
    Build the user prompt for one hazard row.

    `row` shape (from HaraDataLoader.load_per_hazard_rows):
        {
          "hazard_id":   "H001",
          "name":        "...",
          "description": "...",
          "function_guideword_links": [ { "function_name": "...", "guideword_name": "..." }, ... ],
          "linked_scenarios": [
            { "operating_scenario_id": "OS1", "type": "...", "scenario": "...", "exposure": "E4" },
            ...
          ],
          ...
        }
    """
    fgw_lines = [
        f"  - {lk.get('function_name', '?')} × {lk.get('guideword_name', '?')}"
        for lk in (row.get("function_guideword_links") or [])
    ]
    fgw_block = "\n".join(fgw_lines) if fgw_lines else "  (none recorded)"

    scen_lines = [
        f"  - {s['operating_scenario_id']} [{s.get('type') or '—'}, exposure {s.get('exposure') or '—'}]: "
        f"{s.get('scenario') or ''}"
        for s in (row.get("linked_scenarios") or [])
    ]
    scen_block = "\n".join(scen_lines) if scen_lines else "  (no scenarios linked to this hazard)"

    data_block = f"""\
HAZARD {row['hazard_id']}:
  Name:        {row.get('name') or '—'}
  Description: {row.get('description') or '—'}

Function × Guideword combinations the hazard derives from:
{fgw_block}

Operating scenarios linked to this hazard:
{scen_block}
"""

    return wrap_user_prompt(
        question_id=question_id,
        question_text=question_text,
        data_block=data_block,
        judgement_criteria=judgement_criteria,
    )