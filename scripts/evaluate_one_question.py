# scripts/evaluate_one_question.py

"""
Dry-run evaluator for ONE per_hazard question against a real HARA.

Run:
    python scripts/evaluate_one_question.py <hara_id>

What it does:
    1. Connects to MongoDB using settings from .env
    2. Loads the HARA's hazards via HaraDataLoader
    3. For each hazard, builds the per_hazard prompt for question
       7.4.2.2.2 ("Are all hazards defined in terms of the conditions
       or behaviour that can be observed at the vehicle level?")
    4. Calls the configured LLMClient with the verdict schema
    5. Prints each verdict + rationale + references
    6. DOES NOT write to MongoDB (we'll add persistence in Batch 1b
       once we've eyeballed the verdicts)

Purpose:
    Validate that
      (a) the data loader correctly reads the HARA schema,
      (b) the prompt builder produces sensible context,
      (c) the LLM (Qwen3 or Sonnet, whichever LLM_PROVIDER is set)
          returns reasonable verdicts on real data.

Switch providers by editing .env (LLM_PROVIDER=anthropic vs openrouter)
and rerun. Same script, different model.
"""

from __future__ import annotations

import asyncio
import json
import sys
import traceback
from pathlib import Path

# Ensure repo root is on sys.path
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Loads .env + validates required env vars (sys.exit if missing)
from app.config import settings  # noqa: F401

from motor.motor_asyncio import AsyncIOMotorClient

from app.evaluator import (
    HaraDataLoader,
    HaraNotFoundError,
    SYSTEM_PROMPT,
    VERDICT_SCHEMA,
    row_key,
)
from app.evaluator.prompts.per_hazard import build_user_prompt
from app.llm import LLMError, LLMMessage, get_llm_client


# ── Pretty printing ──────────────────────────────────────────────────────────

GREEN  = "\033[32m"
RED    = "\033[31m"
YELLOW = "\033[33m"
BLUE   = "\033[34m"
DIM    = "\033[90m"
BOLD   = "\033[1m"
RESET  = "\033[0m"


def section(title: str) -> None:
    print(f"\n{BOLD}── {title} {'─' * max(0, 60 - len(title))}{RESET}")


def kv(label: str, value: object) -> None:
    print(f"  {DIM}{label:<16}{RESET} {value}")


VERDICT_COLORS = {
    "pass":               GREEN,
    "conditionally_pass": YELLOW,
    "fail":               RED,
    "n/a":                DIM,
}


# ── The question we'll evaluate ──────────────────────────────────────────────
#
# Hard-coded for this dry run. Once we wire up the real review flow, the
# evaluator service will read the question text from the verification doc.

QUESTION_ID   = "7.4.2.2.2"
QUESTION_TEXT = (
    "Are all hazards defined in terms of the conditions or behaviour "
    "that can be observed at the vehicle level?"
)


# ── Entry point ──────────────────────────────────────────────────────────────

async def main(hara_id: str) -> int:
    # Connect Mongo
    section("Setup")
    client_mongo = AsyncIOMotorClient(settings.MONGODB_URL)
    db = client_mongo[settings.DATABASE_NAME]
    kv("MongoDB",  settings.DATABASE_NAME)
    kv("HARA id",  hara_id)

    try:
        loader = HaraDataLoader(db, hara_id)
        hara = await loader.get_hara()
        kv("HARA name",  hara.get("name", "?"))
        kv("Study type", hara.get("study_type", "?"))
    except HaraNotFoundError as e:
        print(f"{RED}✗{RESET} {e}")
        return 1

    # Build the LLM client
    try:
        llm = get_llm_client()
    except LLMError as e:
        print(f"{RED}✗{RESET} Failed to build LLM client: {e}")
        return 1
    kv("LLM provider", llm.provider)
    kv("LLM model",    llm.model)

    # Load per_hazard rows
    rows = await loader.load_per_hazard_rows()
    if not rows:
        print(f"{YELLOW}⚠{RESET} No hazards in this HARA — nothing to evaluate")
        return 0
    kv("Hazards", len(rows))

    # Evaluate each hazard
    section(f"Evaluating Q{QUESTION_ID} per hazard")
    print(f"  {DIM}{QUESTION_TEXT}{RESET}")

    pass_count = fail_count = cond_count = na_count = err_count = 0
    total_tokens_in = total_tokens_out = total_latency = 0

    for i, h in enumerate(rows, start=1):
        rk = row_key.hazard_key(h["hazard_id"])
        user_prompt = build_user_prompt(
            question_id=QUESTION_ID,
            question_text=QUESTION_TEXT,
            row=h,
        )

        print(f"\n{BOLD}[{i}/{len(rows)}] {rk}{RESET} — {h.get('name', '?')}")

        try:
            response = await llm.complete(
                messages=[
                    LLMMessage(role="system", content=SYSTEM_PROMPT),
                    LLMMessage(role="user",   content=user_prompt),
                ],
                max_tokens=1024,
                temperature=0.0,
                response_schema=VERDICT_SCHEMA,
            )
        except LLMError as e:
            err_count += 1
            print(f"  {RED}✗ LLM error:{RESET} {e}")
            continue

        total_tokens_in  += response.tokens_in
        total_tokens_out += response.tokens_out
        total_latency    += response.latency_ms

        if response.parsed_json is None:
            err_count += 1
            print(f"  {RED}✗ No structured output{RESET}")
            kv("  raw",  response.content[:200])
            continue

        verdict   = response.parsed_json.get("verdict", "?")
        rationale = response.parsed_json.get("rationale", "")
        refs      = response.parsed_json.get("references", [])

        color = VERDICT_COLORS.get(verdict, "")
        print(f"  Verdict:   {color}{verdict}{RESET}")
        print(f"  Rationale: {rationale}")
        if refs:
            ref_strs = [f"{r.get('entityType')}:{r.get('entityId')}" for r in refs]
            print(f"  {DIM}References: {', '.join(ref_strs)}{RESET}")
        print(f"  {DIM}({response.tokens_in} in / {response.tokens_out} out, {response.latency_ms}ms){RESET}")

        if   verdict == "pass":               pass_count += 1
        elif verdict == "fail":               fail_count += 1
        elif verdict == "conditionally_pass": cond_count += 1
        elif verdict == "n/a":                na_count   += 1

    section("Summary")
    print(f"  {GREEN}pass:               {pass_count}{RESET}")
    print(f"  {YELLOW}conditionally_pass: {cond_count}{RESET}")
    print(f"  {RED}fail:               {fail_count}{RESET}")
    print(f"  {DIM}n/a:                {na_count}{RESET}")
    if err_count:
        print(f"  {RED}errors:             {err_count}{RESET}")
    print()
    kv("Total tokens in",  total_tokens_in)
    kv("Total tokens out", total_tokens_out)
    kv("Total latency",    f"{total_latency}ms ({total_latency / max(1, len(rows)):.0f}ms avg)")

    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(f"Usage: python {sys.argv[0]} <hara_id>")
        print(f"Example: python {sys.argv[0]} 69fe2859be00ecb3ea24d8cd")
        sys.exit(2)

    hara_id = sys.argv[1]

    try:
        rc = asyncio.run(main(hara_id))
    except KeyboardInterrupt:
        print("\nInterrupted")
        rc = 130
    except Exception:
        print(f"\n{RED}Unhandled exception:{RESET}")
        traceback.print_exc()
        rc = 1

    sys.exit(rc)