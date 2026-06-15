# scripts/test_llm.py

"""
Standalone smoke test for the LLM abstraction.

Run from the repo root:
    python scripts/test_llm.py

What it does:
    1. Loads env vars (via app.config side effects on import)
    2. Builds the configured LLMClient via the factory
    3. Runs a plain text completion (no structured output)
    4. Runs a structured-output completion (JSON Schema)
    5. Prints provider, model, content, parsed JSON, tokens, latency
    6. Exits non-zero on any failure

Use this to verify:
    - Local env vars are correct
    - The client can reach the provider
    - Token counting + latency work
    - Structured output works on the configured provider

Switch providers by editing .env:
    LLM_PROVIDER=openrouter  → tests against Qwen3 (or whichever model)
    LLM_PROVIDER=anthropic   → tests against Claude

No FastAPI involvement, no auth, no MongoDB. Pure LLM client test.
"""

from __future__ import annotations

import asyncio
import json
import sys
import traceback

# Importing app.config triggers .env loading + required-env validation.
# If any required env var (MONGODB_URL, DATABASE_NAME, etc.) is missing,
# this import will sys.exit(1) — that's fine for a smoke test.
from app.config import settings  # noqa: F401  (loads .env as a side effect)

from app.llm import (
    LLMError,
    LLMMessage,
    LLMResponse,
    get_llm_client,
)


# ── Pretty printing ──────────────────────────────────────────────────────────

GREEN  = "\033[32m"
RED    = "\033[31m"
YELLOW = "\033[33m"
DIM    = "\033[90m"
RESET  = "\033[0m"
BOLD   = "\033[1m"


def section(title: str) -> None:
    print(f"\n{BOLD}── {title} {'─' * (60 - len(title))}{RESET}")


def ok(msg: str) -> None:
    print(f"{GREEN}✓{RESET} {msg}")


def warn(msg: str) -> None:
    print(f"{YELLOW}⚠{RESET} {msg}")


def fail(msg: str) -> None:
    print(f"{RED}✗{RESET} {msg}")


def kv(label: str, value: object) -> None:
    print(f"  {DIM}{label:<14}{RESET} {value}")


# ── Test cases ───────────────────────────────────────────────────────────────

async def test_plain_completion(client) -> bool:
    """Test 1: simple text completion. No structured output."""
    section("Test 1 — Plain text completion")

    try:
        response: LLMResponse = await client.complete(
            messages=[
                LLMMessage(
                    role="user",
                    content="Say hello in exactly 5 words. No more, no less.",
                ),
            ],
            max_tokens=50,
            temperature=0.0,
        )
    except LLMError as e:
        fail(f"LLM call failed: {e}")
        fail(f"  provider={e.provider} model={e.model} status={e.status}")
        return False

    kv("provider",   response.provider)
    kv("model",      response.model)
    kv("content",    response.content.strip())
    kv("tokens_in",  response.tokens_in)
    kv("tokens_out", response.tokens_out)
    kv("latency",    f"{response.latency_ms}ms")

    if not response.content.strip():
        fail("Response content is empty")
        return False

    ok("Plain completion succeeded")
    return True


async def test_structured_completion(client) -> bool:
    """Test 2: structured JSON output via response_schema."""
    section("Test 2 — Structured JSON output")

    # Trivial schema that any model should handle: a sentiment classifier.
    schema = {
        "type": "object",
        "properties": {
            "sentiment": {
                "type": "string",
                "enum": ["positive", "negative", "neutral"],
            },
            "confidence": {
                "type": "number",
                "minimum": 0,
                "maximum": 1,
            },
            "reason": {
                "type": "string",
                "description": "One short sentence explaining the verdict.",
            },
        },
        "required": ["sentiment", "confidence", "reason"],
        "additionalProperties": False,
    }

    try:
        response: LLMResponse = await client.complete(
            messages=[
                LLMMessage(
                    role="system",
                    content="You are a sentiment classifier. Respond ONLY via the structured output tool.",
                ),
                LLMMessage(
                    role="user",
                    content="Classify the sentiment of: 'This product changed my life — I love it!'",
                ),
            ],
            max_tokens=200,
            temperature=0.0,
            response_schema=schema,
        )
    except LLMError as e:
        fail(f"LLM call failed: {e}")
        fail(f"  provider={e.provider} model={e.model} status={e.status}")
        return False

    kv("provider",   response.provider)
    kv("model",      response.model)
    kv("tokens_in",  response.tokens_in)
    kv("tokens_out", response.tokens_out)
    kv("latency",    f"{response.latency_ms}ms")

    if response.parsed_json is None:
        fail("parsed_json is None — structured output didn't parse")
        kv("raw content", response.content[:200])
        return False

    print(f"  {DIM}parsed_json{RESET}    {json.dumps(response.parsed_json, indent=18)[18:]}")

    # Validate the response actually matches the schema's expected shape
    missing = [k for k in ("sentiment", "confidence", "reason") if k not in response.parsed_json]
    if missing:
        fail(f"Missing required fields in response: {missing}")
        return False

    if response.parsed_json["sentiment"] not in ("positive", "negative", "neutral"):
        fail(f"Sentiment not in enum: {response.parsed_json['sentiment']!r}")
        return False

    ok("Structured output succeeded and matched the schema")
    return True


# ── Entry point ──────────────────────────────────────────────────────────────

async def main() -> int:
    print(f"\n{BOLD}LLM Abstraction Smoke Test{RESET}")
    print(f"{DIM}Reads env vars, builds the configured client, runs two tests.{RESET}")

    # Build the client.
    section("Setup")
    try:
        client = get_llm_client()
    except LLMError as e:
        fail(f"Failed to build LLM client: {e}")
        fail("Check that LLM_PROVIDER, LLM_MODEL, LLM_API_KEY, LLM_BASE_URL are set in .env")
        return 1

    kv("provider", client.provider)
    kv("model",    client.model)
    ok("Client built successfully")

    # Run the tests.
    results = []
    results.append(await test_plain_completion(client))
    results.append(await test_structured_completion(client))

    # Summary.
    section("Summary")
    passed = sum(results)
    total  = len(results)
    if passed == total:
        ok(f"All {total} tests passed")
        return 0
    else:
        fail(f"{passed}/{total} tests passed")
        return 1


if __name__ == "__main__":
    try:
        rc = asyncio.run(main())
    except KeyboardInterrupt:
        print("\nInterrupted")
        rc = 130
    except Exception:
        print(f"\n{RED}Unhandled exception:{RESET}")
        traceback.print_exc()
        rc = 1
    sys.exit(rc)