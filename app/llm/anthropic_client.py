# app/llm/anthropic_client.py

"""
Anthropic implementation of LLMClient.

Uses a module-level singleton `AsyncAnthropic` instance — your hard-won
optimization from the FMEA verify pipeline. Re-creating the SDK client on
every call adds 50-100ms of overhead per request, which compounds across
hundreds of parallel calls.

Structured output uses Anthropic's `tools` parameter with a single
synthetic tool whose `input_schema` matches the requested JSON Schema.
Forcing `tool_choice` to that tool guarantees the model emits valid JSON
matching the schema — no string-parsing fallbacks needed.
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Dict, List, Optional

from anthropic import (
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
    AsyncAnthropic,
    RateLimitError,
)

from app.llm.interface import (
    LLMClient,
    LLMError,
    LLMMessage,
    LLMRateLimitError,
    LLMResponse,
    LLMResponseParseError,
    LLMTimeoutError,
)


# ── Module-level singleton ────────────────────────────────────────────────────
#
# Created on first instantiation, reused for every subsequent call. The SDK
# client itself is thread-safe and connection-pooled internally.

_singleton: Optional[AsyncAnthropic] = None


def _get_client(api_key: str) -> AsyncAnthropic:
    global _singleton
    if _singleton is None:
        _singleton = AsyncAnthropic(api_key=api_key)
    return _singleton


# ── Tool definition for structured output ─────────────────────────────────────
#
# When a response_schema is supplied, we wrap it in a synthetic tool. The
# model is forced to call this tool, which guarantees the output is valid
# JSON matching the schema. Anthropic's tool_use is more reliable than
# instructing the model to "respond with JSON".

_STRUCTURED_OUTPUT_TOOL_NAME = "emit_structured_response"


def _build_structured_tool(schema: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "name":         _STRUCTURED_OUTPUT_TOOL_NAME,
        "description":  "Emit the response in the required structured format. "
                        "You MUST call this tool exactly once with content "
                        "matching the input_schema.",
        "input_schema": schema,
    }


# ── Client ────────────────────────────────────────────────────────────────────

class AnthropicLLMClient:
    """Concrete LLMClient backed by Anthropic's Messages API."""

    provider: str = "anthropic"

    def __init__(self, api_key: str, model: str):
        if not api_key:
            raise LLMError(
                "ANTHROPIC_API_KEY is required for the anthropic provider",
                provider=self.provider,
            )
        self.model   = model
        self._client = _get_client(api_key)

    async def complete(
        self,
        messages:        List[LLMMessage],
        *,
        max_tokens:      int                          = 4096,
        temperature:     float                        = 0.0,
        response_schema: Optional[Dict[str, Any]]     = None,
        timeout_seconds: float                        = 120.0,
    ) -> LLMResponse:
        # Split out the system prompt — Anthropic takes it as a separate
        # top-level parameter, not as a role inside `messages`.
        system_prompt, anthropic_messages = self._partition_messages(messages)

        kwargs: Dict[str, Any] = {
            "model":      self.model,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages":   anthropic_messages,
        }
        if system_prompt:
            kwargs["system"] = system_prompt

        if response_schema is not None:
            tool = _build_structured_tool(response_schema)
            kwargs["tools"]       = [tool]
            kwargs["tool_choice"] = {"type": "tool", "name": _STRUCTURED_OUTPUT_TOOL_NAME}

        start = time.perf_counter()
        try:
            response = await asyncio.wait_for(
                self._client.messages.create(**kwargs),
                timeout=timeout_seconds,
            )
        except asyncio.TimeoutError as e:
            raise LLMTimeoutError(
                f"Anthropic call timed out after {timeout_seconds}s",
                provider=self.provider, model=self.model,
            ) from e
        except RateLimitError as e:
            raise LLMRateLimitError(
                f"Anthropic rate limit: {e}",
                provider=self.provider, model=self.model, status=429,
            ) from e
        except APITimeoutError as e:
            raise LLMTimeoutError(
                f"Anthropic SDK timeout: {e}",
                provider=self.provider, model=self.model,
            ) from e
        except (APIStatusError, APIConnectionError, APIError) as e:
            status = getattr(e, "status_code", None)
            raise LLMError(
                f"Anthropic API error: {e}",
                provider=self.provider, model=self.model, status=status,
            ) from e

        latency_ms = int((time.perf_counter() - start) * 1000)

        # Pull content + parsed_json out of the response.
        content, parsed_json = self._extract_content(response, response_schema)

        # Anthropic uses input_tokens / output_tokens on usage.
        tokens_in  = getattr(response.usage, "input_tokens", 0) if response.usage else 0
        tokens_out = getattr(response.usage, "output_tokens", 0) if response.usage else 0

        return LLMResponse(
            content=content,
            parsed_json=parsed_json,
            model=self.model,
            provider=self.provider,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            latency_ms=latency_ms,
            raw_metadata={
                "stop_reason": getattr(response, "stop_reason", None),
                "id":          getattr(response, "id",          None),
            },
        )

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _partition_messages(messages: List[LLMMessage]) -> tuple[str, List[Dict[str, str]]]:
        """
        Extract a leading "system" message (if present) and convert the rest
        into Anthropic's `{"role": "user" | "assistant", "content": "..."}`
        shape. Anthropic doesn't accept "system" inside messages.
        """
        system_parts: List[str] = []
        msgs: List[Dict[str, str]] = []
        for m in messages:
            if m.role == "system":
                system_parts.append(m.content)
                continue
            if m.role not in ("user", "assistant"):
                raise LLMError(
                    f"Unsupported role for Anthropic: {m.role!r}",
                    provider="anthropic",
                )
            msgs.append({"role": m.role, "content": m.content})

        if not msgs:
            raise LLMError(
                "At least one user message is required",
                provider="anthropic",
            )

        return ("\n\n".join(system_parts), msgs)

    @staticmethod
    def _extract_content(
        response,
        response_schema: Optional[Dict[str, Any]],
    ) -> tuple[str, Optional[Dict[str, Any]]]:
        """
        Anthropic returns content as a list of blocks. Each block is either
        a `text` block or a `tool_use` block. When we ask for structured
        output via tool_choice, the response is one `tool_use` block whose
        `input` is the parsed dict.
        """
        content_text  = ""
        parsed_json:  Optional[Dict[str, Any]] = None

        for block in response.content or []:
            btype = getattr(block, "type", None)
            if btype == "text":
                content_text += getattr(block, "text", "")
            elif btype == "tool_use":
                tool_input = getattr(block, "input", None)
                if isinstance(tool_input, dict):
                    parsed_json = tool_input
                    # Also serialize to text so callers always have a string.
                    content_text = json.dumps(tool_input)

        if response_schema is not None and parsed_json is None:
            raise LLMResponseParseError(
                "Structured output requested but no tool_use block returned",
                raw_content=content_text,
                provider="anthropic",
            )

        return content_text, parsed_json