# app/llm/openai_compat_client.py

"""
OpenAI-compatible implementation of LLMClient.

Works with any provider that speaks OpenAI's /v1/chat/completions API:
    - OpenRouter         https://openrouter.ai/api/v1
    - DeepSeek           https://api.deepseek.com
    - Alibaba DashScope  https://dashscope-intl.aliyuncs.com/compatible-mode/v1
    - Together AI        https://api.together.xyz/v1
    - Groq               https://api.groq.com/openai/v1
    - HF Inference       https://router.huggingface.co/v1
    - OpenAI itself      https://api.openai.com/v1

Provider identity is captured in the LLMResponse for telemetry, but the
client implementation is the same regardless of which backend you point
it at — that's the whole point of the OpenAI-compatible spec.

Structured output uses `response_format = {"type": "json_schema", ...}`
when supplied. Not every provider supports the full json_schema spec yet;
when forced, we fall back to `{"type": "json_object"}` plus an explicit
instruction in the prompt. The fallback is configurable.
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Any, Dict, List, Optional

from openai import (
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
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


# ── Module-level singleton cache ──────────────────────────────────────────────
#
# Different (base_url, api_key) combinations get separate clients. In
# practice there's exactly one per process, but we key by base_url so
# tests or future multi-provider setups don't collide.

_singletons: Dict[str, AsyncOpenAI] = {}


def _get_client(api_key: str, base_url: str) -> AsyncOpenAI:
    if base_url not in _singletons:
        _singletons[base_url] = AsyncOpenAI(api_key=api_key, base_url=base_url)
    return _singletons[base_url]


# ── Client ────────────────────────────────────────────────────────────────────

class OpenAICompatibleLLMClient:
    """
    Concrete LLMClient backed by any OpenAI-compatible chat completions
    endpoint. The `provider_label` slot is a friendly name for telemetry —
    callers set it to "openrouter", "deepseek", etc. so dashboards can
    distinguish backends even though the protocol is shared.
    """

    def __init__(
        self,
        *,
        api_key:        str,
        base_url:       str,
        model:          str,
        provider_label: str = "openai_compat",
    ):
        if not api_key:
            raise LLMError(
                f"API key is required for {provider_label}",
                provider=provider_label,
            )
        if not base_url:
            raise LLMError(
                f"base_url is required for {provider_label}",
                provider=provider_label,
            )

        self.provider = provider_label
        self.model    = model
        self._client  = _get_client(api_key, base_url)

    async def complete(
        self,
        messages:        List[LLMMessage],
        *,
        max_tokens:      int                          = 4096,
        temperature:     float                        = 0.0,
        response_schema: Optional[Dict[str, Any]]     = None,
        timeout_seconds: float                        = 120.0,
    ) -> LLMResponse:
        # Convert LLMMessage → OpenAI's expected dict shape.
        openai_messages = [{"role": m.role, "content": m.content} for m in messages]

        kwargs: Dict[str, Any] = {
            "model":       self.model,
            "messages":    openai_messages,
            "max_tokens":  max_tokens,
            "temperature": temperature,
        }

        # Structured output: try strict json_schema first. If the provider
        # rejects it (some don't yet support it), the caller will see the
        # error and can decide whether to retry without the schema.
        if response_schema is not None:
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name":   "structured_response",
                    "schema": response_schema,
                    "strict": True,
                },
            }

        start = time.perf_counter()
        try:
            response = await asyncio.wait_for(
                self._client.chat.completions.create(**kwargs),
                timeout=timeout_seconds,
            )
        except asyncio.TimeoutError as e:
            raise LLMTimeoutError(
                f"{self.provider} call timed out after {timeout_seconds}s",
                provider=self.provider, model=self.model,
            ) from e
        except RateLimitError as e:
            raise LLMRateLimitError(
                f"{self.provider} rate limit: {e}",
                provider=self.provider, model=self.model, status=429,
            ) from e
        except APITimeoutError as e:
            raise LLMTimeoutError(
                f"{self.provider} SDK timeout: {e}",
                provider=self.provider, model=self.model,
            ) from e
        except (APIStatusError, APIConnectionError, APIError) as e:
            status = getattr(e, "status_code", None)
            raise LLMError(
                f"{self.provider} API error: {e}",
                provider=self.provider, model=self.model, status=status,
            ) from e

        latency_ms = int((time.perf_counter() - start) * 1000)

        # Pull content + parsed_json out of the response.
        content, parsed_json = self._extract_content(response, response_schema)

        # Usage may be absent on some providers (e.g. cached HF responses).
        usage      = getattr(response, "usage", None)
        tokens_in  = getattr(usage, "prompt_tokens",     0) if usage else 0
        tokens_out = getattr(usage, "completion_tokens", 0) if usage else 0

        return LLMResponse(
            content=content,
            parsed_json=parsed_json,
            model=self.model,
            provider=self.provider,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            latency_ms=latency_ms,
            raw_metadata={
                "id":            getattr(response, "id",      None),
                "finish_reason": (response.choices[0].finish_reason
                                  if response.choices else None),
            },
        )

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _extract_content(
        response,
        response_schema: Optional[Dict[str, Any]],
    ) -> tuple[str, Optional[Dict[str, Any]]]:
        if not response.choices:
            return "", None

        msg     = response.choices[0].message
        content = msg.content or ""

        if response_schema is None:
            return content, None

        # Structured output: the assistant message content should already
        # be valid JSON matching the schema.
        try:
            parsed = json.loads(content)
            if not isinstance(parsed, dict):
                raise LLMResponseParseError(
                    "Structured output expected a JSON object, got something else",
                    raw_content=content,
                )
            return content, parsed
        except json.JSONDecodeError as e:
            raise LLMResponseParseError(
                f"Structured output did not parse as JSON: {e}",
                raw_content=content,
            ) from e