# app/llm/interface.py

"""
Provider-agnostic LLM interface.

The verification evaluator depends ONLY on this module. Concrete client
implementations (anthropic_client, openai_compat_client) live alongside but
are reached through `get_llm_client()` in factory.py — never imported
directly by callers.

Switching providers = changing env vars (LLM_PROVIDER + LLM_MODEL +
LLM_API_KEY + optionally LLM_BASE_URL). No code change.

Design notes:
- Async throughout (matches existing motor / AsyncAnthropic pattern).
- Structured JSON output is first-class. Callers pass an optional
  `response_schema` (JSON Schema dict); the concrete client picks the
  right enforcement mechanism (Anthropic tool_use, OpenAI response_format,
  etc.). Callers get back already-parsed dict, never raw text fragments.
- Telemetry (tokens_in, tokens_out, latency_ms, model, provider) lives on
  every response so cost tracking and A/B comparison are trivial.
- Errors normalize to LLMError / LLMTimeoutError / LLMRateLimitError so
  retry logic doesn't need provider-specific branches.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Protocol, runtime_checkable

from pydantic import BaseModel, Field


# ── Response model ───────────────────────────────────────────────────────────

class LLMResponse(BaseModel):
    """
    Normalized response from any provider.

    Always has `content` (raw text). If a `response_schema` was supplied AND
    parsing succeeded, `parsed_json` is the structured dict. If parsing
    failed but the call returned content, `parsed_json` is None and the
    caller can choose to retry or fall back to text parsing.
    """

    content:     str
    parsed_json: Optional[Dict[str, Any]] = None

    # Telemetry — always populated, never None
    model:       str
    provider:    str
    tokens_in:   int = Field(0, description="Input tokens consumed")
    tokens_out:  int = Field(0, description="Output tokens generated")
    latency_ms:  int = Field(0, description="Wall-clock duration of the call")

    # Provider-specific extras (e.g. cache hits, tool_use blocks) preserved
    # for debugging without forcing them into the canonical surface.
    raw_metadata: Dict[str, Any] = Field(default_factory=dict)


# ── Message shape (OpenAI-style, works for every provider) ────────────────────

class LLMMessage(BaseModel):
    """One message in a chat-completion-style conversation."""
    role:    str   # "system" | "user" | "assistant"
    content: str


# ── Exception hierarchy ───────────────────────────────────────────────────────

class LLMError(Exception):
    """Base class for all LLM client errors. Always catchable."""

    def __init__(
        self,
        message:  str,
        provider: Optional[str] = None,
        model:    Optional[str] = None,
        status:   Optional[int] = None,
    ):
        super().__init__(message)
        self.provider = provider
        self.model    = model
        self.status   = status


class LLMTimeoutError(LLMError):
    """The provider didn't respond within the configured timeout."""
    pass


class LLMRateLimitError(LLMError):
    """The provider returned 429 / equivalent. Backoff and retry."""
    pass


class LLMResponseParseError(LLMError):
    """
    The provider returned content but it didn't parse as the expected
    structured shape. The raw text is available on `.raw_content`.
    """

    def __init__(self, message: str, raw_content: str, **kwargs):
        super().__init__(message, **kwargs)
        self.raw_content = raw_content


# ── The interface ────────────────────────────────────────────────────────────

@runtime_checkable
class LLMClient(Protocol):
    """
    Provider-agnostic LLM client interface. All concrete clients implement
    this. The evaluator and any downstream consumer depend on this Protocol
    rather than a concrete class.

    `complete()` is the single entry point. There's no separate stream /
    tool_use / structured-output method — passing `response_schema` enables
    structured mode; omitting it gives raw text. This keeps callers simple
    and lets each provider use its native structured-output mechanism
    internally.
    """

    provider: str
    """Stable provider identifier (e.g. "anthropic", "openai_compat")."""

    model: str
    """Model identifier (e.g. "claude-sonnet-4-6", "qwen/qwen3-235b-a22b")."""

    async def complete(
        self,
        messages:        List[LLMMessage],
        *,
        max_tokens:      int                          = 4096,
        temperature:     float                        = 0.0,
        response_schema: Optional[Dict[str, Any]]     = None,
        timeout_seconds: float                        = 120.0,
    ) -> LLMResponse:
        """
        Send a chat completion request.

        Args:
            messages: List of LLMMessage. First may be a "system" message;
                      the concrete client routes it to the right field
                      (Anthropic's `system` parameter vs OpenAI's role).
            max_tokens: Hard cap on output tokens.
            temperature: 0.0 for deterministic structured output, higher
                         for creative tasks. Default 0.0 because the
                         verification workload wants stable verdicts.
            response_schema: Optional JSON Schema describing the expected
                             output shape. When supplied, the client uses
                             the provider's native structured-output
                             mechanism (Anthropic tool_use, OpenAI
                             json_schema response_format, etc.) and
                             populates `LLMResponse.parsed_json`.
            timeout_seconds: Wall-clock timeout. Raises LLMTimeoutError if
                             the provider takes longer.

        Returns:
            LLMResponse with content + telemetry. If `response_schema` was
            supplied and parsing succeeded, `parsed_json` is populated.

        Raises:
            LLMRateLimitError: Provider returned 429 / rate-limit.
            LLMTimeoutError:   Wall-clock timeout exceeded.
            LLMError:          Any other provider error.
        """
        ...