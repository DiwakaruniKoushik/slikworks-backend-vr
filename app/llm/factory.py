# app/llm/factory.py

"""
Factory for resolving the configured LLMClient at runtime.

Reads:
    LLM_PROVIDER   = "anthropic" | "openai_compat"
    LLM_MODEL      = provider-specific model id
    LLM_API_KEY    = provider API key
    LLM_BASE_URL   = required for openai_compat, ignored for anthropic
    LLM_PROVIDER_LABEL = optional friendly label for openai_compat
                         (e.g. "openrouter", "deepseek", "alibaba")

Singleton-cached: the same LLMClient instance is returned for the lifetime
of the process. To switch providers, change env vars and restart.

Anthropic fallback:
    If LLM_PROVIDER is unset (or empty) but ANTHROPIC_API_KEY is set, we
    construct an Anthropic client using the existing LLM_MODEL default
    from config.py. This preserves backwards compatibility — the LLM
    abstraction can be added without forcing users to set new env vars.
"""

from __future__ import annotations

import os
from typing import Optional

from app.config import settings
from app.llm.anthropic_client import AnthropicLLMClient
from app.llm.interface import LLMClient, LLMError
from app.llm.openai_compat_client import OpenAICompatibleLLMClient


_cached: Optional[LLMClient] = None


def get_llm_client() -> LLMClient:
    """
    Return the configured LLMClient. Singleton-cached.

    Raises:
        LLMError: if the configured provider is unknown or required env
                  vars for that provider are missing.
    """
    global _cached
    if _cached is not None:
        return _cached

    provider = (os.getenv("LLM_PROVIDER") or "").strip().lower()

    # Backwards-compat default: if nothing's set but ANTHROPIC_API_KEY is,
    # use Anthropic with the existing LLM_MODEL default.
    if not provider:
        if settings.ANTHROPIC_API_KEY:
            provider = "anthropic"
        else:
            raise LLMError(
                "No LLM provider configured. Set LLM_PROVIDER and the related "
                "env vars (LLM_MODEL, LLM_API_KEY, LLM_BASE_URL).",
            )

    if provider == "anthropic":
        _cached = _build_anthropic()
    elif provider in ("openai_compat", "openrouter", "deepseek", "alibaba", "together"):
        # The aliases are convenience — they all use the OpenAI-compatible
        # client, the alias just becomes the provider_label for telemetry.
        _cached = _build_openai_compat(provider_label=provider)
    else:
        raise LLMError(
            f"Unknown LLM_PROVIDER: {provider!r}. "
            f"Supported: anthropic, openai_compat (or openrouter, deepseek, alibaba, together as aliases).",
        )

    return _cached


# ── Per-provider builders ─────────────────────────────────────────────────────

def _build_anthropic() -> AnthropicLLMClient:
    api_key = os.getenv("LLM_API_KEY") or settings.ANTHROPIC_API_KEY
    if not api_key:
        raise LLMError(
            "Anthropic provider requires LLM_API_KEY (or ANTHROPIC_API_KEY) to be set.",
            provider="anthropic",
        )

    # LLM_MODEL takes precedence; fall back to the existing settings default
    # so existing deployments keep working without touching the env.
    model = os.getenv("LLM_MODEL") or settings.LLM_MODEL
    return AnthropicLLMClient(api_key=api_key, model=model)


def _build_openai_compat(provider_label: str) -> OpenAICompatibleLLMClient:
    api_key  = os.getenv("LLM_API_KEY")
    base_url = os.getenv("LLM_BASE_URL")
    model    = os.getenv("LLM_MODEL")

    missing = []
    if not api_key:  missing.append("LLM_API_KEY")
    if not base_url: missing.append("LLM_BASE_URL")
    if not model:    missing.append("LLM_MODEL")
    if missing:
        raise LLMError(
            f"{provider_label} provider requires {', '.join(missing)} to be set.",
            provider=provider_label,
        )

    # provider_label = "openai_compat" is the generic value; the aliases
    # ("openrouter", "deepseek", "alibaba", "together") are friendlier in
    # telemetry but the client behavior is identical.
    label = provider_label if provider_label != "openai_compat" else "openai_compat"

    return OpenAICompatibleLLMClient(
        api_key=api_key,
        base_url=base_url,
        model=model,
        provider_label=label,
    )


# ── Test/dev helper ──────────────────────────────────────────────────────────

def reset_llm_client() -> None:
    """
    Reset the cached client. Useful in tests that need to swap env vars
    between test cases. Not for production use.
    """
    global _cached
    _cached = None