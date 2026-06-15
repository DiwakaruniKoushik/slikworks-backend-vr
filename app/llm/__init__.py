# app/llm/__init__.py

"""
Public surface of the LLM abstraction.

Callers import from this module, never from the concrete client modules
directly. This keeps the dependency graph clean:

    evaluator.py  ──depends on──>  app.llm  (interface + factory)
                          │
                          └──────>  AnthropicLLMClient  (impl)
                          └──────>  OpenAICompatibleLLMClient  (impl)

To switch providers, change env vars — no code import changes anywhere.
"""

from app.llm.factory import get_llm_client, reset_llm_client
from app.llm.interface import (
    LLMClient,
    LLMError,
    LLMMessage,
    LLMRateLimitError,
    LLMResponse,
    LLMResponseParseError,
    LLMTimeoutError,
)


__all__ = [
    # Entry point
    "get_llm_client",
    "reset_llm_client",
    # Interface types
    "LLMClient",
    "LLMMessage",
    "LLMResponse",
    # Exception hierarchy
    "LLMError",
    "LLMRateLimitError",
    "LLMResponseParseError",
    "LLMTimeoutError",
]