"""Configuration for the Advisor Middleware.

Defines the ``AdvisorConfig`` dataclass that controls advisor model selection,
cost guardrails, routing strategy, and context curation.

See https://claude.com/blog/the-advisor-strategy for the original pattern.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from langchain.chat_models import BaseChatModel


@dataclass
class ContextCurationConfig:
    """Controls how much context is forwarded to the advisor.

    The advisor shares the executor's conversation context by default.
    These settings let you trim it to reduce advisor token usage.
    """

    include_system_prompt: bool = True
    """Forward the executor's system prompt to the advisor."""

    include_tool_results: bool = True
    """Include tool results in the context sent to the advisor."""

    max_context_messages: int | None = None
    """Limit the number of conversation messages sent to the advisor.
    None means send the full conversation history."""

    max_context_chars: int | None = None
    """Hard character budget for context forwarded to the advisor.
    None means no limit beyond ``max_context_messages``."""


@dataclass
class AdvisorConfig:
    """Master configuration for the Advisor Middleware.

    Sensible defaults match the patterns described in Anthropic's
    `Advisor Strategy <https://claude.com/blog/the-advisor-strategy>`_ blog post.
    """

    # --- Advisor model ---
    advisor_model: str | BaseChatModel = "claude-opus-4-6"
    """Model ID or resolved ``BaseChatModel`` for the advisor.
    Defaults to Opus for maximum reasoning capability."""

    # --- Cost guardrails ---
    max_uses_per_turn: int = 3
    """Maximum advisor consultations per single agent turn (wrap_model_call).
    Maps to ``max_uses`` in the native ``advisor_20260301`` tool spec."""

    max_uses_per_session: int | None = None
    """Lifetime cap on advisor consultations across the entire session.
    None means unlimited."""

    # --- Routing ---
    prefer_native: bool = True
    """When True and the executor is an Anthropic model, use the native
    ``advisor_20260301`` server-side tool type for zero-overhead routing.
    When False, always use the cross-provider fallback."""

    # --- Context curation ---
    context: ContextCurationConfig = None  # type: ignore[assignment]
    """Controls how much context is forwarded to the advisor."""

    # --- Advisor behavior ---
    max_tokens: int = 1024
    """Maximum tokens the advisor can generate per consultation.
    In native mode, included in the tool spec. In fallback mode,
    passed directly to the advisor model invocation.
    Anthropic reports typical advisor responses are 400-700 tokens."""

    advisor_system_prompt: str | None = None
    """Override the default advisor system prompt in fallback mode.
    Has no effect when using the native Anthropic tool."""

    temperature: float = 1.0
    """Temperature for the advisor model in fallback mode."""

    def __post_init__(self) -> None:
        if self.context is None:
            self.context = ContextCurationConfig()
