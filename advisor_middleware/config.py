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

    def __post_init__(self) -> None:
        _check_optional_non_negative_int("max_context_messages", self.max_context_messages)
        _check_optional_non_negative_int("max_context_chars", self.max_context_chars)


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
    """Maximum advisor consultations per agent turn, i.e. per agent
    invocation (one user request), however many model calls it takes.
    In native mode the remaining budget is sent as ``max_uses`` in the
    ``advisor_20260301`` tool spec."""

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

    temperature: float | None = None
    """Temperature for the advisor model in fallback mode. None (default)
    sends no temperature and uses the model's default; current Anthropic
    models reject requests that set one."""

    def __post_init__(self) -> None:
        if self.context is None:
            self.context = ContextCurationConfig()
        if not isinstance(self.context, ContextCurationConfig):
            raise TypeError(
                f"context must be a ContextCurationConfig, got {type(self.context).__name__}"
            )
        if isinstance(self.advisor_model, str) and not self.advisor_model.strip():
            raise ValueError("advisor_model must be a non-empty model ID")
        _check_non_negative_int("max_uses_per_turn", self.max_uses_per_turn)
        _check_optional_non_negative_int("max_uses_per_session", self.max_uses_per_session)
        if not _is_int(self.max_tokens) or self.max_tokens < 1:
            raise ValueError(f"max_tokens must be a positive integer, got {self.max_tokens!r}")
        if self.temperature is not None and (
            isinstance(self.temperature, bool)
            or not isinstance(self.temperature, int | float)
            or not 0.0 <= self.temperature <= 2.0
        ):
            raise ValueError(f"temperature must be a number in [0, 2], got {self.temperature!r}")


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _check_non_negative_int(name: str, value: object) -> None:
    if not (isinstance(value, int) and not isinstance(value, bool) and value >= 0):
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")


def _check_optional_non_negative_int(name: str, value: object) -> None:
    if value is not None:
        _check_non_negative_int(name, value)
