"""Provider detection and routing for the Advisor Middleware.

Handles the dual-mode strategy:
- **Native mode**: Anthropic executor → inject ``advisor_20260301`` tool spec
  (server-side, zero overhead, advisor handled entirely by the API).
- **Fallback mode**: Any other provider → tool backed by a direct LLM call
  to the advisor model (cross-provider, works with any model combination).

The ``is_anthropic_model`` check mirrors the pattern used in the DeepAgents CLI
(``configurable_model.py``) for reliable provider detection.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
)

from advisor_middleware.config import AdvisorConfig
from advisor_middleware.prompts import ADVISOR_SYSTEM_PROMPT

if TYPE_CHECKING:
    from langchain.chat_models import BaseChatModel

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Provider detection
# ---------------------------------------------------------------------------


def is_anthropic_model(model: Any) -> bool:
    """Check whether a resolved model reports ``anthropic`` as its provider.

    Uses LangChain's ``_get_ls_params()`` convention — the same check used
    by the DeepAgents CLI for stripping Anthropic-only settings.

    Args:
        model: A resolved ``BaseChatModel`` (or any object).

    Returns:
        True if the model's ``ls_provider`` is ``"anthropic"``.
    """
    try:
        ls_params = model._get_ls_params()
    except (AttributeError, TypeError, RuntimeError):
        return False
    return isinstance(ls_params, dict) and ls_params.get("ls_provider") == "anthropic"


# ---------------------------------------------------------------------------
# Native tool spec (Anthropic API)
# ---------------------------------------------------------------------------


def build_native_advisor_tool_spec(config: AdvisorConfig) -> dict[str, Any]:
    """Build the ``advisor_20260301`` tool spec for the Anthropic Messages API.

    This is injected into the executor's tool list when both the executor
    and advisor are Anthropic models. The API handles routing internally —
    no extra round-trips.

    Args:
        config: Advisor configuration.

    Returns:
        A dict matching the Anthropic ``advisor_20260301`` tool schema.
    """
    model_id = (
        config.advisor_model
        if isinstance(config.advisor_model, str)
        else getattr(config.advisor_model, "model", "claude-opus-4-6")
    )

    spec: dict[str, Any] = {
        "type": "advisor_20260301",
        "name": "advisor",
        "model": model_id,
        "max_uses": config.max_uses_per_turn,
        "max_tokens": config.max_tokens,
    }
    return spec


# ---------------------------------------------------------------------------
# Fallback advisor invocation (cross-provider)
# ---------------------------------------------------------------------------


def _curate_context(
    messages: list[AnyMessage],
    system_message: SystemMessage | None,
    question: str,
    config: AdvisorConfig,
) -> list[AnyMessage]:
    """Build the curated message list sent to the advisor in fallback mode.

    Applies context curation settings (message limit, char budget,
    system prompt inclusion) to keep advisor costs predictable.

    Args:
        messages: The executor's full conversation history.
        system_message: The executor's system prompt, if any.
        question: The executor's question for the advisor.
        config: Advisor configuration.

    Returns:
        A message list ready to pass to the advisor model.
    """
    ctx = config.context
    curated: list[AnyMessage] = []

    # 1. System prompt (advisor's own, or executor's)
    advisor_sys = config.advisor_system_prompt or ADVISOR_SYSTEM_PROMPT
    curated.append(SystemMessage(content=advisor_sys))

    # 2. Executor's system prompt as context (if enabled)
    if ctx.include_system_prompt and system_message is not None:
        sys_text = (
            system_message.text
            if hasattr(system_message, "text")
            else str(system_message.content)
        )
        curated.append(
            HumanMessage(
                content=f"[Executor's system prompt for context]\n\n{sys_text}"
            )
        )
        curated.append(
            AIMessage(content="Understood. I have the executor's system prompt as context.")
        )

    # 3. Conversation history (trimmed)
    # Filter out SystemMessages to avoid "multiple non-consecutive system messages" error
    history: list[AnyMessage] = [m for m in messages if not isinstance(m, SystemMessage)]

    # Filter out tool results if disabled
    if not ctx.include_tool_results:
        history = [m for m in history if not _is_tool_message(m)]

    # Apply message limit
    # (``history[-0:]`` would return the *whole* list, so 0 needs its own branch.)
    if ctx.max_context_messages is not None and len(history) > ctx.max_context_messages:
        history = history[-ctx.max_context_messages :] if ctx.max_context_messages > 0 else []

    # Apply character budget
    if ctx.max_context_chars is not None:
        trimmed: list[AnyMessage] = []
        total_chars = 0
        for msg in reversed(history):
            msg_chars = len(str(msg.content))
            if total_chars + msg_chars > ctx.max_context_chars:
                break
            trimmed.insert(0, msg)
            total_chars += msg_chars
        history = trimmed

    if history:
        curated.append(
            HumanMessage(content="[Conversation context follows]")
        )
        curated.append(
            AIMessage(content="I'll review the conversation context.")
        )
        curated.extend(history)

    # 4. The actual question
    curated.append(
        HumanMessage(
            content=(
                f"[Advisor consultation]\n\n"
                f"The executor agent needs your guidance on the following:\n\n"
                f"{question}\n\n"
                f"Provide a concise, actionable plan or correction. "
                f"Do not call tools or produce user-facing output."
            )
        )
    )

    return curated


def invoke_advisor_fallback(
    advisor_model: BaseChatModel,
    messages: list[AnyMessage],
    system_message: SystemMessage | None,
    question: str,
    config: AdvisorConfig,
) -> tuple[str, int]:
    """Invoke the advisor model directly (synchronous fallback).

    Used when the executor is not an Anthropic model, or when
    ``prefer_native`` is False.

    Args:
        advisor_model: The resolved advisor ``BaseChatModel``.
        messages: Executor's conversation history.
        system_message: Executor's system prompt.
        question: What the executor wants advice on.
        config: Advisor configuration.

    Returns:
        A tuple of (advice_text, token_count).
    """
    curated = _curate_context(messages, system_message, question, config)
    response = advisor_model.invoke(
        curated,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
    )
    tokens = _extract_token_count(response)
    return response.text if hasattr(response, "text") else str(response.content), tokens


async def ainvoke_advisor_fallback(
    advisor_model: BaseChatModel,
    messages: list[AnyMessage],
    system_message: SystemMessage | None,
    question: str,
    config: AdvisorConfig,
) -> tuple[str, int]:
    """Invoke the advisor model directly (async fallback).

    Async counterpart of :func:`invoke_advisor_fallback`.
    """
    curated = _curate_context(messages, system_message, question, config)
    response = await advisor_model.ainvoke(
        curated,
        temperature=config.temperature,
        max_tokens=config.max_tokens,
    )
    tokens = _extract_token_count(response)
    return response.text if hasattr(response, "text") else str(response.content), tokens


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _is_tool_message(msg: AnyMessage) -> bool:
    """Check if a message is a tool result."""
    return hasattr(msg, "tool_call_id") or msg.__class__.__name__ == "ToolMessage"


def _extract_token_count(response: AIMessage) -> int:
    """Extract token usage from the advisor response metadata.

    Returns 0 if usage metadata is not available.
    """
    usage = getattr(response, "usage_metadata", None)
    if usage and isinstance(usage, dict):
        return int(usage.get("total_tokens", 0))
    return 0
