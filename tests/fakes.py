"""Test doubles shared across the test suite."""

from __future__ import annotations

from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field


class ScriptedChatModel(BaseChatModel):
    """Chat model that replays scripted replies and records every request.

    ``provider`` controls what ``_get_ls_params`` reports, which is what
    ``is_anthropic_model`` uses to choose native vs fallback routing.
    """

    replies: list[AIMessage] = Field(default_factory=list)
    provider: str = "openai"
    calls: list[list[BaseMessage]] = Field(default_factory=list)
    call_kwargs: list[dict[str, Any]] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _get_ls_params(self, stop: list[str] | None = None, **kwargs: Any) -> Any:
        return {"ls_provider": self.provider}

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:
        return self.bind(**kwargs)

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.calls.append(list(messages))
        self.call_kwargs.append(kwargs)
        reply = self.replies.pop(0) if self.replies else AIMessage(content="done")
        return ChatResult(generations=[ChatGeneration(message=reply)])


def advisor_call(question: str, call_id: str = "call_1") -> AIMessage:
    """An executor reply that calls the fallback advisor tool."""
    return AIMessage(
        content="",
        tool_calls=[{"name": "advisor", "args": {"question": question}, "id": call_id}],
    )
