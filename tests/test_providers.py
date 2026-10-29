"""Tests for advisor_middleware.providers."""

from unittest.mock import MagicMock

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from advisor_middleware.config import AdvisorConfig
from advisor_middleware.providers import (
    _curate_context,
    build_native_advisor_tool_spec,
    is_anthropic_model,
)


class TestIsAnthropicModel:
    def test_anthropic_model(self) -> None:
        model = MagicMock()
        model._get_ls_params.return_value = {"ls_provider": "anthropic"}
        assert is_anthropic_model(model) is True

    def test_openai_model(self) -> None:
        model = MagicMock()
        model._get_ls_params.return_value = {"ls_provider": "openai"}
        assert is_anthropic_model(model) is False

    def test_no_ls_params(self) -> None:
        model = MagicMock()
        model._get_ls_params.side_effect = AttributeError
        assert is_anthropic_model(model) is False

    def test_none_input(self) -> None:
        assert is_anthropic_model(None) is False

    def test_string_input(self) -> None:
        assert is_anthropic_model("claude-opus-4-6") is False


class TestBuildNativeAdvisorToolSpec:
    def test_default_config(self) -> None:
        config = AdvisorConfig()
        spec = build_native_advisor_tool_spec(config)
        assert spec["type"] == "advisor_20260301"
        assert spec["name"] == "advisor"
        assert spec["model"] == "claude-opus-4-6"
        assert spec["max_uses"] == 3
        assert spec["max_tokens"] == 1024

    def test_custom_model_string(self) -> None:
        config = AdvisorConfig(
            advisor_model="claude-sonnet-4-6",
            max_uses_per_turn=5,
        )
        spec = build_native_advisor_tool_spec(config)
        assert spec["model"] == "claude-sonnet-4-6"
        assert spec["max_uses"] == 5

    def test_resolved_model_object(self) -> None:
        model = MagicMock()
        model.model = "claude-opus-4-6"
        config = AdvisorConfig(advisor_model=model)
        spec = build_native_advisor_tool_spec(config)
        assert spec["model"] == "claude-opus-4-6"


class TestCurateContext:
    def test_basic_curation(self) -> None:
        messages = [
            HumanMessage(content="Hello"),
            AIMessage(content="Hi there"),
        ]
        config = AdvisorConfig()
        curated = _curate_context(
            messages=messages,
            system_message=None,
            question="Should I refactor this?",
            config=config,
        )
        # Should have: advisor system + context marker + AI ack + 2 msgs + question
        assert len(curated) >= 4
        # First message should be the advisor system prompt
        assert isinstance(curated[0], SystemMessage)
        # Last message should contain the question
        assert "Should I refactor this?" in str(curated[-1].content)

    def test_includes_executor_system_prompt(self) -> None:
        messages = [HumanMessage(content="test")]
        system = SystemMessage(content="You are a coding assistant.")
        config = AdvisorConfig()
        curated = _curate_context(messages, system, "question", config)
        # Should include executor system prompt as context
        found = any("coding assistant" in str(m.content) for m in curated)
        assert found

    def test_excludes_system_prompt_when_disabled(self) -> None:
        from advisor_middleware.config import ContextCurationConfig

        messages = [HumanMessage(content="test")]
        system = SystemMessage(content="You are a coding assistant.")
        config = AdvisorConfig(
            context=ContextCurationConfig(include_system_prompt=False),
        )
        curated = _curate_context(messages, system, "question", config)
        # Should NOT include executor system prompt
        found = any("coding assistant" in str(m.content) for m in curated)
        assert not found

    def test_message_limit(self) -> None:
        from advisor_middleware.config import ContextCurationConfig

        messages = [HumanMessage(content=f"msg {i}") for i in range(20)]
        config = AdvisorConfig(
            context=ContextCurationConfig(max_context_messages=5),
        )
        curated = _curate_context(messages, None, "question", config)
        # Should not include all 20 messages
        msg_contents = [str(m.content) for m in curated]
        assert "msg 0" not in " ".join(msg_contents)
        assert "msg 19" in " ".join(msg_contents)

    def test_zero_message_limit_sends_no_history(self) -> None:
        from advisor_middleware.config import ContextCurationConfig

        messages = [HumanMessage(content=f"msg {i}") for i in range(5)]
        config = AdvisorConfig(
            context=ContextCurationConfig(max_context_messages=0),
        )
        curated = _curate_context(messages, None, "question", config)
        assert not any("msg " in str(m.content) for m in curated)
        assert "question" in str(curated[-1].content)

    def test_char_budget(self) -> None:
        from advisor_middleware.config import ContextCurationConfig

        messages = [HumanMessage(content="x" * 1000) for _ in range(10)]
        config = AdvisorConfig(
            context=ContextCurationConfig(max_context_chars=3000),
        )
        curated = _curate_context(messages, None, "question", config)
        # Should trim messages to fit char budget
        assert len(curated) < 15  # far fewer than all messages + overhead
