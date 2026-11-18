"""Tests for advisor_middleware.config."""

import pytest

from advisor_middleware.config import AdvisorConfig, ContextCurationConfig


class TestAdvisorConfig:
    def test_defaults(self) -> None:
        config = AdvisorConfig()
        assert config.advisor_model == "claude-opus-4-6"
        assert config.max_uses_per_turn == 3
        assert config.max_uses_per_session is None
        assert config.prefer_native is True
        assert config.max_tokens == 1024
        assert config.temperature is None
        assert config.advisor_system_prompt is None

    def test_context_defaults(self) -> None:
        config = AdvisorConfig()
        assert isinstance(config.context, ContextCurationConfig)
        assert config.context.include_system_prompt is True
        assert config.context.include_tool_results is True
        assert config.context.max_context_messages is None
        assert config.context.max_context_chars is None

    def test_custom_config(self) -> None:
        config = AdvisorConfig(
            advisor_model="openai:gpt-4o",
            max_uses_per_turn=5,
            max_uses_per_session=20,
            prefer_native=False,
            temperature=0.7,
            context=ContextCurationConfig(
                max_context_messages=10,
                include_tool_results=False,
            ),
        )
        assert config.advisor_model == "openai:gpt-4o"
        assert config.max_uses_per_turn == 5
        assert config.max_uses_per_session == 20
        assert config.prefer_native is False
        assert config.temperature == 0.7
        assert config.context.max_context_messages == 10
        assert config.context.include_tool_results is False

    def test_post_init_creates_context(self) -> None:
        """context=None should be replaced with default ContextCurationConfig."""
        config = AdvisorConfig()
        assert config.context is not None
        assert isinstance(config.context, ContextCurationConfig)


class TestContextCurationConfig:
    def test_defaults(self) -> None:
        ctx = ContextCurationConfig()
        assert ctx.include_system_prompt is True
        assert ctx.include_tool_results is True
        assert ctx.max_context_messages is None
        assert ctx.max_context_chars is None

    def test_custom(self) -> None:
        ctx = ContextCurationConfig(
            include_system_prompt=False,
            max_context_messages=5,
            max_context_chars=10_000,
        )
        assert ctx.include_system_prompt is False
        assert ctx.max_context_messages == 5
        assert ctx.max_context_chars == 10_000


class TestValidation:
    @pytest.mark.parametrize(
        "kwargs",
        [
            {"max_uses_per_turn": -1},
            {"max_uses_per_turn": 1.5},
            {"max_uses_per_turn": True},
            {"max_uses_per_session": -1},
            {"max_tokens": 0},
            {"temperature": -0.1},
            {"temperature": 2.5},
            {"temperature": "hot"},
            {"advisor_model": ""},
        ],
    )
    def test_rejects_invalid_values(self, kwargs: dict[str, object]) -> None:
        with pytest.raises(ValueError):
            AdvisorConfig(**kwargs)  # type: ignore[arg-type]

    def test_rejects_non_config_context(self) -> None:
        with pytest.raises(TypeError):
            AdvisorConfig(context={"max_context_messages": 5})  # type: ignore[arg-type]

    @pytest.mark.parametrize("field", ["max_context_messages", "max_context_chars"])
    def test_context_rejects_negative(self, field: str) -> None:
        with pytest.raises(ValueError):
            ContextCurationConfig(**{field: -1})  # type: ignore[arg-type]

    def test_zero_budgets_allowed(self) -> None:
        config = AdvisorConfig(
            max_uses_per_turn=0,
            max_uses_per_session=0,
            context=ContextCurationConfig(max_context_messages=0, max_context_chars=0),
        )
        assert config.max_uses_per_turn == 0
