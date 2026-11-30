"""Tests for advisor_middleware.middleware."""

from unittest.mock import MagicMock

import pytest

from advisor_middleware.config import AdvisorConfig
from advisor_middleware.middleware import AdvisorMiddleware, _ThreadAdvisorState


class TestAdvisorMiddleware:
    def test_init_defaults(self) -> None:
        mw = AdvisorMiddleware()
        assert mw.config.advisor_model == "claude-opus-4-6"
        assert mw.config.max_uses_per_turn == 3
        assert len(mw.tools) == 1
        assert mw.tools[0].name == "advisor"

    def test_init_custom_model(self) -> None:
        mw = AdvisorMiddleware(advisor_model="claude-sonnet-4-6")
        assert mw.config.advisor_model == "claude-sonnet-4-6"

    def test_init_with_config(self) -> None:
        config = AdvisorConfig(
            advisor_model="openai:gpt-4o",
            max_uses_per_turn=5,
        )
        mw = AdvisorMiddleware(config=config)
        assert mw.config.advisor_model == "openai:gpt-4o"
        assert mw.config.max_uses_per_turn == 5

    def test_advisor_model_argument_applies_with_config(self) -> None:
        mw = AdvisorMiddleware(
            advisor_model="anthropic:claude-opus-4-6",
            config=AdvisorConfig(prefer_native=False, max_uses_per_turn=2),
        )
        assert mw.config.advisor_model == "anthropic:claude-opus-4-6"
        assert mw.config.prefer_native is False
        assert mw.config.max_uses_per_turn == 2

    def test_conflicting_advisor_models_rejected(self) -> None:
        import pytest

        with pytest.raises(ValueError):
            AdvisorMiddleware(advisor_model="openai:gpt-4o", config=AdvisorConfig(advisor_model="claude-opus-4-6x"))

    def test_init_resolved_model(self) -> None:
        model = MagicMock()
        mw = AdvisorMiddleware(advisor_model=model)
        assert mw._resolved_advisor is model


class TestThreadState:
    def test_get_thread_state_creates_new(self) -> None:
        mw = AdvisorMiddleware()
        ts = mw._get_thread_state("thread_1")
        assert isinstance(ts, _ThreadAdvisorState)
        assert ts.turn_uses == 0
        assert ts.total_uses == 0

    def test_increment_uses(self) -> None:
        mw = AdvisorMiddleware()
        mw._increment_uses("t1")
        ts = mw._get_thread_state("t1")
        assert ts.turn_uses == 1
        assert ts.total_uses == 1

        mw._increment_uses("t1")
        assert ts.turn_uses == 2
        assert ts.total_uses == 2

    def test_reset_turn_uses(self) -> None:
        mw = AdvisorMiddleware()
        mw._increment_uses("t1")
        mw._increment_uses("t1")
        mw._reset_turn_uses("t1")
        ts = mw._get_thread_state("t1")
        assert ts.turn_uses == 0
        assert ts.total_uses == 2  # total not reset
        assert ts.turn_counter == 1

    def test_remaining_uses_turn_limit(self) -> None:
        mw = AdvisorMiddleware()
        assert mw._remaining_uses("t1") == 3
        mw._increment_uses("t1")
        assert mw._remaining_uses("t1") == 2
        mw._increment_uses("t1")
        mw._increment_uses("t1")
        assert mw._remaining_uses("t1") == 0

    def test_remaining_uses_session_limit(self) -> None:
        config = AdvisorConfig(max_uses_per_turn=5, max_uses_per_session=3)
        mw = AdvisorMiddleware(config=config)
        assert mw._remaining_uses("t1") == 3  # min(5, 3)
        mw._increment_uses("t1")
        mw._increment_uses("t1")
        mw._increment_uses("t1")
        assert mw._remaining_uses("t1") == 0

    def test_record_event(self) -> None:
        mw = AdvisorMiddleware()
        mw._record_event("t1", "question?", "advice!", 150, "fallback")
        events = mw.get_events("t1")
        assert len(events) == 1
        assert events[0]["question"] == "question?"
        assert events[0]["advice"] == "advice!"
        assert events[0]["advisor_tokens"] == 150
        assert events[0]["strategy"] == "fallback"


class TestIntrospection:
    def test_get_total_uses(self) -> None:
        mw = AdvisorMiddleware()
        mw._increment_uses("t1")
        mw._increment_uses("t1")
        assert mw.get_total_uses("t1") == 2

    def test_get_total_advisor_tokens(self) -> None:
        mw = AdvisorMiddleware()
        mw._record_event("t1", "q1", "a1", 100, "fallback")
        mw._record_event("t1", "q2", "a2", 200, "native")
        assert mw.get_total_advisor_tokens("t1") == 300

    def test_get_events_empty(self) -> None:
        mw = AdvisorMiddleware()
        assert mw.get_events("nonexistent") == []


class TestNativeToolSpec:
    def test_native_spec_generated(self) -> None:
        from advisor_middleware.providers import build_native_advisor_tool_spec

        config = AdvisorConfig(max_uses_per_turn=3)
        spec = build_native_advisor_tool_spec(config)
        assert spec == {
            "type": "advisor_20260301",
            "name": "advisor",
            "model": "claude-opus-4-6",
            "max_uses": 3,
            "max_tokens": 1024,
        }


class TestThreadStateLifecycle:
    def test_thread_state_is_bounded(self) -> None:
        mw = AdvisorMiddleware(max_tracked_threads=3)
        for i in range(10):
            mw._increment_uses(f"t{i}")
        assert list(mw._thread_states) == ["t7", "t8", "t9"]
        # Using a thread refreshes it.
        mw._increment_uses("t7")
        mw._increment_uses("t10")
        assert list(mw._thread_states) == ["t9", "t7", "t10"]

    def test_invalid_max_tracked_threads(self) -> None:
        with pytest.raises(ValueError):
            AdvisorMiddleware(max_tracked_threads=0)

    def test_clear_thread(self) -> None:
        mw = AdvisorMiddleware()
        mw._record_event("t1", "q", "a", 10, "fallback")
        mw._increment_uses("t1")
        mw._increment_uses("t2")

        assert mw.clear_thread("t1") is True
        assert mw.clear_thread("t1") is False
        assert mw.get_events("t1") == []
        assert mw.get_total_uses("t1") == 0
        assert list(mw._thread_states) == ["t2"]

    def test_introspection_does_not_create_state(self) -> None:
        mw = AdvisorMiddleware()
        assert mw.get_events("unknown") == []
        assert mw.get_total_uses("unknown") == 0
        assert mw.get_total_advisor_tokens("unknown") == 0
        assert mw._thread_states == {}
