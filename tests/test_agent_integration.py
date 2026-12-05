"""End-to-end tests running AdvisorMiddleware inside a real LangChain agent."""

from __future__ import annotations

import pytest
from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage

from advisor_middleware import AdvisorConfig, AdvisorMiddleware
from tests.fakes import ScriptedChatModel, advisor_call

THREAD = {"configurable": {"thread_id": "thread-1"}}


def _run(mw: AdvisorMiddleware, executor: ScriptedChatModel, task: str = "Fix bug #42") -> dict:
    agent = create_agent(model=executor, system_prompt="You are the EXECUTOR.", middleware=[mw])
    return agent.invoke({"messages": [HumanMessage(content=task)]}, THREAD)


class TestFallbackInsideAgent:
    def test_advisor_sees_conversation_and_system_prompt(self) -> None:
        advisor = ScriptedChatModel(replies=[AIMessage(content="Check the cache key.")])
        executor = ScriptedChatModel(replies=[advisor_call("Where is the bug?"), AIMessage(content="fixed")])
        mw = AdvisorMiddleware(config=AdvisorConfig(advisor_model=advisor))

        out = _run(mw, executor)

        assert len(advisor.calls) == 1
        advisor_input = "\n".join(str(m.content) for m in advisor.calls[0])
        assert "Fix bug #42" in advisor_input
        assert "You are the EXECUTOR." in advisor_input
        assert "Where is the bug?" in advisor_input
        # The advisor instructions appended for the executor are not forwarded
        assert "## Advisor Tool" not in advisor_input
        assert out["messages"][2].content.startswith("Check the cache key.")
        assert mw.get_total_uses("thread-1") == 1


class TestStandalone:
    def test_set_messages_context_used_outside_an_agent(self) -> None:
        advisor = ScriptedChatModel(replies=[AIMessage(content="advice")])
        mw = AdvisorMiddleware(config=AdvisorConfig(advisor_model=advisor))
        mw.set_messages([HumanMessage(content="standalone task")])

        result = mw.tools[0].invoke({"question": "help?"})

        assert result.startswith("advice")
        assert "standalone task" in str(advisor.calls[0][-1].content)


    def test_concurrent_standalone_loops_keep_their_own_context(self) -> None:
        import threading

        class EchoAdvisor(ScriptedChatModel):
            def _generate(self, messages, *args, **kwargs):  # type: ignore[no-untyped-def]
                from langchain_core.outputs import ChatGeneration, ChatResult

                return ChatResult(generations=[ChatGeneration(message=AIMessage(content=str(messages[-1].content)))])

        mw = AdvisorMiddleware(config=AdvisorConfig(advisor_model=EchoAdvisor(), max_uses_per_turn=10))
        both_set = threading.Barrier(2)
        seen: dict[str, str] = {}

        def loop(name: str) -> None:
            mw.set_messages([HumanMessage(content=f"task of {name}")])
            both_set.wait()  # the other loop has called set_messages too
            seen[name] = mw.tools[0].invoke({"question": "help?"})

        threads = [threading.Thread(target=loop, args=(n,)) for n in ("alice", "bob")]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert "task of alice" in seen["alice"] and "task of bob" not in seen["alice"]
        assert "task of bob" in seen["bob"] and "task of alice" not in seen["bob"]

    async def test_concurrent_async_loops_keep_their_own_context(self) -> None:
        import asyncio

        advisor = ScriptedChatModel(replies=[AIMessage(content="a"), AIMessage(content="b")])
        mw = AdvisorMiddleware(config=AdvisorConfig(advisor_model=advisor, max_uses_per_turn=10))

        async def loop(name: str) -> None:
            mw.set_messages([HumanMessage(content=f"task of {name}")])
            await asyncio.sleep(0.01)  # let the other loop set its messages
            await mw.tools[0].ainvoke({"question": name})

        await asyncio.gather(loop("alice"), loop("bob"))

        assert len(advisor.calls) == 2
        for call in advisor.calls:
            body = str(call[-1].content)
            asker = "alice" if "<question>\nalice" in body else "bob"
            other = "bob" if asker == "alice" else "alice"
            assert f"task of {asker}" in body and f"task of {other}" not in body


class TestBudgetUnderConcurrency:
    async def test_parallel_calls_cannot_exceed_session_cap(self) -> None:
        import asyncio

        class SlowAdvisor(ScriptedChatModel):
            async def _agenerate(self, *args, **kwargs):  # type: ignore[no-untyped-def]
                await asyncio.sleep(0.02)
                return self._generate(*args, **kwargs)

        advisor = SlowAdvisor(replies=[AIMessage(content=f"advice {i}") for i in range(5)])
        mw = AdvisorMiddleware(
            config=AdvisorConfig(advisor_model=advisor, max_uses_per_turn=5, max_uses_per_session=2)
        )
        tool = mw.tools[0]

        results = await asyncio.gather(*(tool.ainvoke({"question": f"q{i}"}) for i in range(5)))

        assert sum(r.startswith("advice") for r in results) == 2
        assert len(advisor.calls) == 2
        assert mw.get_total_uses() == 2

    def test_failed_call_does_not_consume_budget(self) -> None:
        class BrokenAdvisor(ScriptedChatModel):
            def _generate(self, *args, **kwargs):  # type: ignore[no-untyped-def]
                raise RuntimeError("provider down")

        mw = AdvisorMiddleware(config=AdvisorConfig(advisor_model=BrokenAdvisor(), max_uses_per_session=1))
        result = mw.tools[0].invoke({"question": "q"})
        assert "failed" in result
        assert mw.get_total_uses() == 0

    def test_error_details_not_returned_to_executor(self) -> None:
        class LeakyAdvisor(ScriptedChatModel):
            def _generate(self, *args, **kwargs):  # type: ignore[no-untyped-def]
                raise RuntimeError("401 Incorrect API key provided: sk-proj-SECRET123")

        mw = AdvisorMiddleware(config=AdvisorConfig(advisor_model=LeakyAdvisor()))
        result = mw.tools[0].invoke({"question": "q"})
        assert "SECRET123" not in result
        assert "RuntimeError" in result


class TestRouting:
    def _tools_seen(self, advisor_model: str) -> list:
        from langchain.agents.middleware.types import ModelRequest

        executor = ScriptedChatModel(provider="anthropic")
        mw = AdvisorMiddleware(config=AdvisorConfig(advisor_model=advisor_model))
        request = ModelRequest(model=executor, messages=[HumanMessage(content="hi")], tools=list(mw.tools))
        return mw._prepare_request(request, "t").tools

    def test_anthropic_executor_and_advisor_use_native_tool(self) -> None:
        tools = self._tools_seen("anthropic:claude-opus-4-6")
        assert tools == [
            {
                "type": "advisor_20260301",
                "name": "advisor",
                "model": "claude-opus-4-6",
                "max_uses": 3,
                "max_tokens": 1024,
            }
        ]

    def test_non_anthropic_advisor_keeps_fallback_tool(self) -> None:
        tools = self._tools_seen("openai:gpt-4o")
        assert [getattr(t, "name", None) for t in tools] == ["advisor"]
        assert not any(isinstance(t, dict) for t in tools)


class TestStablePrefixWithThinking:
    """Thinking blocks are bound to the system prompt and tools that produced them."""

    _THINKING_REPLY = AIMessage(
        content=[
            {"type": "thinking", "thinking": "", "signature": "sig"},
            {"type": "text", "text": "working"},
        ]
    )

    def _prepare(self, mw: AdvisorMiddleware, messages: list, provider: str = "anthropic"):  # type: ignore[no-untyped-def]
        from langchain.agents.middleware.types import ModelRequest
        from langchain_core.messages import SystemMessage

        request = ModelRequest(
            model=ScriptedChatModel(provider=provider),
            system_message=SystemMessage(content="SYS"),
            messages=messages,
            tools=list(mw.tools),
        )
        return mw._prepare_request(request, "t")

    def test_native_tool_and_prompt_unchanged_after_budget_is_spent(self) -> None:
        mw = AdvisorMiddleware(config=AdvisorConfig(advisor_model="claude-opus-4-6", max_uses_per_turn=2))
        first = self._prepare(mw, [HumanMessage(content="hi")])

        history = [HumanMessage(content="hi"), self._THINKING_REPLY]
        mw._increment_uses("t")
        after_one = self._prepare(mw, history)
        mw._increment_uses("t")
        after_all = self._prepare(mw, history)

        for later in (after_one, after_all):
            assert later.tools == first.tools
            assert later.system_message.content == first.system_message.content
        assert first.tools[0]["max_uses"] == 2

    def test_fallback_tool_kept_after_budget_is_spent(self) -> None:
        mw = AdvisorMiddleware(config=AdvisorConfig(advisor_model="claude-opus-4-6", prefer_native=False))
        first = self._prepare(mw, [HumanMessage(content="hi")])
        for _ in range(3):
            mw._increment_uses("t")
        later = self._prepare(mw, [HumanMessage(content="hi"), self._THINKING_REPLY])

        assert [t.name for t in later.tools] == ["advisor"]
        assert later.system_message.content == first.system_message.content

    def test_without_thinking_spent_budget_still_removes_the_tool(self) -> None:
        mw = AdvisorMiddleware(config=AdvisorConfig(advisor_model="claude-opus-4-6", max_uses_per_turn=1))
        mw._increment_uses("t")
        later = self._prepare(mw, [HumanMessage(content="hi"), AIMessage(content="plain")])
        assert later.tools == []
        assert "## Advisor Tool" not in str(later.system_message.content)


class TestDisabledBudget:
    @pytest.mark.parametrize("prefer_native", [True, False])
    @pytest.mark.parametrize("thinking", [True, False])
    def test_zero_budget_never_offers_the_advisor(self, prefer_native: bool, thinking: bool) -> None:
        from langchain.agents.middleware.types import ModelRequest

        mw = AdvisorMiddleware(
            config=AdvisorConfig(advisor_model="claude-opus-4-6", max_uses_per_turn=0, prefer_native=prefer_native)
        )
        history = [HumanMessage(content="hi")]
        if thinking:
            history.append(TestStablePrefixWithThinking._THINKING_REPLY)
        request = ModelRequest(
            model=ScriptedChatModel(provider="anthropic"), messages=history, tools=list(mw.tools)
        )
        prepared = mw._prepare_request(request, "t")

        assert prepared.tools == []
        assert prepared.system_message is None

    def test_zero_budget_tool_refuses_direct_calls(self) -> None:
        advisor = ScriptedChatModel(replies=[AIMessage(content="advice")])
        mw = AdvisorMiddleware(config=AdvisorConfig(advisor_model=advisor, max_uses_per_turn=0))
        assert "limit reached" in mw.tools[0].invoke({"question": "q"})
        assert advisor.calls == []


class TestTurnBudget:
    def test_per_turn_cap_spans_model_calls_in_one_invocation(self) -> None:
        advisor = ScriptedChatModel(replies=[AIMessage(content=f"advice {i}") for i in range(3)])
        executor = ScriptedChatModel(
            replies=[advisor_call("first", "c1"), advisor_call("second", "c2"), AIMessage(content="done")]
        )
        mw = AdvisorMiddleware(config=AdvisorConfig(advisor_model=advisor, max_uses_per_turn=1))

        out = _run(mw, executor)

        tool_results = [m.content for m in out["messages"] if m.type == "tool"]
        assert tool_results[0].startswith("advice 0")
        assert "limit reached" in tool_results[1]
        assert len(advisor.calls) == 1
        # Once the budget is spent the tool is no longer offered or advertised
        assert "## Advisor Tool" not in str(executor.calls[2][0].content)

    def test_budget_resets_on_next_invocation(self) -> None:
        advisor = ScriptedChatModel(replies=[AIMessage(content="a1"), AIMessage(content="a2")])
        executor = ScriptedChatModel(
            replies=[advisor_call("q1"), AIMessage(content="ok"), advisor_call("q2"), AIMessage(content="ok")]
        )
        mw = AdvisorMiddleware(config=AdvisorConfig(advisor_model=advisor, max_uses_per_turn=1))
        agent = create_agent(model=executor, middleware=[mw])

        agent.invoke({"messages": [HumanMessage(content="one")]}, THREAD)
        agent.invoke({"messages": [HumanMessage(content="two")]}, THREAD)

        assert len(advisor.calls) == 2
        assert [e["turn"] for e in mw.get_events("thread-1")] == [1, 2]


def _native_reply(result: dict) -> AIMessage:
    return AIMessage(
        content=[
            {"type": "text", "text": "consulting"},
            {"type": "server_tool_use", "id": "srvtoolu_1", "name": "advisor", "input": {}},
            {"type": "advisor_tool_result", "tool_use_id": "srvtoolu_1", "content": result},
            {"type": "text", "text": "done"},
        ]
    )


class TestNativeTracking:
    def test_native_uses_counted_and_session_cap_enforced(self) -> None:
        from langgraph.checkpoint.memory import InMemorySaver

        executor = ScriptedChatModel(
            provider="anthropic",
            replies=[
                _native_reply({"type": "advisor_result", "text": "Use a lock.", "stop_reason": "end_turn"}),
                AIMessage(content="second turn"),
            ],
        )
        mw = AdvisorMiddleware(config=AdvisorConfig(advisor_model="claude-opus-4-6", max_uses_per_session=1))
        agent = create_agent(model=executor, middleware=[mw], checkpointer=InMemorySaver())
        tools_seen: list = []
        original_bind = ScriptedChatModel.bind_tools

        def spy_bind(self, tools, **kwargs):  # type: ignore[no-untyped-def]
            tools_seen.append(tools)
            return original_bind(self, tools, **kwargs)

        ScriptedChatModel.bind_tools = spy_bind  # type: ignore[method-assign]
        try:
            agent.invoke({"messages": [HumanMessage(content="one")]}, THREAD)
            agent.invoke({"messages": [HumanMessage(content="two")]}, THREAD)
        finally:
            ScriptedChatModel.bind_tools = original_bind  # type: ignore[method-assign]

        assert mw.get_total_uses("thread-1") == 1
        events = mw.get_events("thread-1")
        assert [(e["strategy"], e["advice"]) for e in events] == [("native", "Use a lock.")]
        # First call offers the native tool; once the session cap is spent it is gone...
        assert any(isinstance(t, dict) and t["type"] == "advisor_20260301" for t in tools_seen[0])
        assert len(executor.calls) == 2
        assert not any(isinstance(t, dict) for tools in tools_seen[1:] for t in tools)
        # ...but the beta header stays, since the history holds advisor results.
        assert "advisor-tool-2026-03-01" in executor.call_kwargs[1]["betas"]


class TestExtractNativeAdvice:
    def test_result_kinds(self) -> None:
        from advisor_middleware.providers import REDACTED_ADVICE, extract_native_advice

        plain = _native_reply({"type": "advisor_result", "text": "plain", "stop_reason": "end_turn"})
        redacted = _native_reply({"type": "advisor_redacted_result", "encrypted_content": "x", "stop_reason": "end_turn"})
        failed = _native_reply({"type": "advisor_tool_result_error", "error_code": "max_uses_exceeded"})

        assert extract_native_advice(plain) == ["plain"]
        assert extract_native_advice(redacted) == [REDACTED_ADVICE]
        assert extract_native_advice(failed) == []
        assert extract_native_advice(AIMessage(content="no advisor")) == []


class TestAdvisorCallOptions:
    def test_temperature_not_sent_by_default(self) -> None:
        advisor = ScriptedChatModel(replies=[AIMessage(content="a")])
        AdvisorMiddleware(config=AdvisorConfig(advisor_model=advisor)).tools[0].invoke({"question": "q"})
        assert "temperature" not in advisor.call_kwargs[0]
        assert advisor.call_kwargs[0]["max_tokens"] == 1024

    def test_temperature_sent_when_configured(self) -> None:
        advisor = ScriptedChatModel(replies=[AIMessage(content="a")])
        AdvisorMiddleware(config=AdvisorConfig(advisor_model=advisor, temperature=0.2)).tools[0].invoke(
            {"question": "q"}
        )
        assert advisor.call_kwargs[0]["temperature"] == 0.2


class TestAsyncAgent:
    async def test_ainvoke_fallback_with_context_and_budget(self) -> None:
        advisor = ScriptedChatModel(replies=[AIMessage(content="async advice")])
        executor = ScriptedChatModel(
            replies=[advisor_call("first", "c1"), advisor_call("second", "c2"), AIMessage(content="done")]
        )
        mw = AdvisorMiddleware(config=AdvisorConfig(advisor_model=advisor, max_uses_per_turn=1))
        agent = create_agent(model=executor, system_prompt="ASYNC-SYS", middleware=[mw])

        out = await agent.ainvoke({"messages": [HumanMessage(content="async task")]}, THREAD)

        tool_results = [m.content for m in out["messages"] if m.type == "tool"]
        assert tool_results[0].startswith("async advice")
        assert "limit reached" in tool_results[1]
        body = str(advisor.calls[0][-1].content)
        assert "async task" in body and "ASYNC-SYS" in body
        assert [e["turn"] for e in mw.get_events("thread-1")] == [1]
