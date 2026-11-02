"""End-to-end tests running AdvisorMiddleware inside a real LangChain agent."""

from __future__ import annotations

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
