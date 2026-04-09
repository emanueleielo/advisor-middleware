"""Basic usage examples for advisor-middleware.

Shows native Anthropic, cross-provider, and composable middleware setups.
See https://claude.com/blog/the-advisor-strategy
"""

from deepagents import create_deep_agent
from deepagents.backends import FilesystemBackend

from advisor_middleware import AdvisorConfig, AdvisorMiddleware, ContextCurationConfig


def native_anthropic() -> None:
    """Native mode — Anthropic executor + Opus advisor (zero overhead).

    The middleware detects that the executor is Anthropic and injects the
    native ``advisor_20260301`` tool spec. The API handles advisor routing
    server-side with no extra round-trips.
    """

    backend = FilesystemBackend(root_dir="/data/workspace")

    mw = AdvisorMiddleware(advisor_model="claude-opus-4-6")

    agent = create_deep_agent(
        model="anthropic:claude-sonnet-4-6",
        system_prompt="You are a senior software engineer.",
        backend=backend,
        middleware=[mw],
    )

    result = agent.invoke(
        {"messages": [("human", "Redesign the authentication module for better security")]}
    )
    print(result)

    # Inspect advisor usage
    print(f"Total advisor consultations: {mw.get_total_uses()}")
    print(f"Total advisor tokens: {mw.get_total_advisor_tokens()}")


def cross_provider() -> None:
    """Cross-provider mode — any executor + any advisor.

    Uses the fallback tool backed by a direct LLM call. Works with
    any model combination (e.g., GPT-4o executor + Opus advisor).
    """

    backend = FilesystemBackend(root_dir="/data/workspace")

    mw = AdvisorMiddleware(
        config=AdvisorConfig(
            advisor_model="anthropic:claude-opus-4-6",
            prefer_native=False,  # force fallback mode
            max_uses_per_turn=2,
            temperature=0.7,
            context=ContextCurationConfig(
                max_context_messages=15,  # trim context for cost savings
            ),
        ),
    )

    agent = create_deep_agent(
        model="openai:gpt-4o",
        system_prompt="You are a coding assistant.",
        backend=backend,
        middleware=[mw],
    )

    result = agent.invoke(
        {"messages": [("human", "Add pagination to the REST API")]}
    )
    print(result)


def with_compact_middleware() -> None:
    """Composable — advisor + compaction middleware together.

    Shows how advisor-middleware composes with compact-middleware
    for both intelligent guidance and long-conversation support.
    """

    from compact_middleware import CompactionMiddleware, CompactionToolMiddleware

    backend = FilesystemBackend(root_dir="/data/workspace")

    # Advisor for strategic decisions
    advisor_mw = AdvisorMiddleware(advisor_model="claude-opus-4-6")

    # Compaction for long conversations
    compact_mw = CompactionMiddleware(
        model="anthropic:claude-sonnet-4-6",
        backend=backend,
    )
    compact_tool_mw = CompactionToolMiddleware(compact_mw)

    agent = create_deep_agent(
        model="anthropic:claude-sonnet-4-6",
        system_prompt="You are a senior engineer.",
        backend=backend,
        middleware=[advisor_mw, compact_mw, compact_tool_mw],
    )

    result = agent.invoke(
        {"messages": [("human", "Refactor the entire payment processing pipeline")]}
    )
    print(result)

    # Both middleware tracked independently
    print(f"Advisor calls: {advisor_mw.get_total_uses()}")
    print(f"Advisor tokens: {advisor_mw.get_total_advisor_tokens()}")


def haiku_executor() -> None:
    """Cost-optimized — Haiku executor + Opus advisor.

    85% cheaper than Sonnet solo while maintaining strong performance
    on complex tasks (BrowseComp: 41.2% vs 19.7% Haiku solo).
    """

    backend = FilesystemBackend(root_dir="/data/workspace")

    mw = AdvisorMiddleware(
        config=AdvisorConfig(
            advisor_model="claude-opus-4-6",
            max_uses_per_turn=3,
            max_uses_per_session=15,  # budget cap for the session
        ),
    )

    agent = create_deep_agent(
        model="anthropic:claude-haiku-4-5-20251001",
        system_prompt="You are a helpful coding assistant.",
        backend=backend,
        middleware=[mw],
    )

    result = agent.invoke(
        {"messages": [("human", "Debug the failing CI pipeline")]}
    )
    print(result)


if __name__ == "__main__":
    native_anthropic()
