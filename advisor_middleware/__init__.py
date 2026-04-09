"""Advisor Middleware for DeepAgents.

Open-source implementation of Anthropic's
`Advisor Strategy <https://claude.com/blog/the-advisor-strategy>`_.
Pairs a powerful advisor model (Opus) with a fast executor model
(Sonnet/Haiku) — the executor runs end-to-end and consults the advisor
only when facing decisions it can't reasonably solve alone.

**Dual-mode routing**:

- **Native** (Anthropic executor): zero-overhead ``advisor_20260301`` tool
- **Fallback** (any provider): cross-provider LLM call to the advisor

Usage::

    from advisor_middleware import AdvisorMiddleware

    mw = AdvisorMiddleware(advisor_model="claude-opus-4-6")
    agent = create_deep_agent(
        model="anthropic:claude-sonnet-4-6",
        middleware=[mw],
    )
"""

from advisor_middleware.config import AdvisorConfig, ContextCurationConfig
from advisor_middleware.middleware import AdvisorMiddleware
from advisor_middleware.providers import is_anthropic_model
from advisor_middleware.state import AdvisorEvent, AdvisorState

__all__ = [
    "AdvisorConfig",
    "AdvisorEvent",
    "AdvisorMiddleware",
    "AdvisorState",
    "ContextCurationConfig",
    "is_anthropic_model",
]
