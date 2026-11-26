"""State types for the Advisor Middleware.

Defines the advisor event structure and the state schema used to track
advisor consultations across agent turns.
"""

from __future__ import annotations

from typing import Annotated, Any, NotRequired

from langchain.agents.middleware.types import AgentState, PrivateStateAttr
from typing_extensions import TypedDict


class AdvisorEvent(TypedDict):
    """Represents a single advisor consultation.

    Attributes:
        turn: The agent turn number when the consultation occurred.
        question: What the executor asked the advisor.
        advice: The advisor's response.
        advisor_tokens: Tokens consumed by the advisor for this consultation.
        strategy: Whether the native API tool or cross-provider fallback was used.
    """

    turn: int
    question: str
    advice: str
    advisor_tokens: int
    strategy: str  # "native" | "fallback"


class AdvisorState(AgentState[Any]):
    """State schema for the Advisor Middleware.

    Extends AgentState with private fields for tracking advisor usage.
    All fields use ``PrivateStateAttr`` so they are not leaked to parent graphs.
    """

    _advisor_events: Annotated[NotRequired[list[AdvisorEvent] | None], PrivateStateAttr]
    """History of advisor consultations in this session."""

    _advisor_uses_this_turn: Annotated[NotRequired[int], PrivateStateAttr]
    """Advisor consultations used in the current turn."""

    _advisor_uses_total: Annotated[NotRequired[int], PrivateStateAttr]
    """Lifetime advisor consultations in this session."""
