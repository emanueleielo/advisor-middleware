"""Main middleware class for the Advisor Strategy.

``AdvisorMiddleware`` — implements Anthropic's Advisor Strategy as a
composable DeepAgents middleware. Pairs a fast executor model with a
powerful advisor model that is consulted on-demand for strategic guidance.

**Dual-mode routing**:

- **Native mode** (Anthropic executor): injects the ``advisor_20260301``
  server-side tool spec. The API handles advisor routing internally with
  zero extra round-trips.
- **Fallback mode** (any provider): exposes an ``advisor`` tool backed by
  a direct LLM call to the advisor model. Works with any executor/advisor
  model combination.

**Compatibility note**: Like ``CompactionMiddleware``, this implementation
stores per-turn state on the middleware *instance* (keyed by thread ID)
rather than relying on LangGraph state updates, because LangChain 1.2.x
ignores ``Command(update={...})`` returned from middleware.

See https://claude.com/blog/the-advisor-strategy
"""

from __future__ import annotations

import contextvars
import dataclasses
import logging
import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from langchain.agents.middleware.types import AgentMiddleware
from langchain.tools import ToolRuntime
from langchain_core.messages import AnyMessage, SystemMessage
from pydantic import BaseModel, Field

from advisor_middleware.config import AdvisorConfig
from advisor_middleware.prompts import EXECUTOR_ADVISOR_PROMPT
from advisor_middleware.providers import (
    ainvoke_advisor_fallback,
    build_native_advisor_tool_spec,
    extract_native_advice,
    history_has_native_advice,
    history_has_thinking,
    invoke_advisor_fallback,
    is_anthropic_model,
    native_advisor_model_id,
    with_advisor_beta,
)
from advisor_middleware.state import AdvisorEvent, AdvisorState

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from langchain.agents.middleware.types import AgentState, ModelRequest, ModelResponse
    from langchain.chat_models import BaseChatModel
    from langchain_core.tools import BaseTool
    from langgraph.runtime import Runtime

logger = logging.getLogger(__name__)

_DEFAULT_ADVISOR_MODEL = AdvisorConfig().advisor_model


# ---------------------------------------------------------------------------
# Tool input schema
# ---------------------------------------------------------------------------


class AdvisorToolSchema(BaseModel):
    """Input schema for the advisor tool (fallback mode)."""

    question: str = Field(
        description=(
            "A specific question or decision point for the advisor. "
            "Be precise about what guidance you need — the advisor shares "
            "your full context but benefits from a focused question."
        ),
    )


# ---------------------------------------------------------------------------
# Per-thread advisor state (instance-level, bypasses Command(update={}) bug)
# ---------------------------------------------------------------------------


@dataclass
class _ThreadAdvisorState:
    """Per-thread advisor usage state stored on the middleware instance."""

    turn_uses: int = 0
    """Advisor consultations used in the current turn."""

    total_uses: int = 0
    """Lifetime advisor consultations in this session."""

    events: list[AdvisorEvent] = field(default_factory=list)
    """History of all advisor consultations."""

    turn_counter: int = 0
    """Monotonically increasing turn counter."""

    system_message: SystemMessage | None = None
    """Executor system prompt from the latest model call (before the advisor
    instructions are appended), forwarded to the fallback advisor."""


# ---------------------------------------------------------------------------
# AdvisorMiddleware
# ---------------------------------------------------------------------------


class AdvisorMiddleware(AgentMiddleware):
    """Advisor Strategy middleware for DeepAgents.

    Pairs a fast, cheap executor model with a powerful advisor model.
    The executor runs end-to-end, calling tools and iterating toward a
    solution. When it hits a decision it can't reasonably solve alone,
    it consults the advisor for strategic guidance.

    This inverts the traditional sub-agent pattern: instead of a large
    orchestrator decomposing work into smaller tasks, a small executor
    escalates to a large advisor only when needed.

    **Native mode** (Anthropic executor + Anthropic advisor):

    .. code-block:: python

        mw = AdvisorMiddleware(advisor_model="claude-opus-4-6")
        agent = create_deep_agent(
            model="anthropic:claude-sonnet-4-6",
            middleware=[mw],
        )

    **Cross-provider mode** (any executor + any advisor):

    .. code-block:: python

        mw = AdvisorMiddleware(
            advisor_model="anthropic:claude-opus-4-6",
            config=AdvisorConfig(prefer_native=False),
        )
        agent = create_deep_agent(
            model="openai:gpt-4o",
            middleware=[mw],
        )
    """

    state_schema = AdvisorState

    def __init__(
        self,
        advisor_model: str | BaseChatModel | None = None,
        *,
        config: AdvisorConfig | None = None,
        max_tracked_threads: int = 10_000,
    ) -> None:
        if max_tracked_threads < 1:
            raise ValueError("max_tracked_threads must be >= 1")
        if config is None:
            config = AdvisorConfig() if advisor_model is None else AdvisorConfig(advisor_model=advisor_model)
        elif advisor_model is not None and advisor_model is not config.advisor_model:
            # Both given: the explicit argument wins over the config default,
            # but two different explicit choices are ambiguous.
            if config.advisor_model != _DEFAULT_ADVISOR_MODEL:
                raise ValueError(
                    "advisor_model was passed both directly and in config with different "
                    f"values ({advisor_model!r} vs {config.advisor_model!r}); pass it once."
                )
            config = dataclasses.replace(config, advisor_model=advisor_model)
        self._config = config

        # Lazy-resolve string model IDs on first use
        self._resolved_advisor: BaseChatModel | None = None
        if not isinstance(self._config.advisor_model, str):
            self._resolved_advisor = self._config.advisor_model

        # Per-thread state (keyed by thread_id). Least-recently-used threads
        # are evicted beyond ``max_tracked_threads`` so a long-running server
        # does not keep every conversation's events and system prompt forever;
        # use clear_thread() to free a finished conversation right away.
        self._lock = threading.Lock()
        self._thread_states: OrderedDict[str, _ThreadAdvisorState] = OrderedDict()
        self._max_tracked_threads = max_tracked_threads
        self._fallback_thread_id = f"advisor_{uuid.uuid4().hex[:8]}"

        # Conversation context for standalone (non-agent) use, see set_messages().
        # A context variable, so concurrent loops (threads or asyncio tasks)
        # sharing this middleware each see their own conversation.
        self._standalone_context: contextvars.ContextVar[
            tuple[list[AnyMessage], SystemMessage | None]
        ] = contextvars.ContextVar(f"advisor_standalone_{uuid.uuid4().hex[:8]}", default=([], None))

        # Fallback tool — will be filtered out in native mode
        self.tools: list[BaseTool] = [self._create_advisor_tool()]

    @property
    def config(self) -> AdvisorConfig:
        """The active advisor configuration."""
        return self._config

    # --- Thread state helpers ---

    def _get_thread_id(self) -> str:
        """Extract thread ID from LangGraph config, or use fallback."""
        try:
            from langgraph.config import get_config

            config = get_config()
            thread_id = config.get("configurable", {}).get("thread_id")
            if thread_id is not None:
                return str(thread_id)
        except (RuntimeError, ImportError):
            pass
        return self._fallback_thread_id

    def _state_locked(self, thread_id: str) -> _ThreadAdvisorState:
        """Get or create the state for ``thread_id`` (caller holds ``_lock``).

        Marks the thread as recently used and evicts the oldest threads
        beyond ``max_tracked_threads``.
        """
        ts = self._thread_states.get(thread_id)
        if ts is None:
            ts = self._thread_states[thread_id] = _ThreadAdvisorState()
        self._thread_states.move_to_end(thread_id)
        while len(self._thread_states) > self._max_tracked_threads:
            self._thread_states.popitem(last=False)
        return ts

    def _get_thread_state(self, thread_id: str) -> _ThreadAdvisorState:
        with self._lock:
            return self._state_locked(thread_id)

    def _peek_thread_state(self, thread_id: str) -> _ThreadAdvisorState | None:
        """Read-only lookup that neither creates nor refreshes a thread."""
        with self._lock:
            return self._thread_states.get(thread_id)

    def clear_thread(self, thread_id: str | None = None) -> bool:
        """Forget the advisor state (budget, events, captured system prompt) of a thread.

        Call it when a conversation ends to free memory right away. Note that
        a cleared thread starts again with a fresh ``max_uses_per_session``.

        Args:
            thread_id: Thread to clear. Defaults to the current thread.

        Returns:
            True if state was stored for the thread.
        """
        tid = thread_id or self._get_thread_id()
        with self._lock:
            return self._thread_states.pop(tid, None) is not None

    def _increment_uses(self, thread_id: str) -> None:
        with self._lock:
            ts = self._state_locked(thread_id)
            ts.turn_uses += 1
            ts.total_uses += 1

    def _try_reserve_use(self, thread_id: str) -> bool:
        """Atomically claim one advisor use if the budget allows it.

        Checking the budget and incrementing it in separate steps lets
        parallel tool calls (several advisor calls in one model response,
        run concurrently by the tool node) all pass the check before any of
        them increments, overrunning both per-turn and per-session caps.
        """
        with self._lock:
            ts = self._state_locked(thread_id)
            if self._remaining_for(ts) <= 0:
                return False
            ts.turn_uses += 1
            ts.total_uses += 1
            return True

    def _release_use(self, thread_id: str) -> None:
        """Give back a use claimed by :meth:`_try_reserve_use` that failed."""
        with self._lock:
            ts = self._thread_states.get(thread_id)
            if ts is not None:
                ts.turn_uses = max(0, ts.turn_uses - 1)
                ts.total_uses = max(0, ts.total_uses - 1)

    def _reset_turn_uses(self, thread_id: str) -> None:
        with self._lock:
            ts = self._state_locked(thread_id)
            ts.turn_uses = 0
            ts.turn_counter += 1

    def _record_event(
        self,
        thread_id: str,
        question: str,
        advice: str,
        tokens: int,
        strategy: str,
    ) -> None:
        with self._lock:
            ts = self._state_locked(thread_id)
            ts.events.append(
                AdvisorEvent(
                    turn=ts.turn_counter,
                    question=question,
                    advice=advice,
                    advisor_tokens=tokens,
                    strategy=strategy,
                )
            )

    def _remaining_uses(self, thread_id: str) -> int:
        """How many advisor calls the executor can still make this turn."""
        ts = self._get_thread_state(thread_id)
        with self._lock:
            return self._remaining_for(ts)

    def _remaining_for(self, ts: _ThreadAdvisorState) -> int:
        """Remaining budget for a thread state. Caller must hold ``_lock``."""
        turn_remaining = self._config.max_uses_per_turn - ts.turn_uses

        if self._config.max_uses_per_session is not None:
            session_remaining = self._config.max_uses_per_session - ts.total_uses
            return max(0, min(turn_remaining, session_remaining))

        return max(0, turn_remaining)

    # --- Advisor model resolution ---

    def _resolve_advisor(self) -> BaseChatModel:
        """Lazily resolve the advisor model from a string ID."""
        if self._resolved_advisor is not None:
            return self._resolved_advisor

        model_id = self._config.advisor_model
        if isinstance(model_id, str):
            try:
                from deepagents._models import resolve_model

                self._resolved_advisor = resolve_model(model_id)
            except ImportError:
                from langchain.chat_models import init_chat_model

                self._resolved_advisor = init_chat_model(model_id)
        else:
            self._resolved_advisor = model_id

        return self._resolved_advisor

    # --- System prompt injection ---

    @staticmethod
    def _append_to_system_message(
        system_message: SystemMessage | None,
        text: str,
    ) -> SystemMessage:
        """Append text to a system message (local implementation).

        Mirrors ``deepagents.middleware._utils.append_to_system_message``
        but avoids the import dependency so the package works standalone.
        """
        from langchain_core.messages import ContentBlock

        new_content: list[ContentBlock] = (
            list(system_message.content_blocks) if system_message else []
        )
        if new_content:
            text = f"\n\n{text}"
        new_content.append({"type": "text", "text": text})
        return SystemMessage(content_blocks=new_content)

    # --- Turn boundary: one agent invocation ---

    def before_agent(self, state: AgentState[Any], runtime: Runtime[Any]) -> None:
        """Start a new advisor turn: reset the per-turn budget.

        A "turn" is one agent invocation (one user request), which may span
        many model calls and tool calls.
        """
        self._reset_turn_uses(self._get_thread_id())

    async def abefore_agent(self, state: AgentState[Any], runtime: Runtime[Any]) -> None:
        """Async version of :meth:`before_agent`."""
        self._reset_turn_uses(self._get_thread_id())

    # --- Core: wrap_model_call ---

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        """Intercept each LLM call to inject the advisor capability.

        In native mode, replaces the fallback tool with the Anthropic
        ``advisor_20260301`` spec. In fallback mode, keeps the tool and
        handles invocation via direct LLM call.
        """
        thread_id = self._get_thread_id()
        request = self._prepare_request(request, thread_id)
        response = handler(request)
        self._record_native_uses(thread_id, response)
        return response

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        """Async version of :meth:`wrap_model_call`."""
        thread_id = self._get_thread_id()
        request = self._prepare_request(request, thread_id)
        response = await handler(request)
        self._record_native_uses(thread_id, response)
        return response

    def _record_native_uses(self, thread_id: str, response: object) -> None:
        """Count server-side advisor consultations found in a model response.

        In native mode the API runs the advisor itself; the only trace is an
        ``advisor_tool_result`` block in the executor's reply. Counting them
        keeps ``max_uses_per_session`` and the introspection API working.
        Failed consultations (``advisor_tool_result_error``) are not counted.
        """
        for advice in extract_native_advice(response):
            self._increment_uses(thread_id)
            self._record_event(thread_id, "", advice, 0, "native")

    def _prepare_request(
        self,
        request: ModelRequest,
        thread_id: str,
    ) -> ModelRequest:
        """Prepare the model request with advisor capability.

        Handles native vs fallback routing and system prompt injection.
        """
        remaining = self._remaining_uses(thread_id)

        # Once the executor's history holds thinking blocks, the system prompt
        # and the tool set must stay byte-identical: the blocks are bound to
        # the prefix that produced them, and models that check history edits
        # (Claude Opus 5.5, Sonnet 5.5, Fable 5.x) reject a request whose
        # tools or system prompt changed with a 400. So the advertised budget
        # stays at the per-turn value and the tool is never removed. The
        # fallback tool still enforces the budget itself; the native tool can
        # then only be capped per request (``max_uses``).
        stable_prefix = history_has_thinking(request.messages)
        offered = self._config.max_uses_per_turn if stable_prefix else remaining
        if stable_prefix and remaining <= 0:
            logger.debug(
                "Advisor budget spent on thread %s; keeping the advisor tool so the "
                "executor's thinking blocks stay valid",
                thread_id,
            )

        # Remember the executor's own system prompt for the fallback advisor;
        # the tool only sees graph state, which does not include it.
        self._get_thread_state(thread_id).system_message = request.system_message

        # --- Native mode: Anthropic executor ---
        # Only when the advisor is an Anthropic model too: the server-side tool
        # cannot consult other providers, so e.g. an OpenAI advisor must keep
        # using the fallback tool even with an Anthropic executor.
        use_native = (
            self._config.prefer_native
            and is_anthropic_model(request.model)
            and native_advisor_model_id(self._config.advisor_model) is not None
        )

        if use_native:
            # Remove the fallback advisor tool; inject native spec
            filtered_tools = [
                t for t in request.tools
                if getattr(t, "name", None) != "advisor"
            ]
            if offered > 0:
                native_spec = build_native_advisor_tool_spec(self._config)
                # Update max_uses to reflect remaining budget
                native_spec["max_uses"] = offered
                request = request.override(tools=[*filtered_tools, native_spec])
            else:
                request = request.override(tools=filtered_tools)
                # Without the tool, langchain-anthropic stops sending the
                # advisor beta header, and the API then rejects the
                # advisor_tool_result blocks already in the history.
                if history_has_native_advice(request.messages):
                    request = request.override(
                        model_settings=with_advisor_beta(request.model, request.model_settings)
                    )
        else:
            # Fallback mode: keep tool if budget allows, remove if exhausted
            if offered <= 0:
                filtered_tools = [
                    t for t in request.tools
                    if getattr(t, "name", None) != "advisor"
                ]
                request = request.override(tools=filtered_tools)

        # --- Inject executor system prompt ---
        if offered > 0:
            prompt = EXECUTOR_ADVISOR_PROMPT.format(remaining_uses=offered)
            new_system = self._append_to_system_message(
                request.system_message, prompt
            )
            request = request.override(system_message=new_system)

        return request

    # --- Fallback advisor tool ---

    def set_messages(self, messages: list[AnyMessage], system_message: SystemMessage | None = None) -> None:
        """Set the current conversation messages for standalone (non-DeepAgents) use.

        When running outside DeepAgents, the advisor tool cannot access
        agent state via ``ToolRuntime``. Call this method before each
        executor turn to keep the advisor's context up to date.

        The context is stored per thread / asyncio task (a context variable):
        concurrent loops sharing one middleware do not see each other's
        conversation. Call it in the same thread or task that runs the tool
        (asyncio tasks inherit the value from the task that created them).

        Args:
            messages: Current conversation messages.
            system_message: Current system message.
        """
        self._standalone_context.set((list(messages), system_message))

    def _create_advisor_tool(self) -> BaseTool:
        """Create the fallback advisor tool for cross-provider mode.

        This tool is automatically filtered out when native mode is active.

        The tool works in two modes:

        - **DeepAgents mode**: receives ``runtime: ToolRuntime`` with access
          to agent state (messages, system prompt).
        - **Standalone mode**: reads the messages set via :meth:`set_messages`
          in the current thread or task. This enables use outside DeepAgents
          (e.g., in a manual agent loop with ``bind_tools``).
        """
        from langchain_core.tools import StructuredTool

        middleware = self  # closure reference

        def _get_context(
            runtime: ToolRuntime | None, thread_id: str
        ) -> tuple[list[AnyMessage], SystemMessage | None]:
            """Get conversation context for the advisor.

            Inside an agent the context comes from graph state (injected
            ``runtime``) plus the system prompt captured in
            ``wrap_model_call``. Standalone (outside an agent), it comes from
            messages set via ``set_messages()``.
            """
            state = getattr(runtime, "state", None)
            if isinstance(state, dict) and state.get("messages") is not None:
                ts = middleware._get_thread_state(thread_id)
                return list(state["messages"]), ts.system_message
            standalone_messages, standalone_system = middleware._standalone_context.get()
            return list(standalone_messages), standalone_system

        def advisor_sync(question: str, runtime: ToolRuntime = None) -> str:  # type: ignore[assignment]
            """Consult the advisor for strategic guidance (sync)."""
            thread_id = middleware._get_thread_id()

            if not middleware._try_reserve_use(thread_id):
                return (
                    "Advisor consultation limit reached for this turn. "
                    "Proceed with your best judgment."
                )

            try:
                advisor_model = middleware._resolve_advisor()
                messages, system_message = _get_context(runtime, thread_id)

                advice, tokens = invoke_advisor_fallback(
                    advisor_model=advisor_model,
                    messages=messages,
                    system_message=system_message,
                    question=question,
                    config=middleware._config,
                )

                middleware._record_event(
                    thread_id, question, advice, tokens, "fallback"
                )

                remaining_after = middleware._remaining_uses(thread_id)
                return (
                    f"{advice}\n\n"
                    f"[Advisor consultations remaining this turn: {remaining_after}]"
                )

            except Exception as exc:
                middleware._release_use(thread_id)
                logger.warning("Advisor fallback failed: %s", exc, exc_info=True)
                # Only the exception type reaches the executor: provider error
                # messages can include request details or partial credentials,
                # and the executor's output may be shown to end users.
                return (
                    f"Advisor consultation failed ({type(exc).__name__}). "
                    f"Proceed with your best judgment."
                )

        async def advisor_async(question: str, runtime: ToolRuntime = None) -> str:  # type: ignore[assignment]
            """Consult the advisor for strategic guidance (async)."""
            thread_id = middleware._get_thread_id()

            if not middleware._try_reserve_use(thread_id):
                return (
                    "Advisor consultation limit reached for this turn. "
                    "Proceed with your best judgment."
                )

            try:
                advisor_model = middleware._resolve_advisor()
                messages, system_message = _get_context(runtime, thread_id)

                advice, tokens = await ainvoke_advisor_fallback(
                    advisor_model=advisor_model,
                    messages=messages,
                    system_message=system_message,
                    question=question,
                    config=middleware._config,
                )

                middleware._record_event(
                    thread_id, question, advice, tokens, "fallback"
                )

                remaining_after = middleware._remaining_uses(thread_id)
                return (
                    f"{advice}\n\n"
                    f"[Advisor consultations remaining this turn: {remaining_after}]"
                )

            except Exception as exc:
                middleware._release_use(thread_id)
                logger.warning("Advisor fallback failed: %s", exc, exc_info=True)
                # Only the exception type reaches the executor: provider error
                # messages can include request details or partial credentials,
                # and the executor's output may be shown to end users.
                return (
                    f"Advisor consultation failed ({type(exc).__name__}). "
                    f"Proceed with your best judgment."
                )

        return StructuredTool.from_function(
            name="advisor",
            func=advisor_sync,
            coroutine=advisor_async,
            description=(
                "Consult a more powerful advisor model for strategic guidance. "
                "Use when facing architectural decisions, complex debugging, "
                "trade-off evaluations, or multi-step planning. The advisor "
                "shares your full conversation context."
            ),
            infer_schema=False,
            args_schema=AdvisorToolSchema,
        )

    # --- Introspection ---

    def get_events(self, thread_id: str | None = None) -> list[AdvisorEvent]:
        """Return advisor consultation history for a thread.

        Args:
            thread_id: Thread to query. Defaults to the current thread.

        Returns:
            List of ``AdvisorEvent`` dicts.
        """
        tid = thread_id or self._get_thread_id()
        ts = self._peek_thread_state(tid)
        return list(ts.events) if ts is not None else []

    def get_total_uses(self, thread_id: str | None = None) -> int:
        """Return total advisor consultations for a thread."""
        tid = thread_id or self._get_thread_id()
        ts = self._peek_thread_state(tid)
        return ts.total_uses if ts is not None else 0

    def get_total_advisor_tokens(self, thread_id: str | None = None) -> int:
        """Return total tokens consumed by the advisor for a thread."""
        tid = thread_id or self._get_thread_id()
        ts = self._peek_thread_state(tid)
        return sum(e["advisor_tokens"] for e in ts.events) if ts is not None else 0
