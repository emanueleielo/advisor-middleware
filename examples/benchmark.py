"""A/B Benchmark — Haiku solo vs Haiku + Opus Advisor on a complex async debugging task.

The task: a distributed task queue with connection pooling, circuit breaker,
rate limiting, and retry logic spread across 4 files. Multiple interacting
bugs cause tasks to be silently dropped under load. The agent must read all
files, understand the interactions, and fix every bug.

This is where the Advisor Strategy shines: the debugging requires cross-file
reasoning, understanding concurrency primitives, and making architectural
judgments about the correct fix for each interaction bug.

Usage:
    export ANTHROPIC_API_KEY="sk-ant-..."
    python examples/benchmark_async.py

See: https://claude.com/blog/the-advisor-strategy
"""

from __future__ import annotations

import os
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field

if not os.environ.get("ANTHROPIC_API_KEY"):
    print("ERROR: Set ANTHROPIC_API_KEY environment variable.")
    sys.exit(1)

from langchain_anthropic import ChatAnthropic
from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from advisor_middleware import AdvisorConfig, AdvisorMiddleware, ContextCurationConfig

# ---------------------------------------------------------------------------
# Pricing
# ---------------------------------------------------------------------------
# USD per million tokens (Anthropic list prices)
PRICING = {
    "claude-haiku-4-5-20251001": {"input": 1.00, "output": 5.00},
    "claude-opus-4-6": {"input": 5.00, "output": 25.00},
}
EXECUTOR_MODEL = "claude-haiku-4-5-20251001"
ADVISOR_MODEL = "claude-opus-4-6"

# ---------------------------------------------------------------------------
# The buggy project — 4 files with interacting bugs
# ---------------------------------------------------------------------------

PROJECT_FILES: dict[str, str] = {}

PROJECT_FILES["connection.py"] = '''\
"""Connection pool with health checking and automatic recycling.

Manages a pool of async connections with semaphore-based concurrency
control, connection age limits, and dead connection cleanup.
"""

import asyncio
import time
import logging
from collections import deque
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class Connection:
    id: int
    alive: bool = True
    in_use: bool = False
    created_at: float = field(default_factory=time.time)
    max_age: float = 300.0
    queries_executed: int = 0

    @property
    def expired(self) -> bool:
        return time.time() - self.created_at > self.max_age

    async def execute(self, payload: Any) -> Any:
        if not self.alive:
            raise ConnectionError(f"Connection {self.id} is dead")
        if self.expired:
            self.alive = False
            raise ConnectionError(f"Connection {self.id} expired mid-use")
        await asyncio.sleep(0.001)
        self.queries_executed += 1
        return {"status": "ok", "connection": self.id}

    async def close(self) -> None:
        self.alive = False


class ConnectionPool:
    def __init__(self, max_size: int = 10, max_age: float = 300.0):
        self._max_size = max_size
        self._max_age = max_age
        self._idle: deque[Connection] = deque()
        self._active: set[int] = set()
        self._next_id = 0
        self._lock = asyncio.Lock()
        self._semaphore = asyncio.Semaphore(max_size)
        self._total_created = 0
        self._total_discarded = 0

    async def acquire(self) -> Connection:
        await self._semaphore.acquire()
        async with self._lock:
            # Try to reuse idle connection
            while self._idle:
                conn = self._idle.popleft()
                if conn.alive and not conn.expired:
                    conn.in_use = True
                    self._active.add(conn.id)
                    return conn
                # BUG 1: Discarding dead/expired connections from the idle pool
                # without releasing the semaphore for each one. We acquired ONE
                # semaphore slot but may discard N connections. The semaphore
                # count becomes desynced from actual capacity — eventually all
                # slots are consumed and the pool deadlocks.
                self._total_discarded += 1
                logger.debug(f"Discarded connection {conn.id}")

            # Create fresh connection
            conn = Connection(id=self._next_id, max_age=self._max_age)
            self._next_id += 1
            self._total_created += 1
            conn.in_use = True
            self._active.add(conn.id)
            return conn

    async def release(self, conn: Connection) -> None:
        async with self._lock:
            conn.in_use = False
            self._active.discard(conn.id)
            if conn.alive and not conn.expired:
                self._idle.append(conn)
        self._semaphore.release()

    @property
    def stats(self) -> dict:
        return {
            "idle": len(self._idle),
            "active": len(self._active),
            "total_created": self._total_created,
            "total_discarded": self._total_discarded,
            "semaphore_value": self._semaphore._value,
        }
'''

PROJECT_FILES["circuit.py"] = '''\
"""Circuit breaker with half-open probe logic.

Protects downstream services from cascading failures. Tracks consecutive
failures and opens the circuit when threshold is reached. After a recovery
timeout, allows a single probe request (half-open) to test recovery.
"""

import time
from enum import Enum
from dataclasses import dataclass


class CircuitState(Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


@dataclass
class CircuitBreaker:
    failure_threshold: int = 5
    recovery_timeout: float = 30.0
    half_open_max_probes: int = 1

    _state: CircuitState = CircuitState.CLOSED
    _failure_count: int = 0
    _success_count: int = 0
    _last_failure_time: float = 0.0
    _half_open_inflight: int = 0

    @property
    def state(self) -> CircuitState:
        return self._state

    def can_execute(self) -> bool:
        """Check if a request is allowed through the circuit."""
        if self._state == CircuitState.CLOSED:
            return True

        if self._state == CircuitState.OPEN:
            elapsed = time.time() - self._last_failure_time
            if elapsed > self.recovery_timeout:
                self._state = CircuitState.HALF_OPEN
                self._half_open_inflight = 0
                return True
            return False

        # HALF_OPEN: allow limited probes
        # BUG 2: This check is not atomic. Multiple concurrent callers can
        # all read _half_open_inflight < half_open_max_probes BEFORE any of
        # them increment it. Result: many requests slip through in half-open
        # when only 1 should be allowed. If multiple fail, the circuit
        # reopens but some tasks already got past the gate and their retry
        # state is corrupted.
        if self._half_open_inflight < self.half_open_max_probes:
            self._half_open_inflight += 1
            return True
        return False

    def record_success(self) -> None:
        """Record a successful request."""
        if self._state == CircuitState.HALF_OPEN:
            self._state = CircuitState.CLOSED
            self._half_open_inflight = 0
        self._failure_count = 0
        self._success_count += 1

    def record_failure(self) -> None:
        """Record a failed request."""
        self._failure_count += 1
        self._last_failure_time = time.time()
        if self._state == CircuitState.HALF_OPEN:
            self._state = CircuitState.OPEN
            self._half_open_inflight = 0
        elif self._failure_count >= self.failure_threshold:
            self._state = CircuitState.OPEN
'''

PROJECT_FILES["ratelimit.py"] = '''\
"""Token bucket rate limiter with burst support.

Controls throughput to prevent overwhelming downstream services.
Tokens replenish at a fixed rate; burst allows short spikes.
"""

import asyncio
import time
from dataclasses import dataclass, field


@dataclass
class RateLimiter:
    rate: float = 100.0         # tokens per second
    burst: int = 20             # max burst size
    _tokens: float = 0.0
    _last_refill: float = field(default_factory=time.time)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    def __post_init__(self):
        self._tokens = float(self.burst)

    async def acquire(self, timeout: float = 5.0) -> bool:
        """Acquire a rate limit token. Returns False if timeout exceeded."""
        deadline = time.time() + timeout
        while True:
            async with self._lock:
                self._refill()
                if self._tokens >= 1.0:
                    self._tokens -= 1.0
                    return True

            # BUG 3: When rate limit is exhausted, we sleep and retry. But
            # the sleep duration is calculated OUTSIDE the lock, using
            # self._tokens which may have changed. More critically: if many
            # waiters are sleeping and tokens refill, they ALL wake up and
            # compete — but only one wins the token. The others loop back,
            # sleep again, and may exceed the timeout without ever acquiring.
            #
            # The REAL bug: when acquire() returns False (timeout), the
            # caller in queue.py treats it as a permanent failure and DROPS
            # the task without retry. Combined with burst exhaustion under
            # load, this silently loses tasks.
            if time.time() >= deadline:
                return False
            sleep_time = max(0.01, (1.0 - self._tokens) / self.rate)
            await asyncio.sleep(sleep_time)

    def _refill(self) -> None:
        now = time.time()
        elapsed = now - self._last_refill
        self._last_refill = now
        self._tokens = min(self.burst, self._tokens + elapsed * self.rate)

    @property
    def available_tokens(self) -> float:
        return self._tokens
'''

PROJECT_FILES["queue.py"] = '''\
"""Distributed task queue with retry, circuit breaker, and rate limiting.

Orchestrates task execution through the connection pool, protected by
circuit breaker and rate limiter. Supports configurable retry with
exponential backoff.
"""

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any

from connection import ConnectionPool
from circuit import CircuitBreaker
from ratelimit import RateLimiter

logger = logging.getLogger(__name__)


@dataclass
class Task:
    id: str
    payload: Any
    max_retries: int = 3
    attempts: int = 0
    result: Any = None
    error: str | None = None
    status: str = "pending"  # pending | running | completed | failed


class TaskQueue:
    def __init__(
        self,
        pool: ConnectionPool,
        circuit: CircuitBreaker,
        limiter: RateLimiter,
        max_workers: int = 20,
        retry_base_delay: float = 0.5,
    ):
        self._pool = pool
        self._circuit = circuit
        self._limiter = limiter
        self._max_workers = max_workers
        self._retry_base_delay = retry_base_delay
        self._queue: asyncio.Queue[Task | None] = asyncio.Queue()
        self._results: dict[str, Task] = {}
        self._results_lock = asyncio.Lock()
        self._running = False
        self._workers: list[asyncio.Task] = []

        # Counters
        self.completed = 0
        self.failed = 0
        self.retried = 0

    async def submit(self, task_id: str, payload: Any) -> None:
        task = Task(id=task_id, payload=payload)
        await self._queue.put(task)

    async def get_result(self, task_id: str) -> Task | None:
        async with self._results_lock:
            return self._results.get(task_id)

    async def start(self, num_workers: int | None = None) -> None:
        n = num_workers or self._max_workers
        self._running = True
        self._workers = [
            asyncio.create_task(self._worker(i)) for i in range(n)
        ]

    async def stop(self) -> None:
        self._running = False
        for _ in self._workers:
            await self._queue.put(None)
        await asyncio.gather(*self._workers, return_exceptions=True)

    async def drain(self, timeout: float = 30.0) -> None:
        """Wait for all pending tasks to complete."""
        try:
            await asyncio.wait_for(self._queue.join(), timeout=timeout)
        except asyncio.TimeoutError:
            logger.warning("Drain timed out with %d pending", self._queue.qsize())

    async def _worker(self, worker_id: int) -> None:
        while self._running:
            task = await self._queue.get()
            if task is None:
                self._queue.task_done()
                break
            try:
                await self._process_task(task)
            except Exception as e:
                logger.error("Worker %d crashed on task %s: %s",
                             worker_id, task.id, e)
                task.status = "failed"
                task.error = f"worker_crash: {e}"
                self.failed += 1
                async with self._results_lock:
                    self._results[task.id] = task
            finally:
                self._queue.task_done()

    async def _process_task(self, task: Task) -> None:
        task.status = "running"
        task.attempts += 1

        # --- Rate limit gate ---
        if not await self._limiter.acquire(timeout=2.0):
            # BUG 4: Rate limit timeout is treated as a permanent failure.
            # The task is marked failed and stored in results — no retry.
            # Under burst load, many tasks hit this path and are silently
            # lost. Should requeue with backoff instead of failing.
            task.status = "failed"
            task.error = "rate_limit_timeout"
            self.failed += 1
            async with self._results_lock:
                self._results[task.id] = task
            return

        # --- Circuit breaker gate ---
        if not self._circuit.can_execute():
            if task.attempts < task.max_retries:
                delay = self._retry_base_delay * (2 ** task.attempts)
                await asyncio.sleep(delay)
                self.retried += 1
                await self._queue.put(task)
            else:
                task.status = "failed"
                task.error = "circuit_open"
                self.failed += 1
                async with self._results_lock:
                    self._results[task.id] = task
            return

        # --- Execute via connection pool ---
        conn = await self._pool.acquire()
        try:
            result = await conn.execute(task.payload)
            task.result = result
            task.status = "completed"
            self._circuit.record_success()
            self.completed += 1
            async with self._results_lock:
                self._results[task.id] = task

        except ConnectionError as e:
            self._circuit.record_failure()
            conn.alive = False

            if task.attempts < task.max_retries:
                delay = self._retry_base_delay * (2 ** task.attempts)
                await asyncio.sleep(delay)
                self.retried += 1
                await self._queue.put(task)
            else:
                task.status = "failed"
                task.error = str(e)
                self.failed += 1
                async with self._results_lock:
                    self._results[task.id] = task

        finally:
            await self._pool.release(conn)

    @property
    def stats(self) -> dict:
        return {
            "pending": self._queue.qsize(),
            "completed": self.completed,
            "failed": self.failed,
            "retried": self.retried,
            "total_results": len(self._results),
            "pool": self._pool.stats,
            "circuit": self._circuit.state.value,
        }
'''

PROJECT_FILES["test_queue.py"] = '''\
"""Integration tests for the task queue system.

Tests submit tasks under various conditions and verify that every task
is accounted for — either completed or failed, never silently dropped.

CURRENT STATUS: Tests FAIL. The system has bugs that cause tasks to be
lost under load. Find and fix every bug to make the tests pass.
"""

import asyncio
import logging
from connection import ConnectionPool, Connection
from circuit import CircuitBreaker
from ratelimit import RateLimiter
from queue import TaskQueue

logging.basicConfig(level=logging.WARNING)
FAILURES: list[str] = []


def check(name: str, condition: bool, detail: str = "") -> None:
    if not condition:
        msg = f"FAIL: {name}"
        if detail:
            msg += f" -- {detail}"
        FAILURES.append(msg)
        print(f"  [FAIL] {name}: {detail}")
    else:
        print(f"  [PASS] {name}")


async def test_basic_throughput():
    """All 50 tasks should complete with a healthy pool."""
    print("\\n--- test_basic_throughput ---")
    pool = ConnectionPool(max_size=5, max_age=60.0)
    circuit = CircuitBreaker(failure_threshold=10, recovery_timeout=1.0)
    limiter = RateLimiter(rate=1000.0, burst=100)
    q = TaskQueue(pool, circuit, limiter, max_workers=5)

    await q.start()
    for i in range(50):
        await q.submit(f"basic-{i}", {"n": i})
    await q.drain(timeout=10.0)
    await q.stop()

    s = q.stats
    accounted = s["completed"] + s["failed"]
    check("all_tasks_accounted", accounted == 50,
          f"completed={s['completed']} failed={s['failed']} total={accounted}")
    check("no_tasks_failed", s["failed"] == 0,
          f"{s['failed']} tasks failed")
    check("pool_semaphore_healthy", s["pool"]["semaphore_value"] == 5,
          f"semaphore={s['pool']['semaphore_value']}")


async def test_with_connection_failures():
    """Tasks should retry and eventually complete even with flaky connections."""
    print("\\n--- test_with_connection_failures ---")

    # Patch Connection.execute to fail 30% of the time
    original_execute = Connection.execute
    call_count = 0
    async def flaky_execute(self, payload):
        nonlocal call_count
        call_count += 1
        if call_count % 3 == 0:
            self.alive = False
            raise ConnectionError("Simulated failure")
        return await original_execute(self, payload)

    Connection.execute = flaky_execute
    try:
        pool = ConnectionPool(max_size=5, max_age=60.0)
        circuit = CircuitBreaker(failure_threshold=50, recovery_timeout=1.0)
        limiter = RateLimiter(rate=1000.0, burst=100)
        q = TaskQueue(pool, circuit, limiter, max_workers=5,
                      retry_base_delay=0.01)

        await q.start()
        for i in range(30):
            await q.submit(f"flaky-{i}", {"n": i})
        await q.drain(timeout=15.0)
        await q.stop()

        s = q.stats
        accounted = s["completed"] + s["failed"]
        check("flaky_all_accounted", accounted == 30,
              f"completed={s['completed']} failed={s['failed']} total={accounted}")
        check("flaky_most_completed", s["completed"] >= 20,
              f"only {s['completed']} completed")
        check("flaky_pool_healthy", s["pool"]["semaphore_value"] == 5,
              f"semaphore={s['pool']['semaphore_value']}, "
              f"leaked {5 - s['pool']['semaphore_value']} slots")
    finally:
        Connection.execute = original_execute


async def test_rate_limit_under_burst():
    """Tasks should not be dropped when rate limit is temporarily exhausted."""
    print("\\n--- test_rate_limit_under_burst ---")
    pool = ConnectionPool(max_size=10, max_age=60.0)
    circuit = CircuitBreaker(failure_threshold=50, recovery_timeout=1.0)
    # Tight rate limit: 10/sec with burst of 5
    limiter = RateLimiter(rate=10.0, burst=5)
    q = TaskQueue(pool, circuit, limiter, max_workers=10,
                  retry_base_delay=0.01)

    await q.start()
    # Submit 20 tasks at once — exceeds burst
    for i in range(20):
        await q.submit(f"burst-{i}", {"n": i})
    await q.drain(timeout=15.0)
    await q.stop()

    s = q.stats
    accounted = s["completed"] + s["failed"]
    check("burst_all_accounted", accounted == 20,
          f"completed={s['completed']} failed={s['failed']} total={accounted}")
    # The key test: tasks should NOT be permanently failed due to rate limiting
    check("burst_no_rate_limit_drops", s["failed"] == 0,
          f"{s['failed']} tasks dropped by rate limiter")


async def test_circuit_breaker_recovery():
    """Tasks should survive circuit breaker open/close cycles."""
    print("\\n--- test_circuit_breaker_recovery ---")

    # First 5 calls fail, then everything works
    call_count = 0
    original_execute = Connection.execute
    async def failing_then_ok(self, payload):
        nonlocal call_count
        call_count += 1
        if call_count <= 5:
            self.alive = False
            raise ConnectionError("Down")
        return await original_execute(self, payload)

    Connection.execute = failing_then_ok
    try:
        pool = ConnectionPool(max_size=5, max_age=60.0)
        # Low threshold so circuit opens fast, short recovery so it heals
        circuit = CircuitBreaker(failure_threshold=3, recovery_timeout=0.3,
                                 half_open_max_probes=1)
        limiter = RateLimiter(rate=1000.0, burst=100)
        q = TaskQueue(pool, circuit, limiter, max_workers=5,
                      retry_base_delay=0.05)

        await q.start()
        for i in range(10):
            await q.submit(f"circuit-{i}", {"n": i})
        await q.drain(timeout=20.0)
        await q.stop()

        s = q.stats
        accounted = s["completed"] + s["failed"]
        check("circuit_all_accounted", accounted == 10,
              f"completed={s['completed']} failed={s['failed']} total={accounted}")
        # At least some should complete after recovery
        check("circuit_some_completed", s["completed"] >= 1,
              f"only {s['completed']} completed")
    finally:
        Connection.execute = original_execute


async def test_expired_connections():
    """Pool should handle expired connections without deadlocking."""
    print("\\n--- test_expired_connections ---")
    # Very short max_age so connections expire quickly
    pool = ConnectionPool(max_size=3, max_age=0.1)
    circuit = CircuitBreaker(failure_threshold=50, recovery_timeout=1.0)
    limiter = RateLimiter(rate=1000.0, burst=100)
    q = TaskQueue(pool, circuit, limiter, max_workers=3,
                  retry_base_delay=0.01)

    await q.start()
    for i in range(15):
        await q.submit(f"expire-{i}", {"n": i})
        if i % 5 == 4:
            await asyncio.sleep(0.2)  # let connections expire
    await q.drain(timeout=10.0)
    await q.stop()

    s = q.stats
    accounted = s["completed"] + s["failed"]
    check("expire_all_accounted", accounted == 15,
          f"completed={s['completed']} failed={s['failed']} total={accounted}")
    check("expire_pool_not_deadlocked",
          s["pool"]["semaphore_value"] >= 1,
          f"semaphore={s['pool']['semaphore_value']} — pool is deadlocked")


async def run_all():
    await test_basic_throughput()
    await test_with_connection_failures()
    await test_rate_limit_under_burst()
    await test_circuit_breaker_recovery()
    await test_expired_connections()

    print()
    if FAILURES:
        print(f"  {len(FAILURES)} test(s) FAILED:")
        for f in FAILURES:
            print(f"    {f}")
    else:
        print("  All tests passed!")


if __name__ == "__main__":
    asyncio.run(run_all())
'''


# ---------------------------------------------------------------------------
# Task prompt
# ---------------------------------------------------------------------------

TASK_PROMPT = """\
You have a Python async task queue system in your workspace. It processes
tasks through a connection pool, protected by a circuit breaker and rate
limiter. The system is spread across 4 source files:

  connection.py  — Async connection pool with semaphore control
  circuit.py     — Circuit breaker (closed/open/half-open states)
  ratelimit.py   — Token bucket rate limiter
  queue.py       — Task queue orchestrating the above components

There is also a test file:

  test_queue.py  — Integration tests that submit tasks under load

The tests currently FAIL. Tasks are being silently dropped — they go in
but never come out as either completed or failed.

Your job: read all files, find every bug that causes task loss, and fix
them. Do NOT modify test assertions — fix the source code.

The bugs are in the INTERACTIONS between components, not in any single
file in isolation. Think carefully about concurrency, resource management,
and error handling across the full call chain.

Start by reading ALL files.\
"""

# ---------------------------------------------------------------------------
# System prompts
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = """\
You are a senior backend engineer specializing in async Python systems.
You have read_file, write_file, and list_dir tools.

Work methodically:
1. Read all source files and the test file
2. Understand how the components interact
3. Run the tests mentally — trace through task execution paths
4. Identify every bug that causes tasks to be lost
5. Fix each bug with a minimal, correct change

IMPORTANT: Only modify .py source files. Do NOT create any documentation,
markdown, README, summary, or report files. Just fix the code and stop.\
"""

SYSTEM_PROMPT_WITH_ADVISOR = SYSTEM_PROMPT + """

You have an **advisor** tool — a more powerful model you can consult for
architectural analysis, concurrency reasoning, or debugging strategy.
Use it when you need to reason about cross-file interactions or when
you're unsure whether a fix is correct.\
"""


# ---------------------------------------------------------------------------
# Usage tracker
# ---------------------------------------------------------------------------

@dataclass
class UsageStats:
    label: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    advisor_input_tokens: int = 0
    advisor_output_tokens: int = 0
    turns: int = 0
    tool_calls: int = 0
    advisor_calls: int = 0
    reads: int = 0
    writes: int = 0
    start_time: float = 0.0
    end_time: float = 0.0
    events: list[str] = field(default_factory=list)
    error: str | None = None

    @property
    def duration(self) -> float:
        return self.end_time - self.start_time

    @property
    def executor_cost(self) -> float:
        p = PRICING[EXECUTOR_MODEL]
        return (self.input_tokens * p["input"] + self.output_tokens * p["output"]) / 1_000_000

    @property
    def advisor_cost(self) -> float:
        p = PRICING[ADVISOR_MODEL]
        return (self.advisor_input_tokens * p["input"] + self.advisor_output_tokens * p["output"]) / 1_000_000

    @property
    def total_cost(self) -> float:
        return self.executor_cost + self.advisor_cost

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens + self.advisor_input_tokens + self.advisor_output_tokens

    def track_response(self, response: AIMessage) -> None:
        usage = getattr(response, "usage_metadata", None)
        if usage:
            self.input_tokens += usage.get("input_tokens", 0)
            self.output_tokens += usage.get("output_tokens", 0)


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

class WriteFileSchema(BaseModel):
    path: str = Field(description="Relative file path")
    content: str = Field(description="Complete file content")

class ReadFileSchema(BaseModel):
    path: str = Field(description="Relative file path")

class ListDirSchema(BaseModel):
    path: str = Field(description="Directory path ('.' for root)", default=".")


def make_tools(workspace: str) -> list[StructuredTool]:
    def write_file(path: str, content: str) -> str:
        full = os.path.join(workspace, path)
        os.makedirs(os.path.dirname(full) or workspace, exist_ok=True)
        with open(full, "w") as f:
            f.write(content)
        return f"OK — wrote {len(content):,} chars to {path}"

    def read_file(path: str) -> str:
        full = os.path.join(workspace, path)
        try:
            with open(full) as f:
                return f.read()
        except FileNotFoundError:
            return f"Error: {path} not found"

    def list_dir(path: str = ".") -> str:
        full = os.path.join(workspace, path)
        try:
            return "\n".join(sorted(os.listdir(full))) or "(empty)"
        except Exception as e:
            return f"Error: {e}"

    return [
        StructuredTool.from_function(name="write_file", func=write_file,
                                     description="Write/overwrite a file.",
                                     args_schema=WriteFileSchema),
        StructuredTool.from_function(name="read_file", func=read_file,
                                     description="Read a file.",
                                     args_schema=ReadFileSchema),
        StructuredTool.from_function(name="list_dir", func=list_dir,
                                     description="List directory contents.",
                                     args_schema=ListDirSchema),
    ]


def seed_project(workspace: str) -> None:
    for filename, content in PROJECT_FILES.items():
        with open(os.path.join(workspace, filename), "w") as f:
            f.write(content)


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------

def verify_fixes(workspace: str) -> dict[str, bool | str]:
    """Verify fixes by actually running the test suite in a subprocess.

    This is the only reliable way to check correctness — pattern matching
    on source code produces false positives and negatives.
    """
    import subprocess

    test_path = os.path.join(workspace, "test_queue.py")
    if not os.path.exists(test_path):
        return {"tests": "test_queue.py missing"}

    try:
        result = subprocess.run(
            [sys.executable, "test_queue.py"],
            capture_output=True, text=True, timeout=60,
            cwd=workspace,
        )
        output = result.stdout + result.stderr
    except subprocess.TimeoutExpired:
        return {"tests": "timeout (deadlock?)"}
    except Exception as e:
        return {"tests": f"error: {e}"}

    # Parse test results from output
    results: dict[str, bool | str] = {}
    for line in output.split("\n"):
        line = line.strip()
        if line.startswith("[PASS]"):
            name = line.replace("[PASS]", "").strip().split(":")[0].strip()
            results[name] = True
        elif line.startswith("[FAIL]"):
            parts = line.replace("[FAIL]", "").strip()
            name = parts.split(":")[0].strip()
            detail = parts.split(":", 1)[1].strip() if ":" in parts else ""
            results[name] = f"FAIL: {detail}" if detail else False

    if not results:
        # Couldn't parse output — maybe a crash
        results["execution"] = f"No test output. stderr: {output[:200]}"

    return results


# ---------------------------------------------------------------------------
# Agent runner
# ---------------------------------------------------------------------------

def run_agent(
    workspace: str,
    stats: UsageStats,
    use_advisor: bool = False,
    max_turns: int = 30,
) -> None:
    stats.start_time = time.time()
    try:
        executor = ChatAnthropic(model=EXECUTOR_MODEL, max_tokens=16384)
        tools = make_tools(workspace)

        advisor_mw = None
        advisor_usage = UsageMetadataCallbackHandler()
        if use_advisor:
            advisor_mw = AdvisorMiddleware(
                config=AdvisorConfig(
                    # Resolved here so a callback can record the advisor's real usage
                    advisor_model=ChatAnthropic(model=ADVISOR_MODEL, callbacks=[advisor_usage]),
                    max_uses_per_turn=5,
                    max_tokens=2048,
                    prefer_native=False,
                    context=ContextCurationConfig(max_context_messages=30),
                ),
            )
            tools = tools + advisor_mw.tools

        tool_map = {t.name: t for t in tools}
        system = SYSTEM_PROMPT_WITH_ADVISOR if use_advisor else SYSTEM_PROMPT
        executor_with_tools = executor.bind_tools(tools)

        messages: list = [
            SystemMessage(content=system),
            HumanMessage(content=TASK_PROMPT),
        ]

        for turn in range(max_turns):
            stats.turns += 1
            stats.events.append(f"[Turn {turn + 1}]")

            if advisor_mw:
                advisor_mw.set_messages(messages, SystemMessage(content=system))

            response: AIMessage = executor_with_tools.invoke(messages)
            messages.append(response)
            stats.track_response(response)

            if not response.tool_calls:
                text = str(response.content)[:200] if response.content else ""
                stats.events.append(f"  DONE: {text}...")
                break

            for tc in response.tool_calls:
                name = tc["name"]
                args = tc["args"]
                stats.tool_calls += 1

                if name == "advisor":
                    stats.advisor_calls += 1
                    stats.events.append(f"  >> ADVISOR: {args.get('question', '')[:120]}...")
                elif name == "read_file":
                    stats.reads += 1
                    stats.events.append(f"  > read_file({args.get('path', '?')})")
                elif name == "write_file":
                    stats.writes += 1
                    stats.events.append(f"  > write_file({args.get('path', '?')}, {len(args.get('content', '')):,} chars)")
                else:
                    stats.events.append(f"  > {name}(...)")

                tool = tool_map.get(name)
                result = tool.invoke(args) if tool else f"Unknown: {name}"

                if name == "advisor":
                    stats.events.append(f"  << ADVICE: {str(result)[:150]}...")

                messages.append(ToolMessage(content=str(result), tool_call_id=tc["id"]))

        for usage in advisor_usage.usage_metadata.values():
            stats.advisor_input_tokens += usage.get("input_tokens", 0)
            stats.advisor_output_tokens += usage.get("output_tokens", 0)

    except Exception as e:
        stats.error = str(e)
        stats.events.append(f"  ERROR: {e}")

    stats.end_time = time.time()


# ---------------------------------------------------------------------------
# Display
# ---------------------------------------------------------------------------

def print_comparison(stats_a: UsageStats, stats_b: UsageStats) -> None:
    print("\n")
    print("=" * 76)
    print("  BENCHMARK RESULTS — Async Task Queue Debugging")
    print("=" * 76)

    def row(label: str, a: str, b: str, note: str = "") -> None:
        print(f"  {label:<30} {a:>18}  {b:>18}  {note}")

    print()
    row("", stats_a.label, stats_b.label)
    row("", "-" * 18, "-" * 18)
    row("Turns", str(stats_a.turns), str(stats_b.turns))
    row("File reads", str(stats_a.reads), str(stats_b.reads))
    row("File writes", str(stats_a.writes), str(stats_b.writes))
    row("Advisor calls", str(stats_a.advisor_calls), str(stats_b.advisor_calls))
    print()
    row("Executor input tokens", f"{stats_a.input_tokens:,}", f"{stats_b.input_tokens:,}")
    row("Executor output tokens", f"{stats_a.output_tokens:,}", f"{stats_b.output_tokens:,}")
    if stats_b.advisor_calls > 0:
        row("Advisor input tokens", "—", f"{stats_b.advisor_input_tokens:,}")
        row("Advisor output tokens", "—", f"{stats_b.advisor_output_tokens:,}")
    row("Total tokens", f"{stats_a.total_tokens:,}", f"{stats_b.total_tokens:,}")
    print()
    row("Executor cost", f"${stats_a.executor_cost:.4f}", f"${stats_b.executor_cost:.4f}")
    row("Advisor cost", f"${stats_a.advisor_cost:.4f}", f"${stats_b.advisor_cost:.4f}")
    delta = ""
    if stats_a.total_cost > 0:
        pct = ((stats_b.total_cost / stats_a.total_cost) - 1) * 100
        delta = f"({'+' if pct >= 0 else ''}{pct:.1f}%)"
    row("TOTAL COST", f"${stats_a.total_cost:.4f}", f"${stats_b.total_cost:.4f}", delta)
    print()
    row("Duration", f"{stats_a.duration:.1f}s", f"{stats_b.duration:.1f}s")
    print()
    print("=" * 76)


def print_verification(label: str, results: dict[str, bool | str]) -> None:
    print(f"\n  {label} — Bug Fix Verification:")
    for name, result in results.items():
        if result is True:
            print(f"    [PASS] {name}")
        elif result is False:
            print(f"    [FAIL] {name}")
        else:
            print(f"    [????] {name}: {result}")


def print_event_log(stats: UsageStats) -> None:
    print(f"\n{'─' * 50}")
    print(f"  {stats.label} — Event Log")
    print(f"{'─' * 50}")
    for event in stats.events:
        print(event)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    workspace_a = tempfile.mkdtemp(prefix="async_solo_")
    workspace_b = tempfile.mkdtemp(prefix="async_advisor_")
    seed_project(workspace_a)
    seed_project(workspace_b)

    stats_a = UsageStats(label="Haiku Solo")
    stats_b = UsageStats(label="Haiku + Opus Advisor")

    print()
    print("=" * 76)
    print("  ADVISOR MIDDLEWARE — Async Debug Benchmark")
    print("  https://claude.com/blog/the-advisor-strategy")
    print("=" * 76)
    print()
    print("  Agent A: Haiku 4.5 (solo)")
    print("  Agent B: Haiku 4.5 + Opus 4.6 advisor")
    print()
    print("  Task: Debug a 4-file async task queue with interacting bugs")
    print("        — semaphore leak, circuit breaker race, rate limit drops")
    print()
    print(f"  Workspace A: {workspace_a}")
    print(f"  Workspace B: {workspace_b}")
    print()
    print("  Running both agents in parallel...")
    print()

    thread_a = threading.Thread(
        target=run_agent,
        kwargs=dict(workspace=workspace_a, stats=stats_a, use_advisor=False),
    )
    thread_b = threading.Thread(
        target=run_agent,
        kwargs=dict(workspace=workspace_b, stats=stats_b, use_advisor=True),
    )
    thread_a.start()
    thread_b.start()

    while thread_a.is_alive() or thread_b.is_alive():
        a = f"T{stats_a.turns} R{stats_a.reads} W{stats_a.writes}" if thread_a.is_alive() else "done"
        b = f"T{stats_b.turns} R{stats_b.reads} W{stats_b.writes}" if thread_b.is_alive() else "done"
        adv = f" A{stats_b.advisor_calls}" if stats_b.advisor_calls else ""
        print(f"\r  Solo: {a:<16}  Advisor: {b}{adv:<16}", end="", flush=True)
        time.sleep(2)

    thread_a.join()
    thread_b.join()
    print("\r  Solo: done              Advisor: done              ")

    print_comparison(stats_a, stats_b)

    verify_a = verify_fixes(workspace_a)
    verify_b = verify_fixes(workspace_b)
    print_verification("Haiku Solo", verify_a)
    print_verification("Haiku + Opus Advisor", verify_b)

    print_event_log(stats_a)
    print_event_log(stats_b)

    for label, ws in [("Solo", workspace_a), ("Advisor", workspace_b)]:
        print(f"\n  {label} — Files:")
        for f in sorted(os.listdir(ws)):
            if f.endswith(".py"):
                size = os.path.getsize(os.path.join(ws, f))
                marker = " (new)" if f not in PROJECT_FILES else ""
                print(f"    {f} ({size:,} bytes){marker}")

    print("\n  Workspaces:")
    print(f"    Solo:    {workspace_a}")
    print(f"    Advisor: {workspace_b}")
    print()


if __name__ == "__main__":
    main()
