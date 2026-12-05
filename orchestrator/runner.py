"""The executor.

Execution proceeds in **barriers**, not as a free-for-all:

1. Take the current frontier (a set of node names).
2. Drop any node that has hit its visit cap.
3. Run every remaining node concurrently.
4. Wait for all of them.
5. Apply their writes in sorted node order.
6. Compute the next frontier from the graph's edges.

Steps 4 and 5 are the design. Concurrency is real -- three agents genuinely run
at once -- but the *observable* result does not depend on which finished first,
because nothing is written until all have finished and writes are then ordered
by name. A multi-agent system whose output changes with scheduler jitter cannot
be tested, and cannot be debugged from a trace.

The cost is that the slowest node in a barrier sets the step's latency. That is
the right trade for reproducibility; a node that must not block its peers
belongs in its own step.
"""

from __future__ import annotations

import asyncio
import inspect
import time
from dataclasses import dataclass, field
from typing import Any

from orchestrator.budget import Budget, BudgetTracker
from orchestrator.checkpoint import Checkpoint, CheckpointStore, MemoryCheckpointStore
from orchestrator.errors import (
    BudgetExhausted,
    Cancelled,
    GraphError,
    NodeError,
    OrchestratorError,
)
from orchestrator.graph import JOIN_ANY, Graph, Node
from orchestrator.state import Blackboard
from orchestrator.tools import ToolRegistry, ToolResult
from orchestrator.tracing import Tracer
from orchestrator.types import (
    NodeResult,
    PauseRequest,
    RunOutcome,
    RunStatus,
    StepRecord,
    Usage,
    new_id,
)


@dataclass(slots=True)
class NodeContext:
    """What a node handler is given.

    State is readable but writes go through the return value, so a handler
    cannot create a race by mutating shared state mid-step.
    """

    node: str
    state: Blackboard
    tools: ToolRegistry
    tracer: Tracer
    scopes: frozenset[str] = frozenset()
    step: int = 0
    visit: int = 1
    attempt: int = 1
    resume_payload: Any = None
    budget: BudgetTracker | None = None
    _usage: Usage = field(default_factory=Usage)

    # ------------------------------------------------------------- shortcuts

    def get(self, key: str, default: Any = None) -> Any:
        return self.state.get(key, default)

    def require(self, key: str) -> Any:
        return self.state.require(key)

    async def call_tool(
        self, name: str, arguments: dict[str, Any] | None = None, **kwargs: Any
    ) -> ToolResult:
        """Invoke a tool with this node's scopes, inside a traced span.

        The node's scopes are used, never a wider set: a handler cannot grant
        itself a capability the graph did not give it.
        """
        span = self.tracer.start(name, "tool", node=self.node, arguments=arguments or {})
        merged = {**(arguments or {}), **kwargs}
        result = await self.tools.call(name, merged, scopes=self.scopes)
        self.tracer.end(
            span,
            status="ok" if result.ok else "error",
            error=result.error,
            usage=Usage(tool_calls=1),
        )
        self._usage = self._usage + Usage(tool_calls=1)
        return result

    async def call_model(
        self, model: Any, system: str, user: str, *, max_tokens: int = 1024
    ) -> Any:
        """Call a model inside a traced span, accounting for its usage.

        Prefer this over invoking a model directly. A direct call still works
        and ``record_usage`` still accounts for it, but it leaves no span --
        so the trace reports no model calls while the usage total says there
        were eight, and the one question a trace exists to answer ("which
        agent decided that, and what did it cost") becomes unanswerable.
        """
        span = self.tracer.start(getattr(model, "name", "model"), "model", node=self.node)
        try:
            reply = await model.complete(system, user, max_tokens=max_tokens)
        except Exception as exc:
            self.tracer.end(span, status="error", error=f"{type(exc).__name__}: {exc}")
            raise
        usage = getattr(reply, "usage", None) or Usage()
        self.tracer.end(span, status="ok", usage=usage)
        self._usage = self._usage + usage
        return reply

    def record_usage(self, usage: Usage) -> None:
        """Account for a model call a handler made without :meth:`call_model`."""
        self._usage = self._usage + usage

    @property
    def usage(self) -> Usage:
        return self._usage

    def remaining_budget(self) -> dict[str, float | None]:
        return self.budget.remaining() if self.budget else {}


#: How a run's final status is shown in the trace.
_SPAN_STATUS = {
    RunStatus.COMPLETED: "ok",
    RunStatus.PAUSED: "paused",
    RunStatus.CANCELLED: "cancelled",
    RunStatus.EXHAUSTED: "exhausted",
}


class Runner:
    """Executes a compiled :class:`Graph`."""

    def __init__(
        self,
        graph: Graph,
        *,
        tools: ToolRegistry | None = None,
        budget: Budget | None = None,
        checkpoints: CheckpointStore | None = None,
        tracer: Tracer | None = None,
        trace: bool = True,
    ) -> None:
        if not graph.compiled:
            graph.compile()
        self.graph = graph
        # `x or Default()` is wrong for any of these: ToolRegistry,
        # MemoryCheckpointStore and Tracer all define __len__, so an *empty*
        # one is falsy and would be silently replaced by a fresh instance --
        # which means a caller's checkpoint store quietly stops being used the
        # moment it matters.
        self.tools = ToolRegistry() if tools is None else tools
        self.budget = Budget() if budget is None else budget
        self.checkpoints = (
            MemoryCheckpointStore() if checkpoints is None else checkpoints
        )
        self._tracer = tracer
        self._trace = trace

    # ------------------------------------------------------------------ runs

    async def run(
        self,
        initial_state: dict[str, Any] | None = None,
        *,
        reducers: dict[str, Any] | None = None,
        run_id: str | None = None,
    ) -> RunOutcome:
        state = Blackboard(data=dict(initial_state or {}))
        for key, reducer in (reducers or {}).items():
            state.set_reducer(key, reducer)

        tracker = BudgetTracker(budget=self.budget)
        tracer = (
            Tracer(run_id=run_id or new_id("run"), enabled=self._trace)
            if self._tracer is None
            else self._tracer
        )
        assert self.graph.entry is not None  # guaranteed by compile()

        return await self._execute(
            state=state,
            frontier=[self.graph.entry],
            tracker=tracker,
            tracer=tracer,
            history=[],
            resume_payload=None,
        )

    async def resume(
        self, token: str, payload: Any = None, *, delete_checkpoint: bool = True
    ) -> RunOutcome:
        """Continue a paused run.

        ``payload`` is handed to the node that resumes -- the reviewer's
        decision. Budget consumption and visit counts are restored, so a run
        cannot evade its limits by pausing.
        """
        checkpoint = self.checkpoints.load(token)

        state = Blackboard(data=dict(checkpoint.state))
        tracker = BudgetTracker(budget=self.budget)
        tracker.steps = checkpoint.steps
        tracker.usage = checkpoint.usage
        tracker.visits = dict(checkpoint.visits)

        tracer = Tracer(run_id=checkpoint.run_id, enabled=self._trace)
        history = [
            StepRecord(
                step=int(r.get("step", 0)),
                node=r.get("node", ""),
                status=r.get("status", ""),
                attempts=int(r.get("attempts", 1)),
                duration_ms=float(r.get("duration_ms", 0.0)),
                error=r.get("error"),
                note=r.get("note", ""),
                writes=tuple(r.get("writes") or ()),
            )
            for r in checkpoint.history
        ]

        if delete_checkpoint:
            self.checkpoints.delete(token)

        return await self._execute(
            state=state,
            frontier=list(checkpoint.frontier),
            tracker=tracker,
            tracer=tracer,
            history=history,
            resume_payload=payload,
        )

    # ------------------------------------------------------------ the engine

    async def _execute(
        self,
        *,
        state: Blackboard,
        frontier: list[str],
        tracker: BudgetTracker,
        tracer: Tracer,
        history: list[StepRecord],
        resume_payload: Any,
    ) -> RunOutcome:
        started = time.perf_counter()
        run_span = tracer.start(self.graph.name, "run")
        status = RunStatus.RUNNING
        error: str | None = None
        pause: PauseRequest | None = None
        resume_token: str | None = None
        halted = False

        try:
            while frontier and not halted:
                try:
                    tracker.check()
                except BudgetExhausted as exc:
                    status = RunStatus.EXHAUSTED
                    error = str(exc)
                    break

                ready, skipped = self._partition(frontier, tracker)
                for name in skipped:
                    history.append(
                        StepRecord(
                            step=tracker.steps,
                            node=name,
                            status="skipped",
                            note=(
                                f"visit cap of {self.budget.max_node_visits} reached; "
                                f"this is the cycle breaker, not an error"
                            ),
                        )
                    )
                if not ready:
                    # Every candidate was capped: the loop cannot progress.
                    if skipped:
                        status = RunStatus.EXHAUSTED
                        error = (
                            f"every pending node hit its visit cap "
                            f"({self.budget.max_node_visits}): {sorted(skipped)}"
                        )
                    break

                results, failures = await self._run_barrier(
                    ready, state, tracker, tracer, history, resume_payload
                )
                resume_payload = None  # consumed by the first step only

                if failures:
                    status = RunStatus.FAILED
                    error = "; ".join(failures)
                    break

                # Apply every node's writes at once, ordered by node name.
                writes = {
                    name: result.writes
                    for name, result in results.items()
                    if result.writes
                }
                if writes:
                    touched = state.apply_batch(writes)
                    for name in results:
                        for record in reversed(history):
                            if record.node == name and record.status == "ok":
                                written = results[name].writes
                                record.writes = tuple(
                                    key for key in touched if key in written
                                )
                                break

                paused = self._first_pause(results)
                if paused is not None:
                    node_name, request = paused
                    status = RunStatus.PAUSED
                    pause = request
                    next_frontier = self._next_frontier(results, state)
                    resume_token = self._save_checkpoint(
                        tracer.run_id,
                        state,
                        next_frontier or [node_name],
                        tracker,
                        history,
                        request,
                        node_name,
                    )
                    break

                if any(result.halt for result in results.values()):
                    halted = True
                    status = RunStatus.COMPLETED
                    break

                frontier = self._next_frontier(results, state)
                if not frontier:
                    status = RunStatus.COMPLETED

        except Cancelled as exc:
            status = RunStatus.CANCELLED
            error = str(exc)
        except OrchestratorError as exc:
            status = RunStatus.FAILED
            error = str(exc)

        if status is RunStatus.RUNNING:  # pragma: no cover - defensive
            status = RunStatus.COMPLETED

        tracer.end(
            run_span,
            # A paused run is waiting for a human, not broken, and marking it
            # as an error makes every trace of a working workflow look failed.
            status=_SPAN_STATUS.get(status, "error"),
            error=error,
            usage=tracker.usage,
        )

        return RunOutcome(
            run_id=tracer.run_id,
            status=status,
            state=state.snapshot(),
            history=history,
            usage=tracker.usage,
            steps=tracker.steps,
            duration_ms=(time.perf_counter() - started) * 1000,
            error=error,
            pause=pause,
            resume_token=resume_token,
            visits=dict(tracker.visits),
        )

    # ------------------------------------------------------------- internals

    def _partition(
        self, frontier: list[str], tracker: BudgetTracker
    ) -> tuple[list[str], list[str]]:
        """Split the frontier into runnable and visit-capped nodes."""
        ready: list[str] = []
        skipped: list[str] = []
        for name in sorted(set(frontier)):
            if name not in self.graph.nodes:
                raise GraphError(f"frontier contains unknown node {name!r}")
            (skipped if tracker.would_exceed_visits(name) else ready).append(name)
        return ready, skipped

    async def _run_barrier(
        self,
        ready: list[str],
        state: Blackboard,
        tracker: BudgetTracker,
        tracer: Tracer,
        history: list[StepRecord],
        resume_payload: Any,
    ) -> tuple[dict[str, NodeResult], list[str]]:
        """Run every ready node concurrently and wait for all of them."""
        # Count visits before dispatch: a node that fails still consumed a
        # visit, or a failing cycle would never be broken.
        for name in ready:
            tracker.record_step(name)

        tasks = [
            self._run_node(
                self.graph.nodes[name],
                state,
                tracker,
                tracer,
                resume_payload if index == 0 else None,
            )
            for index, name in enumerate(ready)
        ]
        # return_exceptions=True so one node's failure does not cancel its
        # siblings mid-flight and lose their work.
        settled = await asyncio.gather(*tasks, return_exceptions=True)

        results: dict[str, NodeResult] = {}
        failures: list[str] = []

        for name, outcome in zip(ready, settled, strict=True):
            if isinstance(outcome, BaseException):
                message = (
                    outcome.message if isinstance(outcome, NodeError) else str(outcome)
                )
                failures.append(f"{name}: {message}")
                history.append(
                    StepRecord(step=tracker.steps, node=name, status="error", error=message)
                )
                continue
            result, record = outcome
            results[name] = result
            history.append(record)
            tracker.record_usage(result.usage)

        return results, failures

    async def _run_node(
        self,
        node: Node,
        state: Blackboard,
        tracker: BudgetTracker,
        tracer: Tracer,
        resume_payload: Any,
    ) -> tuple[NodeResult, StepRecord]:
        span = tracer.start(node.name, "node", step=tracker.steps)
        started = time.perf_counter()
        attempts = node.retries + 1
        last_error: str | None = None

        for attempt in range(1, attempts + 1):
            context = NodeContext(
                node=node.name,
                state=state,
                tools=self.tools,
                tracer=tracer,
                scopes=node.scopes,
                step=tracker.steps,
                visit=tracker.visits_of(node.name),
                attempt=attempt,
                resume_payload=resume_payload,
                budget=tracker,
            )
            try:
                result = await self._invoke(node, context)
            except NodeError as exc:
                last_error = exc.message
                if not exc.retryable or attempt == attempts:
                    tracer.end(span, status="error", error=last_error)
                    raise
            except TimeoutError:
                last_error = f"exceeded its {node.timeout_s}s timeout"
                if attempt == attempts:
                    tracer.end(span, status="error", error=last_error)
                    raise NodeError(last_error, node=node.name) from None
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                tracer.end(span, status="error", error=last_error)
                raise NodeError(last_error, node=node.name, retryable=False) from exc
            else:
                usage = result.usage + context.usage
                result.usage = usage
                duration = (time.perf_counter() - started) * 1000
                tracer.end(span, status="ok", usage=usage, note=result.note)
                return result, StepRecord(
                    step=tracker.steps,
                    node=node.name,
                    status="ok",
                    attempts=attempt,
                    duration_ms=duration,
                    note=result.note,
                    writes=tuple(result.writes),
                    usage=usage,
                )

        raise NodeError(last_error or "failed", node=node.name)  # pragma: no cover

    async def _invoke(self, node: Node, context: NodeContext) -> NodeResult:
        async def call() -> NodeResult:
            outcome = node.handler(context)
            if inspect.isawaitable(outcome):
                outcome = await outcome
            if not isinstance(outcome, NodeResult):
                raise NodeError(
                    f"handler returned {type(outcome).__name__}, expected NodeResult",
                    node=node.name,
                    retryable=False,
                )
            return outcome

        if node.timeout_s and node.timeout_s > 0:
            return await asyncio.wait_for(call(), timeout=node.timeout_s)
        return await call()

    def _next_frontier(
        self, results: dict[str, NodeResult], state: Blackboard
    ) -> list[str]:
        """Edges, unless a node overrode them with ``goto``.

        A node marked terminal contributes nothing, and an explicit ``goto``
        wins over the graph's edges for that node only.
        """
        nominated: set[str] = set()
        for name, result in results.items():
            if result.goto is not None:
                for target in result.goto:
                    if target not in self.graph.nodes:
                        raise GraphError(
                            f"node {name!r} tried to goto unknown node {target!r}"
                        )
                nominated.update(result.goto)
                continue
            if self.graph.nodes[name].terminal:
                continue
            nominated.update(self.graph.next_nodes(name, state))

        if not nominated:
            return []

        # JOIN_ALL: hold a node back while any predecessor is also nominated in
        # this round, so a fan-in waits for its whole fan-out.
        ready: list[str] = []
        for name in sorted(nominated):
            node = self.graph.nodes[name]
            if node.join == JOIN_ANY:
                ready.append(name)
                continue
            pending = {
                edge.source
                for edge in self.graph.predecessors(name)
                if edge.source in nominated and edge.source != name
            }
            if pending:
                continue
            ready.append(name)
        return ready or sorted(nominated)

    @staticmethod
    def _first_pause(
        results: dict[str, NodeResult],
    ) -> tuple[str, PauseRequest] | None:
        """Lowest node name wins, so a pause is deterministic too."""
        for name in sorted(results):
            if results[name].pause is not None:
                return name, results[name].pause  # type: ignore[return-value]
        return None

    def _save_checkpoint(
        self,
        run_id: str,
        state: Blackboard,
        frontier: list[str],
        tracker: BudgetTracker,
        history: list[StepRecord],
        pause: PauseRequest,
        paused_node: str,
    ) -> str:
        ok, problem = state.is_serialisable()
        if not ok:
            raise OrchestratorError(
                f"cannot pause for human review: run state is not JSON-serialisable "
                f"({problem}). Keep non-serialisable objects out of the blackboard."
            )
        checkpoint = Checkpoint.create(
            run_id=run_id,
            graph=self.graph.name,
            state=state.snapshot(),
            frontier=frontier,
            steps=tracker.steps,
            usage=tracker.usage,
            visits=dict(tracker.visits),
            pause=pause,
            history=[record.as_dict() for record in history],
            paused_node=paused_node,
        )
        return self.checkpoints.save(checkpoint)


def run_sync(runner: Runner, initial_state: dict[str, Any] | None = None, **kwargs: Any):
    """Convenience for scripts and the CLI."""
    return asyncio.run(runner.run(initial_state, **kwargs))


__all__ = ["NodeContext", "Runner", "run_sync"]
