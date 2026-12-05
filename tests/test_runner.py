"""Runner behaviour: the barrier scheduler, retries, budgets, pause/resume."""

from __future__ import annotations

import asyncio

import pytest

from orchestrator.budget import Budget
from orchestrator.checkpoint import MemoryCheckpointStore
from orchestrator.errors import GraphError, NodeError
from orchestrator.graph import JOIN_ANY, Graph
from orchestrator.runner import NodeContext, Runner
from orchestrator.tools import ToolRegistry, tool
from orchestrator.types import NodeResult, RunStatus, Usage


def node(**writes):
    async def handler(context: NodeContext) -> NodeResult:
        return NodeResult(writes=dict(writes), note=f"ran {context.node}")

    return handler


def runner_for(graph: Graph, **kwargs) -> Runner:
    kwargs.setdefault("budget", Budget(max_steps=25, max_seconds=5, max_node_visits=5))
    return Runner(graph, **kwargs)


# ------------------------------------------------------------- happy paths


async def test_a_linear_run_completes_and_accumulates_state():
    graph = Graph("linear")
    graph.add_node("a", node(a=1))
    graph.add_node("b", node(b=2))
    graph.add_node("c", node(c=3), terminal=True)
    graph.set_entry("a")
    graph.add_edge("a", "b")
    graph.add_edge("b", "c")

    outcome = await runner_for(graph).run()
    assert outcome.status is RunStatus.COMPLETED
    assert outcome.ok
    assert outcome.state == {"a": 1, "b": 2, "c": 3}
    assert outcome.steps == 3
    assert [r.node for r in outcome.history] == ["a", "b", "c"]


async def test_initial_state_is_available_to_the_first_node():
    async def read(context: NodeContext) -> NodeResult:
        return NodeResult(writes={"seen": context.require("goal")})

    graph = Graph()
    graph.add_node("a", read, terminal=True)
    graph.set_entry("a")
    assert (await runner_for(graph).run({"goal": "ship it"})).get("seen") == "ship it"


async def test_a_sync_handler_is_supported():
    def sync_handler(context: NodeContext) -> NodeResult:
        return NodeResult(writes={"ok": True})

    graph = Graph()
    graph.add_node("a", sync_handler, terminal=True)
    graph.set_entry("a")
    assert (await runner_for(graph).run()).get("ok") is True


# ------------------------------------------------------ parallel + barriers


def fan_graph() -> Graph:
    graph = Graph("fan")
    graph.add_node("start", node(started=True))
    for name in ("alpha", "bravo", "charlie"):
        graph.add_node(name, node(**{name: True}))
        graph.add_edge("start", name)
        graph.add_edge(name, "join")
    graph.add_node("join", node(joined=True), terminal=True)
    graph.set_entry("start")
    return graph


async def test_a_fan_out_runs_concurrently():
    order: list[str] = []

    def slow_node(name: str, delay: float):
        async def handler(context: NodeContext) -> NodeResult:
            await asyncio.sleep(delay)
            order.append(name)
            return NodeResult(writes={name: True})

        return handler

    graph = Graph("fan")
    graph.add_node("start", node())
    # Deliberately reverse-ordered delays: if these ran sequentially the whole
    # step would take 0.09s, and completion order would match dispatch order.
    for name, delay in (("alpha", 0.06), ("bravo", 0.02), ("charlie", 0.01)):
        graph.add_node(name, slow_node(name, delay))
        graph.add_edge("start", name)
        graph.add_edge(name, "join")
    graph.add_node("join", node(joined=True), terminal=True)
    graph.set_entry("start")

    outcome = await runner_for(graph).run()
    assert outcome.ok
    assert order == ["charlie", "bravo", "alpha"]  # genuinely concurrent


async def test_writes_are_applied_in_node_name_order_not_completion_order():
    """This is what makes a parallel run reproducible."""

    def appender(name: str, delay: float):
        async def handler(context: NodeContext) -> NodeResult:
            await asyncio.sleep(delay)
            return NodeResult(writes={"log": name})

        return handler

    graph = Graph("ordered")
    graph.add_node("start", node())
    for name, delay in (("alpha", 0.03), ("bravo", 0.01), ("charlie", 0.02)):
        graph.add_node(name, appender(name, delay))
        graph.add_edge("start", name)
        graph.add_edge(name, "join")
    graph.add_node("join", node(), terminal=True)
    graph.set_entry("start")

    outcome = await runner_for(graph).run(reducers={"log": "append"})
    # bravo finished first, charlie second, alpha last -- but the recorded
    # order is alphabetical.
    assert outcome.get("log") == ["alpha", "bravo", "charlie"]


async def test_the_same_graph_run_twice_produces_identical_state():
    graph = fan_graph()
    first = await runner_for(graph).run()
    second = await runner_for(graph).run()
    assert first.state == second.state
    assert first.steps == second.steps


async def test_a_join_waits_for_every_branch():
    graph = fan_graph()
    outcome = await runner_for(graph).run()
    assert outcome.ok
    assert outcome.visits["join"] == 1  # ran once, not once per branch
    assert outcome.state["joined"] is True


async def test_an_any_join_runs_as_soon_as_one_branch_lands():
    graph = Graph("any")
    graph.add_node("start", node())
    graph.add_node("slow", node(slow=True))
    graph.add_node("fast", node(fast=True))
    graph.add_node("sink", node(), join=JOIN_ANY, terminal=True)
    graph.set_entry("start")
    for name in ("slow", "fast"):
        graph.add_edge("start", name)
        graph.add_edge(name, "sink")

    outcome = await runner_for(graph).run()
    assert outcome.ok
    # With JOIN_ANY the sink is dispatched alongside the branches rather than
    # being held back for both.
    assert outcome.visits["sink"] >= 1


async def test_two_parallel_nodes_writing_one_key_is_a_loud_failure():
    graph = Graph("clash")
    graph.add_node("start", node())
    graph.add_node("left", node(shared="L"))
    graph.add_node("right", node(shared="R"))
    graph.add_node("end", node(), terminal=True)
    graph.set_entry("start")
    for name in ("left", "right"):
        graph.add_edge("start", name)
        graph.add_edge(name, "end")

    outcome = await runner_for(graph).run()
    assert outcome.status is RunStatus.FAILED
    assert "shared" in outcome.error


async def test_declaring_a_reducer_makes_that_write_legal():
    graph = Graph("clash")
    graph.add_node("start", node())
    graph.add_node("left", node(shared="L"))
    graph.add_node("right", node(shared="R"))
    graph.add_node("end", node(), terminal=True)
    graph.set_entry("start")
    for name in ("left", "right"):
        graph.add_edge("start", name)
        graph.add_edge(name, "end")

    outcome = await runner_for(graph).run(reducers={"shared": "append"})
    assert outcome.ok
    assert outcome.get("shared") == ["L", "R"]


# ------------------------------------------------------------ failure paths


async def test_a_failing_node_fails_the_run_and_keeps_partial_state():
    async def explode(context: NodeContext) -> NodeResult:
        raise NodeError("could not reach the index", node="b", retryable=False)

    graph = Graph()
    graph.add_node("a", node(a=1))
    graph.add_node("b", explode)
    graph.add_node("c", node(c=3), terminal=True)
    graph.set_entry("a")
    graph.add_edge("a", "b")
    graph.add_edge("b", "c")

    outcome = await runner_for(graph).run()
    assert outcome.status is RunStatus.FAILED
    assert "could not reach the index" in outcome.error
    assert outcome.state == {"a": 1}  # work done before the failure survives


async def test_a_retryable_node_is_retried():
    attempts = {"n": 0}

    async def flaky(context: NodeContext) -> NodeResult:
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise NodeError("transient", node="a")
        return NodeResult(writes={"ok": True})

    graph = Graph()
    graph.add_node("a", flaky, retries=2, terminal=True)
    graph.set_entry("a")

    outcome = await runner_for(graph).run()
    assert outcome.ok
    assert attempts["n"] == 3
    assert outcome.history[-1].attempts == 3


async def test_a_non_retryable_node_is_not_retried():
    attempts = {"n": 0}

    async def hopeless(context: NodeContext) -> NodeResult:
        attempts["n"] += 1
        raise NodeError("bad input", node="a", retryable=False)

    graph = Graph()
    graph.add_node("a", hopeless, retries=5, terminal=True)
    graph.set_entry("a")

    assert (await runner_for(graph).run()).status is RunStatus.FAILED
    assert attempts["n"] == 1


async def test_one_failing_branch_does_not_discard_its_siblings_work():
    """gather(return_exceptions=True): a sibling mid-flight is not cancelled."""
    finished: list[str] = []

    async def ok_node(context: NodeContext) -> NodeResult:
        await asyncio.sleep(0.02)
        finished.append(context.node)
        return NodeResult(writes={context.node: True})

    async def bad_node(context: NodeContext) -> NodeResult:
        raise NodeError("nope", node=context.node, retryable=False)

    graph = Graph()
    graph.add_node("start", node())
    graph.add_node("alpha", ok_node)
    graph.add_node("zulu", bad_node)
    graph.add_node("end", node(), terminal=True)
    graph.set_entry("start")
    for name in ("alpha", "zulu"):
        graph.add_edge("start", name)
        graph.add_edge(name, "end")

    outcome = await runner_for(graph).run()
    assert outcome.status is RunStatus.FAILED
    assert finished == ["alpha"]  # it was allowed to finish


async def test_a_node_timeout_is_enforced():
    async def sleepy(context: NodeContext) -> NodeResult:
        await asyncio.sleep(5)
        return NodeResult()

    graph = Graph()
    graph.add_node("a", sleepy, timeout_s=0.05, terminal=True)
    graph.set_entry("a")

    outcome = await runner_for(graph).run()
    assert outcome.status is RunStatus.FAILED
    assert "timeout" in outcome.error


async def test_a_handler_returning_the_wrong_type_is_a_clear_error():
    async def wrong(context: NodeContext):
        return {"not": "a NodeResult"}

    graph = Graph()
    graph.add_node("a", wrong, terminal=True)
    graph.set_entry("a")
    outcome = await runner_for(graph).run()
    assert outcome.status is RunStatus.FAILED
    assert "expected NodeResult" in outcome.error


# ---------------------------------------------------------- control flow


async def test_halt_finishes_the_run_immediately():
    async def stop(context: NodeContext) -> NodeResult:
        return NodeResult.finish(done=True)

    graph = Graph()
    graph.add_node("a", stop)
    graph.add_node("never", node(reached=True), terminal=True)
    graph.set_entry("a")
    graph.add_edge("a", "never")

    outcome = await runner_for(graph).run()
    assert outcome.ok
    assert outcome.get("done") is True
    assert "reached" not in outcome.state


async def test_goto_overrides_the_graph_edges():
    async def jumper(context: NodeContext) -> NodeResult:
        return NodeResult.jump("target", jumped=True)

    graph = Graph()
    graph.add_node("a", jumper)
    graph.add_node("normal", node(normal=True), terminal=True)
    graph.add_node("target", node(arrived=True), terminal=True)
    graph.set_entry("a")
    graph.add_edge("a", "normal")
    graph.add_edge("a", "target")

    outcome = await runner_for(graph).run()
    assert outcome.get("arrived") is True
    assert "normal" not in outcome.state


async def test_goto_to_an_unknown_node_is_an_error():
    async def jumper(context: NodeContext) -> NodeResult:
        return NodeResult.jump("ghost")

    graph = Graph()
    graph.add_node("a", jumper)
    graph.add_node("b", node(), terminal=True)
    graph.set_entry("a")
    graph.add_edge("a", "b")

    outcome = await runner_for(graph).run()
    assert outcome.status is RunStatus.FAILED
    assert "ghost" in outcome.error


async def test_a_conditional_loop_terminates_when_its_condition_flips():
    async def worker(context: NodeContext) -> NodeResult:
        return NodeResult(writes={"tries": int(context.get("tries", 0)) + 1})

    graph = Graph("loop")
    graph.add_node("work", worker)
    graph.add_node("done", node(finished=True), terminal=True)
    graph.set_entry("work")
    graph.add_branch(
        "work", {"done": lambda s: int(s.get("tries", 0)) >= 3}, default="work"
    )

    outcome = await runner_for(graph).run()
    assert outcome.ok
    assert outcome.get("tries") == 3
    assert outcome.get("finished") is True


# ------------------------------------------------------------- budget stops


async def test_an_unbounded_loop_is_stopped_by_the_visit_cap():
    """The characteristic agent failure is not a crash, it is a loop."""
    graph = Graph("spin")
    graph.add_node("spin", node(spun=True))
    graph.set_entry("spin")
    graph.add_edge("spin", "spin")

    outcome = await Runner(graph, budget=Budget(max_steps=100, max_node_visits=4)).run()
    assert outcome.status is RunStatus.EXHAUSTED
    assert outcome.visits["spin"] == 4
    assert "visit cap" in outcome.error


async def test_the_step_budget_stops_a_long_run_and_keeps_its_state():
    graph = Graph("spin")
    graph.add_node("spin", node(spun=True))
    graph.set_entry("spin")
    graph.add_edge("spin", "spin")

    outcome = await Runner(graph, budget=Budget(max_steps=3, max_node_visits=0)).run()
    assert outcome.status is RunStatus.EXHAUSTED
    assert outcome.steps == 3
    assert outcome.get("spun") is True  # partial work survives
    assert "steps budget" in outcome.error


async def test_the_cost_budget_stops_a_run():
    async def spender(context: NodeContext) -> NodeResult:
        return NodeResult(writes={"n": 1}, usage=Usage(cost_usd=0.01))

    graph = Graph("spend")
    graph.add_node("spend", spender)
    graph.set_entry("spend")
    graph.add_edge("spend", "spend")

    outcome = await Runner(
        graph, budget=Budget(max_steps=0, max_node_visits=0, max_cost_usd=0.025)
    ).run()
    assert outcome.status is RunStatus.EXHAUSTED
    assert "cost budget" in outcome.error
    assert outcome.usage.cost_usd == pytest.approx(0.03)


async def test_skipped_nodes_are_recorded_with_an_explanation():
    graph = Graph("spin")
    graph.add_node("spin", node())
    graph.set_entry("spin")
    graph.add_edge("spin", "spin")

    outcome = await Runner(graph, budget=Budget(max_node_visits=2)).run()
    skipped = [r for r in outcome.history if r.status == "skipped"]
    assert skipped
    assert "cycle breaker" in skipped[0].note


# ----------------------------------------------------------- human in loop


@tool(description="Publish something.", scopes={"publish"}, side_effects=True)
async def publish(text: str) -> str:
    return f"published {len(text)} chars"


def gate_graph() -> Graph:
    async def prepare(context: NodeContext) -> NodeResult:
        return NodeResult(writes={"draft": "the finished text"})

    async def gate(context: NodeContext) -> NodeResult:
        answer = context.resume_payload
        if answer is None:
            return NodeResult.ask_human(
                "approve publication?",
                options=("yes", "no"),
                payload={"draft": context.get("draft")},
            )
        if answer != "yes":
            return NodeResult.finish(published=False, decision=answer)
        result = await context.call_tool("publish", {"text": context.get("draft")})
        return NodeResult.finish(published=result.ok, detail=result.value)

    graph = Graph("gated")
    graph.add_node("prepare", prepare)
    graph.add_node("gate", gate, scopes={"publish"}, terminal=True)
    graph.set_entry("prepare")
    graph.add_edge("prepare", "gate")
    return graph


async def test_a_run_pauses_and_reports_what_it_needs():
    runner = runner_for(gate_graph(), tools=ToolRegistry([publish]))
    outcome = await runner.run()
    assert outcome.status is RunStatus.PAUSED
    assert outcome.pause.reason == "approve publication?"
    assert outcome.pause.options == ("yes", "no")
    assert outcome.pause.payload["draft"] == "the finished text"
    assert outcome.resume_token


async def test_resuming_with_an_answer_completes_the_run():
    store = MemoryCheckpointStore()
    runner = runner_for(gate_graph(), tools=ToolRegistry([publish]), checkpoints=store)
    paused = await runner.run()
    final = await runner.resume(paused.resume_token, "yes")
    assert final.status is RunStatus.COMPLETED
    assert final.get("published") is True
    assert "published" in final.get("detail")


async def test_a_declined_review_is_honoured():
    runner = runner_for(gate_graph(), tools=ToolRegistry([publish]))
    paused = await runner.run()
    final = await runner.resume(paused.resume_token, "no")
    assert final.get("published") is False
    assert final.get("decision") == "no"


async def test_state_survives_the_pause():
    runner = runner_for(gate_graph(), tools=ToolRegistry([publish]))
    paused = await runner.run()
    final = await runner.resume(paused.resume_token, "yes")
    assert final.get("draft") == "the finished text"


async def test_budget_consumption_is_carried_across_a_pause():
    """A run must not be able to evade its limits by pausing."""
    store = MemoryCheckpointStore()
    runner = runner_for(gate_graph(), tools=ToolRegistry([publish]), checkpoints=store)
    paused = await runner.run()
    final = await runner.resume(paused.resume_token, "yes")
    assert final.steps > paused.steps


async def test_a_consumed_checkpoint_is_deleted():
    store = MemoryCheckpointStore()
    runner = runner_for(gate_graph(), tools=ToolRegistry([publish]), checkpoints=store)
    paused = await runner.run()
    assert len(store) == 1
    await runner.resume(paused.resume_token, "yes")
    assert len(store) == 0


async def test_unserialisable_state_cannot_be_paused_and_says_so():
    async def stash(context: NodeContext) -> NodeResult:
        return NodeResult(writes={"socket": object()})

    async def gate(context: NodeContext) -> NodeResult:
        if context.resume_payload is None:
            return NodeResult.ask_human("check this")
        return NodeResult.finish()

    graph = Graph()
    graph.add_node("stash", stash)
    graph.add_node("gate", gate, terminal=True)
    graph.set_entry("stash")
    graph.add_edge("stash", "gate")

    outcome = await runner_for(graph).run()
    assert outcome.status is RunStatus.FAILED
    assert "not JSON-serialisable" in outcome.error


# ------------------------------------------------------------------- tools


async def test_a_node_calls_tools_with_only_its_own_scopes():
    """A handler cannot grant itself a capability the graph withheld."""

    async def caller(context: NodeContext) -> NodeResult:
        result = await context.call_tool("publish", {"text": "hi"})
        return NodeResult(writes={"ok": result.ok, "error": result.error})

    graph = Graph()
    graph.add_node("a", caller, terminal=True)  # no scopes granted
    graph.set_entry("a")

    outcome = await runner_for(graph, tools=ToolRegistry([publish])).run()
    assert outcome.get("ok") is False
    assert "publish" in outcome.get("error")


async def test_tool_calls_are_counted_into_usage():
    async def caller(context: NodeContext) -> NodeResult:
        await context.call_tool("publish", {"text": "hi"})
        return NodeResult()

    graph = Graph()
    graph.add_node("a", caller, scopes={"publish"}, terminal=True)
    graph.set_entry("a")

    outcome = await runner_for(graph, tools=ToolRegistry([publish])).run()
    assert outcome.usage.tool_calls == 1


async def test_model_usage_recorded_by_a_handler_is_aggregated():
    async def caller(context: NodeContext) -> NodeResult:
        context.record_usage(Usage(prompt_tokens=10, completion_tokens=5, cost_usd=0.01))
        return NodeResult()

    graph = Graph()
    graph.add_node("a", caller, terminal=True)
    graph.set_entry("a")

    outcome = await runner_for(graph).run()
    assert outcome.usage.total_tokens == 15
    assert outcome.usage.cost_usd == pytest.approx(0.01)


# ------------------------------------------------------------------- misc


async def test_the_runner_compiles_an_uncompiled_graph():
    graph = Graph()
    graph.add_node("a", node(), terminal=True)
    graph.set_entry("a")
    assert not graph.compiled
    Runner(graph)
    assert graph.compiled


async def test_a_graph_that_cannot_compile_is_rejected_at_construction():
    graph = Graph()
    graph.add_node("a", node())  # not terminal, no edges
    graph.set_entry("a")
    with pytest.raises(GraphError):
        Runner(graph)


async def test_the_outcome_serialises_for_logging():
    graph = Graph()
    graph.add_node("a", node(x=1), terminal=True)
    graph.set_entry("a")
    payload = (await runner_for(graph).run()).as_dict()
    assert payload["status"] == "completed"
    assert payload["state"] == {"x": 1}
    assert payload["history"][0]["node"] == "a"


async def test_an_empty_collaborator_is_not_mistaken_for_a_missing_one():
    """Regression.

    ToolRegistry, MemoryCheckpointStore and Tracer all define __len__, so an
    empty instance is falsy. Written as `tools or ToolRegistry()`, the runner
    threw away exactly the objects a caller had just passed in -- and the
    symptom was a checkpoint store that appeared to lose every checkpoint.
    """
    from orchestrator.tracing import Tracer

    store = MemoryCheckpointStore()
    registry = ToolRegistry()
    tracer = Tracer(run_id="fixed-run-id")

    graph = Graph()
    graph.add_node("a", node(x=1), terminal=True)
    graph.set_entry("a")

    runner = Runner(graph, tools=registry, checkpoints=store, tracer=tracer)
    assert runner.tools is registry
    assert runner.checkpoints is store

    outcome = await runner.run()
    assert outcome.run_id == "fixed-run-id"
    assert len(tracer) > 0


async def test_a_paused_run_is_not_marked_as_an_error_in_the_trace():
    """Marking a pause as an error makes every trace of a working workflow
    look broken."""
    from orchestrator.tracing import Tracer

    tracer = Tracer(run_id="t")
    runner = runner_for(gate_graph(), tools=ToolRegistry([publish]), tracer=tracer)
    outcome = await runner.run()
    assert outcome.status is RunStatus.PAUSED

    run_span = next(s for s in tracer if s.kind == "run")
    assert run_span.status == "paused"
    assert "waiting on a human" in tracer.tree()


async def test_a_model_call_through_the_context_appears_in_the_trace():
    from orchestrator.models import Rule, ScriptedModel
    from orchestrator.tracing import Tracer

    model = ScriptedModel([Rule("hello", "hi there")], name="fake")

    async def handler(context: NodeContext) -> NodeResult:
        reply = await context.call_model(model, "sys", "hello")
        return NodeResult(writes={"said": reply.text})

    graph = Graph()
    graph.add_node("a", handler, terminal=True)
    graph.set_entry("a")

    tracer = Tracer()
    outcome = await runner_for(graph, tracer=tracer).run()
    assert outcome.get("said") == "hi there"
    assert [s.name for s in tracer.by_kind("model")] == ["fake"]
    assert outcome.usage.model_calls == 1


async def test_a_failing_model_call_is_recorded_as_an_error_span():
    from orchestrator.tracing import Tracer

    class Broken:
        name = "broken"

        async def complete(self, system, user, *, max_tokens=1024):
            raise RuntimeError("upstream down")

    async def handler(context: NodeContext) -> NodeResult:
        await context.call_model(Broken(), "sys", "hi")
        return NodeResult()

    graph = Graph()
    graph.add_node("a", handler, terminal=True)
    graph.set_entry("a")

    tracer = Tracer()
    outcome = await runner_for(graph, tracer=tracer).run()
    assert outcome.status is RunStatus.FAILED
    model_span = next(s for s in tracer.by_kind("model"))
    assert model_span.status == "error"
    assert "upstream down" in model_span.error
