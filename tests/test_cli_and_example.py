"""The example workflow is part of the test suite, not a sample to rot.

It exercises the whole runtime end to end: parallel fan-out, a reducer, a
revision loop, a human gate, checkpoint/resume and a side-effecting tool.
"""

from __future__ import annotations

import json

from examples.research_workflow import build_graph, build_runner, kb_search, post_summary
from orchestrator import Budget, Runner, ToolRegistry
from orchestrator.cli import main
from orchestrator.tracing import Tracer


def runner(**kwargs) -> Runner:
    """A runner with a FRESH model each time.

    A scripted model carries per-rule call counters, so sharing one across
    tests makes the critic approve immediately in the second test onwards --
    exactly the hidden state that makes an agent system irreproducible.
    """
    kwargs.setdefault("tools", ToolRegistry([kb_search, post_summary]))
    kwargs.setdefault("budget", Budget(max_steps=30, max_seconds=10, max_node_visits=5))
    return build_runner(**kwargs)


GOAL = {"goal": "Explain the checkout latency regression on 2026-11-28."}


def test_the_example_graph_compiles():
    graph = build_graph()
    assert graph.compiled
    assert graph.has_cycle()  # draft <-> review is a loop, by design
    assert graph.entry == "plan"


async def test_the_workflow_pauses_at_the_human_gate():
    outcome = await runner().run(GOAL, reducers={"findings": "append"})
    assert outcome.status.value == "paused"
    assert outcome.pause.options == ("post", "hold")
    assert outcome.pause.payload["summary"]
    assert outcome.resume_token


async def test_three_researchers_run_and_their_findings_are_collected():
    outcome = await runner().run(GOAL, reducers={"findings": "append"})
    findings = outcome.get("findings")
    assert len(findings) == 3
    # The append reducer is what makes three concurrent writers to one key legal.
    assert all(isinstance(f, str) for f in findings)


async def test_the_critic_forces_exactly_one_revision():
    outcome = await runner().run(GOAL, reducers={"findings": "append"})
    assert outcome.get("revisions") == 1
    assert outcome.visits["draft"] == 2
    assert outcome.visits["review"] == 2


async def test_resuming_with_post_publishes():
    r = runner()
    paused = await r.run(GOAL, reducers={"findings": "append"})
    final = await r.resume(paused.resume_token, "post")
    assert final.status.value == "completed"
    assert final.get("published") is True
    assert "posted" in final.get("publish_detail")


async def test_resuming_with_hold_does_not_publish():
    r = runner()
    paused = await r.run(GOAL, reducers={"findings": "append"})
    final = await r.resume(paused.resume_token, "hold")
    assert final.get("published") is False
    assert final.get("decision") == "hold"


async def test_the_run_is_reproducible():
    """Compares the WHOLE state, not a few keys.

    The weaker version of this test passed while run state still contained
    random uuid task ids, and CI's determinism job -- which diffs everything --
    was what caught it. A guarantee is only tested if the test is as strict as
    the guarantee.
    """

    async def once():
        r = runner()
        paused = await r.run(GOAL, reducers={"findings": "append"})
        final = await r.resume(paused.resume_token, "post")
        return final

    first, second = await once(), await once()
    assert first.state == second.state
    assert first.steps == second.steps
    assert first.visits == second.visits
    assert [(r.node, r.status, r.writes) for r in first.history] == [
        (r.node, r.status, r.writes) for r in second.history
    ]


async def test_nothing_in_run_state_is_random():
    """Specifically: task ids are content-derived, not uuids."""
    first = await runner().run(GOAL, reducers={"findings": "append"})
    second = await runner().run(GOAL, reducers={"findings": "append"})
    ids_a = [t["task_id"] for t in first.get("tasks")]
    ids_b = [t["task_id"] for t in second.get("tasks")]
    assert ids_a == ids_b
    assert len(set(ids_a)) == len(ids_a)  # still unique within a plan


async def test_the_trace_shows_nodes_and_tool_calls():
    tracer = Tracer(run_id="traced")
    paused = await runner(tracer=tracer).run(GOAL, reducers={"findings": "append"})
    assert paused.status.value == "paused"
    rendered = tracer.tree()
    assert "incident-review [run]" in rendered
    assert "plan [node]" in rendered
    assert "kb_search [tool]" in rendered
    assert len(tracer.by_kind("tool")) == 3  # one per researcher


async def test_the_whole_workflow_stays_inside_a_small_budget():
    outcome = await runner(budget=Budget(max_steps=15, max_node_visits=4)).run(
        GOAL, reducers={"findings": "append"}
    )
    assert outcome.status.value == "paused"
    assert outcome.steps <= 15


# -------------------------------------------------------------------- CLI


def test_graph_prints_mermaid(capsys):
    assert main(["graph"]) == 0
    out = capsys.readouterr().out
    assert "flowchart TD" in out
    assert "research_0" in out


def test_graph_json_describes_the_structure(capsys):
    assert main(["graph", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["entry"] == "plan"
    assert payload["has_cycle"] is True
    assert any(n["name"] == "approve" and n["terminal"] for n in payload["nodes"])


def test_run_executes_the_workflow(capsys):
    assert main(["run"]) == 0
    out = capsys.readouterr().out
    assert "paused" in out
    assert "completed" in out
    assert "published=True" in out


def test_trace_renders_a_saved_file(capsys, tmp_path):
    tracer = Tracer(run_id="r")
    run = tracer.start("workflow", "run")
    node = tracer.start("plan", "node")
    tracer.end(node, status="error", error="broke")
    tracer.end(run)
    path = tmp_path / "t.jsonl"
    tracer.save(path)

    assert main(["trace", str(path)]) == 0
    out = capsys.readouterr().out
    assert "workflow [run]" in out
    assert "plan [node] ✗" in out
    assert "! broke" in out
    assert "2 spans, 1 error" in out


def test_trace_reports_a_missing_file(capsys):
    assert main(["trace", "/nonexistent/trace.jsonl"]) == 1
    assert "no such trace file" in capsys.readouterr().err


def test_trace_reports_an_empty_file(capsys, tmp_path):
    path = tmp_path / "empty.jsonl"
    path.write_text("", encoding="utf-8")
    assert main(["trace", str(path)]) == 1
    assert "empty" in capsys.readouterr().err


def test_checkpoints_lists_a_paused_run(capsys, tmp_path):
    from orchestrator.checkpoint import FileCheckpointStore

    store = FileCheckpointStore(tmp_path / "ck")
    r = runner(checkpoints=store)
    import asyncio

    asyncio.run(r.run(GOAL, reducers={"findings": "append"}))

    assert main(["checkpoints", str(tmp_path / "ck")]) == 0
    out = capsys.readouterr().out
    assert "graph=incident-review" in out
    assert "node=approve" in out
    assert "ready to post publicly" in out
    assert "['post', 'hold']" in out


def test_checkpoints_reports_an_empty_directory(capsys, tmp_path):
    assert main(["checkpoints", str(tmp_path / "none")]) == 0
    assert "no checkpoints" in capsys.readouterr().out
