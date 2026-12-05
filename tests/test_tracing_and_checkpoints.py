from __future__ import annotations

import json

import pytest

from orchestrator.checkpoint import (
    Checkpoint,
    FileCheckpointStore,
    MemoryCheckpointStore,
)
from orchestrator.errors import CheckpointError
from orchestrator.tracing import Tracer
from orchestrator.types import PauseRequest, Usage

# ------------------------------------------------------------------ tracing


def built_tracer() -> Tracer:
    tracer = Tracer(run_id="run-1")
    run = tracer.start("workflow", "run")
    node = tracer.start("plan", "node")
    model = tracer.start("gpt", "model")
    tracer.end(model, usage=Usage(prompt_tokens=10, completion_tokens=5, cost_usd=0.01))
    tracer.end(node, usage=Usage(prompt_tokens=10, completion_tokens=5, cost_usd=0.01))
    failing = tracer.start("research", "node")
    tracer.end(failing, status="error", error="index unreachable")
    tracer.end(run)
    return tracer


def test_spans_nest_under_their_parent():
    tracer = built_tracer()
    roots = tracer.children_of(None)
    assert [s.name for s in roots] == ["workflow"]
    assert {s.name for s in tracer.children_of(roots[0].span_id)} == {"plan", "research"}


def test_the_tree_shows_names_kinds_timings_and_errors():
    rendered = built_tracer().tree()
    assert "workflow [run]" in rendered
    assert "plan [node]" in rendered
    assert "gpt [model]" in rendered
    assert "research [node] ✗" in rendered
    assert "! index unreachable" in rendered
    assert "ms" in rendered


def test_usage_is_not_double_counted_up_the_tree():
    """A node span carries its own usage and contains a model span with the
    same usage; summing everything would report twice the real cost."""
    total = built_tracer().total_usage()
    assert total.total_tokens == 15
    assert total.cost_usd == pytest.approx(0.01)


def test_spans_are_queryable_by_kind():
    tracer = built_tracer()
    assert len(tracer.by_kind("node")) == 2
    assert len(tracer.by_kind("model")) == 1


def test_the_summary_counts_errors():
    summary = built_tracer().summary()
    assert summary["run_id"] == "run-1"
    assert summary["nodes"] == 2
    assert summary["errors"] == 1


def test_the_slowest_spans_can_be_listed():
    assert built_tracer().slowest(2)


def test_jsonl_export_is_one_span_per_line():
    lines = built_tracer().to_jsonl().splitlines()
    assert len(lines) == 4
    first = json.loads(lines[0])
    assert first["run_id"] == "run-1"
    assert first["name"] == "workflow"


def test_a_trace_can_be_saved_to_disk(tmp_path):
    path = tmp_path / "traces" / "run.jsonl"
    built_tracer().save(path)
    assert path.exists()
    assert len(path.read_text(encoding="utf-8").strip().splitlines()) == 4


def test_a_disabled_tracer_records_nothing_but_still_works():
    tracer = Tracer(enabled=False)
    span = tracer.start("x", "node")
    tracer.end(span)
    assert len(tracer) == 0
    assert tracer.tree() == ""


def test_the_stack_recovers_if_a_span_is_ended_out_of_order():
    tracer = Tracer()
    outer = tracer.start("outer", "run")
    inner = tracer.start("inner", "node")
    tracer.end(outer)   # ended before its child
    tracer.end(inner)
    # The next root span must still attach to the root, not to a stale parent.
    after = tracer.start("after", "node")
    assert after.parent_id is None


# -------------------------------------------------------------- checkpoints


def sample() -> Checkpoint:
    return Checkpoint.create(
        run_id="run-1",
        graph="demo",
        state={"draft": "text", "count": 3},
        frontier=["gate"],
        steps=7,
        usage=Usage(prompt_tokens=100, completion_tokens=20, cost_usd=0.05),
        visits={"draft": 2, "gate": 1},
        pause=PauseRequest("approve?", options=("yes", "no"), payload={"x": 1}),
        history=[{"step": 1, "node": "draft", "status": "ok"}],
        paused_node="gate",
    )


def test_a_checkpoint_round_trips_through_a_dict():
    original = sample()
    restored = Checkpoint.from_dict(original.to_dict())
    assert restored.token == original.token
    assert restored.state == original.state
    assert restored.frontier == ["gate"]
    assert restored.steps == 7
    assert restored.usage.total_tokens == 120
    assert restored.visits == {"draft": 2, "gate": 1}
    assert restored.pause.options == ("yes", "no")
    assert restored.paused_node == "gate"


def test_the_memory_store_saves_loads_and_deletes():
    store = MemoryCheckpointStore()
    checkpoint = sample()
    token = store.save(checkpoint)
    assert store.list_tokens() == [token]
    assert store.load(token).state == checkpoint.state
    store.delete(token)
    assert store.list_tokens() == []


def test_loading_an_unknown_token_is_an_error():
    with pytest.raises(CheckpointError, match="no checkpoint"):
        MemoryCheckpointStore().load("nope")


def test_the_file_store_writes_readable_json(tmp_path):
    store = FileCheckpointStore(tmp_path / "ck")
    token = store.save(sample())
    path = tmp_path / "ck" / f"{token}.json"
    assert path.exists()
    # A pause is a human-facing event, so the checkpoint is readable by one.
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["pause"]["reason"] == "approve?"
    assert store.load(token).steps == 7


def test_the_file_store_lists_and_deletes(tmp_path):
    store = FileCheckpointStore(tmp_path / "ck")
    token = store.save(sample())
    assert store.list_tokens() == [token]
    store.delete(token)
    assert store.list_tokens() == []


def test_an_empty_directory_lists_nothing(tmp_path):
    assert FileCheckpointStore(tmp_path / "missing").list_tokens() == []


def test_a_path_traversing_token_is_refused(tmp_path):
    store = FileCheckpointStore(tmp_path / "ck")
    with pytest.raises(CheckpointError, match="unsafe"):
        store.load("../../etc/passwd")


def test_saving_unserialisable_state_explains_the_problem(tmp_path):
    store = FileCheckpointStore(tmp_path / "ck")
    checkpoint = Checkpoint.create(
        run_id="r",
        graph="g",
        state={"socket": object()},
        frontier=[],
        steps=0,
        usage=Usage(),
        visits={},
    )
    with pytest.raises(CheckpointError, match="not JSON-serialisable"):
        store.save(checkpoint)


def test_a_corrupt_checkpoint_file_is_reported(tmp_path):
    directory = tmp_path / "ck"
    directory.mkdir()
    (directory / "bad.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(CheckpointError, match="not a valid checkpoint"):
        FileCheckpointStore(directory).load("bad")


def test_tool_calls_are_included_in_the_total():
    """Regression: 'bearing usage' tested only tokens and cost, so a tool span
    -- which records tool_calls and nothing else -- was dropped entirely."""
    tracer = Tracer()
    run = tracer.start("w", "run")
    node = tracer.start("n", "node")
    tool_span = tracer.start("search", "tool")
    tracer.end(tool_span, usage=Usage(tool_calls=1))
    model_span = tracer.start("m", "model")
    tracer.end(model_span, usage=Usage(prompt_tokens=10, model_calls=1))
    tracer.end(node, usage=Usage(prompt_tokens=10, tool_calls=1, model_calls=1))
    tracer.end(run)

    total = tracer.total_usage()
    assert total.tool_calls == 1       # counted once, not zero and not twice
    assert total.model_calls == 1
    assert total.prompt_tokens == 10


def test_the_summary_reports_model_calls_from_spans_and_from_usage():
    """These must agree. A summary saying 0 model calls beside a non-zero token
    count is worse than no summary."""
    tracer = Tracer()
    run = tracer.start("w", "run")
    model_span = tracer.start("m", "model")
    tracer.end(model_span, usage=Usage(prompt_tokens=40, model_calls=1))
    tracer.end(run)
    summary = tracer.summary()
    assert summary["model_calls"] == 1
    assert summary["model_calls_recorded"] == 1
