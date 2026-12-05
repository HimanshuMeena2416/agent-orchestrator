from __future__ import annotations

import pytest

from orchestrator.budget import Budget, BudgetTracker
from orchestrator.errors import BudgetExhausted, StateConflict
from orchestrator.state import Blackboard, append_reducer, merge_reducer
from orchestrator.types import Usage

# ---------------------------------------------------------------- blackboard


def test_writes_land_and_are_readable():
    board = Blackboard()
    touched = board.apply({"a": 1, "b": 2}, writer="n1")
    assert board.get("a") == 1
    assert set(touched) == {"a", "b"}
    assert board.version == 1


def test_require_names_the_available_keys_when_one_is_missing():
    """A missing key almost always means the graph ran nodes out of order."""
    board = Blackboard(data={"goal": "x"})
    with pytest.raises(KeyError, match="goal"):
        board.require("summary")


def test_a_barrier_applies_every_writer_at_once():
    board = Blackboard()
    board.apply_batch({"n2": {"b": 2}, "n1": {"a": 1}})
    assert board.data == {"a": 1, "b": 2}
    assert board.version == 1  # one barrier, one version bump


def test_the_result_does_not_depend_on_completion_order():
    """Writes are ordered by node name, so parallel runs are reproducible."""
    first = Blackboard()
    first.apply_batch({"alpha": {"x": "a"}, "beta": {"y": "b"}})
    second = Blackboard()
    second.apply_batch({"beta": {"y": "b"}, "alpha": {"x": "a"}})
    assert first.data == second.data


def test_two_writers_to_one_key_is_an_error_not_a_coin_flip():
    board = Blackboard()
    with pytest.raises(StateConflict) as excinfo:
        board.apply_batch({"n1": {"shared": 1}, "n2": {"shared": 2}})
    assert excinfo.value.key == "shared"
    assert excinfo.value.writers == ["n1", "n2"]


def test_a_conflict_leaves_state_untouched():
    """The whole barrier is refused, never half-applied."""
    board = Blackboard(data={"existing": "kept"})
    with pytest.raises(StateConflict):
        board.apply_batch({"n1": {"shared": 1, "extra": 9}, "n2": {"shared": 2}})
    assert board.data == {"existing": "kept"}


def test_a_declared_reducer_makes_concurrent_writes_legal():
    board = Blackboard()
    board.set_reducer("findings", "append")
    board.apply_batch({"n1": {"findings": "a"}, "n2": {"findings": "b"}})
    assert board.get("findings") == ["a", "b"]


def test_the_append_reducer_accumulates_across_barriers():
    board = Blackboard()
    board.set_reducer("log", "append")
    board.apply({"log": "one"}, writer="n")
    board.apply({"log": "two"}, writer="n")
    assert board.get("log") == ["one", "two"]


def test_the_merge_reducer_combines_dicts():
    board = Blackboard()
    board.set_reducer("meta", "merge")
    board.apply_batch({"n1": {"meta": {"a": 1}}, "n2": {"meta": {"b": 2}}})
    assert board.get("meta") == {"a": 1, "b": 2}


def test_the_add_reducer_sums():
    board = Blackboard()
    board.set_reducer("count", "add")
    board.apply_batch({"n1": {"count": 2}, "n2": {"count": 3}})
    assert board.get("count") == 5


def test_append_reducer_flattens_an_incoming_list():
    assert append_reducer(["a"], ["b", "c"]) == ["a", "b", "c"]
    assert append_reducer(None, "x") == ["x"]


def test_merge_reducer_lets_the_incoming_value_win():
    assert merge_reducer({"a": 1}, {"a": 2}) == {"a": 2}


def test_a_snapshot_cannot_be_used_to_mutate_live_state():
    board = Blackboard(data={"nested": {"x": 1}})
    snapshot = board.snapshot()
    snapshot["nested"]["x"] = 99
    assert board.get("nested")["x"] == 1


def test_serialisability_is_checkable_before_a_pause():
    """Finding out state cannot be saved at the moment you pause for human
    review is the worst possible time."""
    ok, _ = Blackboard(data={"a": 1}).is_serialisable()
    assert ok
    ok, problem = Blackboard(data={"socket": object()}).is_serialisable()
    assert not ok
    assert problem


def test_a_board_round_trips_through_a_dict():
    board = Blackboard(data={"a": 1})
    board.set_reducer("append", "append")
    restored = Blackboard.from_dict(board.to_dict())
    assert restored.data == {"a": 1}
    assert "append" in restored.reducers


# -------------------------------------------------------------------- budget


def test_the_step_limit_stops_a_run():
    tracker = BudgetTracker(budget=Budget(max_steps=2, max_seconds=0))
    tracker.check()
    tracker.record_step("a")
    tracker.check()
    tracker.record_step("b")
    with pytest.raises(BudgetExhausted) as excinfo:
        tracker.check()
    assert excinfo.value.kind == "steps"


def test_the_token_limit_stops_a_run():
    tracker = BudgetTracker(budget=Budget(max_steps=0, max_seconds=0, max_tokens=100))
    tracker.record_usage(Usage(prompt_tokens=60, completion_tokens=50))
    with pytest.raises(BudgetExhausted, match="tokens"):
        tracker.check()


def test_the_cost_limit_stops_a_run():
    tracker = BudgetTracker(budget=Budget(max_steps=0, max_seconds=0, max_cost_usd=0.01))
    tracker.record_usage(Usage(cost_usd=0.02))
    with pytest.raises(BudgetExhausted, match="cost"):
        tracker.check()


def test_the_time_limit_stops_a_run():
    tracker = BudgetTracker(budget=Budget(max_steps=0, max_seconds=0.001))
    tracker.started_at -= 1.0
    with pytest.raises(BudgetExhausted, match="time"):
        tracker.check()


def test_a_zero_limit_means_unlimited():
    tracker = BudgetTracker(
        budget=Budget(max_steps=0, max_seconds=0, max_tokens=0, max_cost_usd=0)
    )
    for i in range(500):
        tracker.record_step(f"n{i}")
    tracker.record_usage(Usage(prompt_tokens=10**9, cost_usd=10**6))
    tracker.check()


def test_the_visit_cap_breaks_a_two_node_cycle_early():
    """Cheaper than waiting for the global step limit to notice."""
    tracker = BudgetTracker(budget=Budget(max_node_visits=3))
    for _ in range(3):
        assert not tracker.would_exceed_visits("loop")
        tracker.record_step("loop")
    assert tracker.would_exceed_visits("loop")
    assert not tracker.would_exceed_visits("other")


def test_remaining_reports_none_for_a_disabled_limit():
    tracker = BudgetTracker(budget=Budget(max_steps=10, max_seconds=0, max_tokens=0))
    remaining = tracker.remaining()
    assert remaining["steps"] == 10
    assert remaining["seconds"] is None
    assert remaining["tokens"] is None


def test_exhausted_names_the_limit_without_raising():
    tracker = BudgetTracker(budget=Budget(max_steps=1))
    assert tracker.exhausted() is None
    tracker.record_step("a")
    assert tracker.exhausted() == "steps"


def test_usage_adds_componentwise():
    total = Usage(prompt_tokens=10, cost_usd=0.1, model_calls=1) + Usage(
        completion_tokens=5, cost_usd=0.2, tool_calls=2
    )
    assert total.total_tokens == 15
    assert total.cost_usd == pytest.approx(0.3)
    assert total.model_calls == 1 and total.tool_calls == 2
