from __future__ import annotations

import pytest

from orchestrator.errors import GraphError
from orchestrator.graph import JOIN_ANY, Graph, Node
from orchestrator.state import Blackboard
from orchestrator.types import NodeResult


async def noop(context) -> NodeResult:
    return NodeResult()


def linear() -> Graph:
    graph = Graph("linear")
    graph.add_node("a", noop)
    graph.add_node("b", noop)
    graph.add_node("c", noop, terminal=True)
    graph.set_entry("a")
    graph.add_edge("a", "b")
    graph.add_edge("b", "c")
    return graph


# ------------------------------------------------------------- compile-time


def test_a_valid_graph_compiles():
    assert linear().compile().compiled


def test_an_empty_graph_is_refused():
    with pytest.raises(GraphError, match="no nodes"):
        Graph().compile()


def test_a_graph_without_an_entry_is_refused():
    graph = Graph()
    graph.add_node("a", noop, terminal=True)
    with pytest.raises(GraphError, match="no entry node"):
        graph.compile()


def test_an_entry_that_does_not_exist_lists_the_known_nodes():
    graph = Graph()
    graph.add_node("a", noop, terminal=True)
    graph.set_entry("ghost")
    with pytest.raises(GraphError, match="known nodes: a"):
        graph.compile()


def test_an_edge_to_an_unknown_node_is_caught_before_the_run():
    """A typo in an edge target must not surface halfway through a paid run."""
    graph = linear()
    graph.add_edge("b", "typo")
    with pytest.raises(GraphError, match="unknown target 'typo'"):
        graph.compile()


def test_an_edge_from_an_unknown_node_is_caught():
    graph = linear()
    graph.add_edge("typo", "c")
    with pytest.raises(GraphError, match="unknown source 'typo'"):
        graph.compile()


def test_an_unreachable_node_is_refused():
    graph = linear()
    graph.add_node("orphan", noop, terminal=True)
    with pytest.raises(GraphError, match=r"\['orphan'\] cannot be reached"):
        graph.compile()


def test_a_dead_end_must_declare_itself_terminal():
    """Otherwise a forgotten edge is a run that quietly stops early."""
    graph = Graph()
    graph.add_node("a", noop)
    graph.add_node("b", noop)  # no outgoing edge, not terminal
    graph.set_entry("a")
    graph.add_edge("a", "b")
    with_error = pytest.raises(GraphError, match="mark it terminal=True")
    with with_error:
        graph.compile()


def test_a_duplicate_node_name_is_refused():
    graph = Graph()
    graph.add_node("a", noop, terminal=True)
    with pytest.raises(GraphError, match="already exists"):
        graph.add_node("a", noop)


def test_a_node_needs_a_name():
    with pytest.raises(GraphError, match="non-empty name"):
        Node(name="  ", handler=noop)


def test_an_unknown_join_mode_is_refused():
    with pytest.raises(GraphError, match="join must be"):
        Node(name="a", handler=noop, join="sometimes")


def test_negative_retries_are_refused():
    with pytest.raises(GraphError, match="retries cannot be negative"):
        Node(name="a", handler=noop, retries=-1)


# ---------------------------------------------------------------- structure


def test_cycles_are_allowed_because_the_useful_patterns_are_loops():
    graph = Graph()
    graph.add_node("draft", noop)
    graph.add_node("review", noop)
    graph.add_node("done", noop, terminal=True)
    graph.set_entry("draft")
    graph.add_edge("draft", "review")
    graph.add_edge("review", "draft")
    graph.add_edge("review", "done")
    graph.compile()
    assert graph.has_cycle()


def test_a_linear_graph_has_no_cycle():
    assert not linear().has_cycle()


def test_conditional_edges_select_targets_from_state():
    graph = Graph()
    graph.add_node("start", noop)
    graph.add_node("yes", noop, terminal=True)
    graph.add_node("no", noop, terminal=True)
    graph.set_entry("start")
    graph.add_edge("start", "yes", when=lambda s: s.get("flag") is True)
    graph.add_edge("start", "no", when=lambda s: s.get("flag") is not True)
    graph.compile()

    assert graph.next_nodes("start", Blackboard(data={"flag": True})) == ["yes"]
    assert graph.next_nodes("start", Blackboard(data={"flag": False})) == ["no"]


def test_add_branch_wires_a_default_for_when_no_condition_holds():
    """A branch where nothing matches is the commonest way a graph sticks."""
    graph = Graph()
    graph.add_node("review", noop)
    graph.add_node("approve", noop, terminal=True)
    graph.add_node("revise", noop)
    graph.set_entry("review")
    graph.add_branch("review", {"approve": lambda s: bool(s.get("ok"))}, default="revise")
    graph.add_edge("revise", "review")
    graph.compile()

    assert graph.next_nodes("review", Blackboard(data={"ok": True})) == ["approve"]
    assert graph.next_nodes("review", Blackboard(data={})) == ["revise"]


def test_next_nodes_is_sorted_so_dispatch_is_stable():
    graph = Graph()
    graph.add_node("start", noop)
    for name in ("zulu", "alpha", "mike"):
        graph.add_node(name, noop, terminal=True)
        graph.add_edge("start", name)
    graph.set_entry("start")
    graph.compile()
    assert graph.next_nodes("start", Blackboard()) == ["alpha", "mike", "zulu"]


def test_predecessors_and_successors_are_reported():
    graph = linear()
    assert [e.target for e in graph.successors("a")] == ["b"]
    assert [e.source for e in graph.predecessors("c")] == ["b"]


# ------------------------------------------------------------------- output


def test_mermaid_renders_nodes_edges_and_labels():
    graph = Graph()
    graph.add_node("review", noop)
    graph.add_node("done", noop, terminal=True)
    graph.set_entry("review")
    graph.add_edge("review", "done", label="approve")
    graph.compile()
    diagram = graph.to_mermaid()
    assert "flowchart TD" in diagram
    assert 'done(["done"])' in diagram   # terminal nodes are drawn differently
    assert "review -->|approve| done" in diagram
    assert "START(( )) --> review" in diagram


def test_describe_summarises_the_graph():
    described = linear().compile().describe()
    assert described["entry"] == "a"
    assert [n["name"] for n in described["nodes"]] == ["a", "b", "c"]
    assert described["has_cycle"] is False
    assert "a --> b" in described["edges"]


def test_editing_a_graph_invalidates_its_compiled_flag():
    graph = linear().compile()
    assert graph.compiled
    graph.add_edge("c", "a")
    assert not graph.compiled


def test_a_node_can_request_the_any_join():
    graph = Graph()
    graph.add_node("a", noop)
    graph.add_node("b", noop, join=JOIN_ANY, terminal=True)
    graph.set_entry("a")
    graph.add_edge("a", "b")
    graph.compile()
    assert graph.nodes["b"].join == JOIN_ANY
