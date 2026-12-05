"""Graph definition and validation.

A graph is nodes plus conditional edges. Loops are allowed, because the useful
agent patterns are loops -- draft, critique, revise -- and a DAG cannot express
them. Loops are what makes :mod:`orchestrator.budget` load-bearing rather than
decorative.

Everything checkable is checked at :meth:`Graph.compile`, before a single node
runs: unknown edge targets, a missing entry point, unreachable nodes, and nodes
with no outgoing edge that were not declared terminal. Discovering a typo in an
edge target halfway through a paid run is avoidable, so it is avoided.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from orchestrator.errors import GraphError
from orchestrator.state import Blackboard
from orchestrator.types import NodeResult

if TYPE_CHECKING:
    # runner imports graph, so importing it for real would be circular.
    from orchestrator.runner import NodeContext

#: A node handler. Receives the live context, returns what it wants written.
Handler = (
    Callable[["NodeContext"], Awaitable[NodeResult]]
    | Callable[["NodeContext"], NodeResult]
)

#: An edge predicate. Pure, synchronous, and reads state only -- control flow
#: that performs I/O is a node, not an edge.
Condition = Callable[[Blackboard], bool]


class Join(str):
    """How a node with several inbound edges waits."""


JOIN_ALL = "all"    # wait for every predecessor scheduled this round
JOIN_ANY = "any"    # run as soon as one predecessor completes


@dataclass(slots=True)
class Node:
    name: str
    handler: Handler
    #: Scopes granted to this node's tool calls. The default is none: a node
    #: that needs to reach the network has to say so.
    scopes: frozenset[str] = frozenset()
    retries: int = 0
    timeout_s: float | None = None
    join: str = JOIN_ALL
    terminal: bool = False
    description: str = ""

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise GraphError("a node needs a non-empty name")
        if self.join not in (JOIN_ALL, JOIN_ANY):
            raise GraphError(
                f"node {self.name!r}: join must be {JOIN_ALL!r} or {JOIN_ANY!r}, "
                f"got {self.join!r}"
            )
        if self.retries < 0:
            raise GraphError(f"node {self.name!r}: retries cannot be negative")


@dataclass(slots=True)
class Edge:
    source: str
    target: str
    when: Condition | None = None
    label: str = ""

    def allows(self, state: Blackboard) -> bool:
        if self.when is None:
            return True
        return bool(self.when(state))

    def describe(self) -> str:
        arrow = f"--{self.label}-->" if self.label else "-->"
        return f"{self.source} {arrow} {self.target}"


class Graph:
    """Builder and validator. Execution lives in :mod:`orchestrator.runner`."""

    def __init__(self, name: str = "graph") -> None:
        self.name = name
        self.nodes: dict[str, Node] = {}
        self.edges: list[Edge] = []
        self.entry: str | None = None
        self._compiled = False

    # -------------------------------------------------------------- building

    def add_node(
        self,
        name: str,
        handler: Handler,
        *,
        scopes: set[str] | frozenset[str] = frozenset(),
        retries: int = 0,
        timeout_s: float | None = None,
        join: str = JOIN_ALL,
        terminal: bool = False,
        description: str = "",
    ) -> Graph:
        if name in self.nodes:
            raise GraphError(f"a node named {name!r} already exists")
        self.nodes[name] = Node(
            name=name,
            handler=handler,
            scopes=frozenset(scopes),
            retries=retries,
            timeout_s=timeout_s,
            join=join,
            terminal=terminal,
            description=description,
        )
        self._compiled = False
        return self

    def add_edge(
        self,
        source: str,
        target: str,
        *,
        when: Condition | None = None,
        label: str = "",
    ) -> Graph:
        self.edges.append(Edge(source=source, target=target, when=when, label=label))
        self._compiled = False
        return self

    def add_branch(
        self, source: str, routes: dict[str, Condition | None], *, default: str | None = None
    ) -> Graph:
        """Several conditional edges from one node, plus an optional fallback.

        The fallback matters: a conditional branch where no condition holds is
        a silently dead run, and it is the single most common way a graph gets
        stuck.
        """
        for target, condition in routes.items():
            self.add_edge(source, target, when=condition, label=target)
        if default is not None:
            unmet = [c for c in routes.values() if c is not None]

            def fallback(state: Blackboard, _conditions=tuple(unmet)) -> bool:
                return not any(c(state) for c in _conditions)

            self.add_edge(source, default, when=fallback, label="default")
        return self

    def set_entry(self, name: str) -> Graph:
        self.entry = name
        self._compiled = False
        return self

    # ------------------------------------------------------------- inspection

    def successors(self, name: str) -> list[Edge]:
        return [e for e in self.edges if e.source == name]

    def predecessors(self, name: str) -> list[Edge]:
        return [e for e in self.edges if e.target == name]

    def next_nodes(self, name: str, state: Blackboard) -> list[str]:
        """Targets whose edge condition holds. Sorted, so dispatch is stable."""
        return sorted({e.target for e in self.successors(name) if e.allows(state)})

    def has_cycle(self) -> bool:
        """Whether any cycle exists. Not an error -- loops are the point."""
        colour: dict[str, int] = {}

        def visit(node: str) -> bool:
            colour[node] = 1
            for edge in self.successors(node):
                shade = colour.get(edge.target, 0)
                if shade == 1:
                    return True
                if shade == 0 and visit(edge.target):
                    return True
            colour[node] = 2
            return False

        return any(colour.get(name, 0) == 0 and visit(name) for name in sorted(self.nodes))

    def reachable(self) -> set[str]:
        if self.entry is None:
            return set()
        seen = {self.entry}
        queue = deque([self.entry])
        while queue:
            current = queue.popleft()
            for edge in self.successors(current):
                if edge.target not in seen:
                    seen.add(edge.target)
                    queue.append(edge.target)
        return seen

    # ------------------------------------------------------------- validation

    def compile(self) -> Graph:
        """Validate. Raises :class:`GraphError` on anything checkable."""
        if not self.nodes:
            raise GraphError("the graph has no nodes")
        if self.entry is None:
            raise GraphError("no entry node: call set_entry()")
        if self.entry not in self.nodes:
            raise GraphError(
                f"entry node {self.entry!r} is not defined; "
                f"known nodes: {', '.join(sorted(self.nodes))}"
            )

        for edge in self.edges:
            if edge.source not in self.nodes:
                raise GraphError(f"edge {edge.describe()}: unknown source {edge.source!r}")
            if edge.target not in self.nodes:
                raise GraphError(f"edge {edge.describe()}: unknown target {edge.target!r}")

        unreachable = sorted(set(self.nodes) - self.reachable())
        if unreachable:
            raise GraphError(
                f"node(s) {unreachable} cannot be reached from entry {self.entry!r}"
            )

        # A node with no outgoing edge ends the run on that branch. Requiring
        # it to say so makes a forgotten edge a compile error rather than a run
        # that quietly stops early.
        for name, node in sorted(self.nodes.items()):
            if not self.successors(name) and not node.terminal:
                raise GraphError(
                    f"node {name!r} has no outgoing edge; mark it terminal=True "
                    f"if the run should finish there"
                )

        self._compiled = True
        return self

    @property
    def compiled(self) -> bool:
        return self._compiled

    # ------------------------------------------------------------------ views

    def to_mermaid(self) -> str:
        """Render as Mermaid. A graph you cannot see is a graph you cannot debug."""
        lines = ["flowchart TD"]
        for name, node in sorted(self.nodes.items()):
            shape = f'{name}(["{name}"])' if node.terminal else f'{name}["{name}"]'
            lines.append(f"    {shape}")
        if self.entry:
            lines.append(f"    START(( )) --> {self.entry}")
        for edge in self.edges:
            label = f"|{edge.label}|" if edge.label else ""
            lines.append(f"    {edge.source} -->{label} {edge.target}")
        return "\n".join(lines)

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "entry": self.entry,
            "nodes": [
                {
                    "name": n.name,
                    "scopes": sorted(n.scopes),
                    "retries": n.retries,
                    "timeout_s": n.timeout_s,
                    "join": n.join,
                    "terminal": n.terminal,
                    "description": n.description,
                }
                for n in sorted(self.nodes.values(), key=lambda n: n.name)
            ],
            "edges": [e.describe() for e in self.edges],
            "has_cycle": self.has_cycle(),
        }


__all__ = ["Condition", "Edge", "Graph", "Handler", "JOIN_ALL", "JOIN_ANY", "Node"]
