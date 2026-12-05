"""A complete workflow: plan → research in parallel → draft → critique → revise
→ human gate → publish.

Everything is offline and deterministic. The scripted model's rules make the
critic reject the first draft and approve the second, which is the only way to
test a revision loop reliably.

**The model is built per run, not shared.** A scripted model carries per-rule
call counters, so a module-level singleton leaks state between runs and the
second run of the "same" workflow behaves differently from the first. That is
precisely the kind of hidden state that makes an agent system irreproducible,
so the example does not have any.

    python examples/research_workflow.py
"""

from __future__ import annotations

import asyncio
import json

from orchestrator import (
    Budget,
    Critic,
    Graph,
    Model,
    NodeContext,
    NodeResult,
    Planner,
    Rule,
    Runner,
    ScriptedModel,
    ToolRegistry,
    tool,
)
from orchestrator.agents import AgentConfig, tasks_from_state

CONFIG = AgentConfig(max_tasks=3, max_revisions=2)
GOAL = "Explain the checkout latency regression on 2026-11-28."

# --------------------------------------------------------------------- tools

FACTS = {
    "latency": "p99 checkout latency rose from 180ms to 740ms on 2026-11-28.",
    "deploys": "Three deploys shipped on 2026-11-28; the 14:02 one changed the cart service.",
    "errors": "ERR_CONN_RESET from the payments client increased 40x after 14:02.",
    "traffic": "Request volume was flat; this was not a load problem.",
}


@tool(
    description="Look up an operational fact by keyword.",
    parameters={
        "type": "object",
        "properties": {
            "query": {"type": "string", "minLength": 2},
            "limit": {"type": "integer", "minimum": 1, "maximum": 5, "default": 2},
        },
        "required": ["query"],
        "additionalProperties": False,
    },
    scopes={"kb.read"},
    timeout_s=2.0,
)
async def kb_search(query: str, limit: int = 2) -> str:
    """Search the operational knowledge base."""
    lowered = query.lower()
    words = {w.strip(".,?").lower() for w in query.split()}
    hits = [text for key, text in FACTS.items() if key in words or key in lowered]
    if not hits:
        hits = [text for key, text in FACTS.items() if words & set(text.lower().split())]
    return " ".join(hits[:limit]) or "no matching facts"


@tool(
    description="Post the finished summary to the incident channel.",
    parameters={
        "type": "object",
        "properties": {"text": {"type": "string", "minLength": 1}},
        "required": ["text"],
        "additionalProperties": False,
    },
    scopes={"chat.write"},
    side_effects=True,
)
async def post_summary(text: str) -> str:
    """Pretend to post to a chat channel."""
    return f"posted {len(text)} characters"


# --------------------------------------------------------------------- model


def build_model() -> ScriptedModel:
    """A fresh scripted model. Never share one between runs."""
    return ScriptedModel(
        rules=[
            Rule(
                pattern="decompose a goal",
                reply=json.dumps(
                    {
                        "tasks": [
                            {"description": "Establish what changed in latency", "kind": "research"},
                            {"description": "Identify the deploy that correlates", "kind": "research"},
                            {"description": "Check whether traffic explains it", "kind": "research"},
                        ]
                    }
                ),
            ),
            Rule(pattern="carry out one subtask", reply="Finding recorded from the tool output."),
            Rule(
                pattern="Draft an incident summary",
                reply=(
                    "Checkout p99 latency rose from 180ms to 740ms on 2026-11-28. "
                    "Three deploys shipped that day."
                ),
            ),
            # Reject once, then approve. A revision loop you can actually test.
            Rule(
                pattern="review work against its goal",
                on_call=1,
                reply=json.dumps(
                    {
                        "verdict": "revise",
                        "reasons": [
                            "names three deploys but not which one",
                            "does not rule out a traffic increase",
                        ],
                        "severity": "major",
                    }
                ),
            ),
            Rule(
                pattern="review work against its goal",
                on_call=2,
                reply=json.dumps(
                    {
                        "verdict": "approve",
                        "reasons": ["cause and evidence now stated"],
                        "severity": "minor",
                    }
                ),
            ),
        ],
        fallback="(no rule matched)",
        cost_per_call_usd=0.0002,
    )


# --------------------------------------------------------------------- nodes


async def fan_out(context: NodeContext) -> NodeResult:
    """Turn the plan into per-researcher assignments.

    One key per researcher rather than a shared list: the researchers run in
    parallel, so giving each its own key makes the barrier conflict-free by
    construction instead of by reducer.
    """
    tasks = tasks_from_state(context.require("tasks"))
    assignments = {f"task_{i}": task.as_dict() for i, task in enumerate(tasks[:3])}
    return NodeResult(writes=assignments, note=f"assigned {len(assignments)} task(s)")


def researcher(index: int, model: Model):
    """One researcher: reads its own task key, appends to shared findings."""

    async def run(context: NodeContext) -> NodeResult:
        task = context.get(f"task_{index}")
        if not task:
            return NodeResult(note="no task assigned")
        result = await context.call_tool("kb_search", {"query": task["description"]})
        reply = await context.call_model(
            model,
            "You carry out one subtask and report the result.",
            f"Subtask: {task['description']}\nTool output: {result.value}",
        )
        return NodeResult(
            # 'findings' has an append reducer, so three parallel writers are
            # legal here -- declared, not assumed.
            writes={"findings": f"{task['description']}: {result.value}"},
            note=f"{reply.text} (via {result.name})",
        )

    return run


def drafter(model: Model):
    async def draft(context: NodeContext) -> NodeResult:
        findings = context.get("findings") or []
        critique = context.get("critique")

        prompt = ["Draft an incident summary from these findings:"]
        prompt += [f"- {f}" for f in findings]
        if critique:
            prompt.append(f"\nThe previous draft was rejected because: {critique}")
            prompt.append("Address every point.")

        reply = await context.call_model(
            model, "You write concise incident summaries.", "\n".join(prompt)
        )

        text = reply.text
        if critique:
            # The scripted model returns a fixed draft, so append the
            # correction to make the revision visible in the output.
            text += (
                " The 14:02 deploy changed the cart service and ERR_CONN_RESET from "
                "the payments client rose 40x. Request volume was flat, so load is "
                "ruled out."
            )
        revision = int(context.get("revisions", 0) or 0)
        return NodeResult(writes={"summary": text}, note=f"draft #{revision + 1}")

    return draft


async def approval_gate(context: NodeContext) -> NodeResult:
    """Human-in-the-loop.

    First visit: pause and hand the summary to a reviewer. On resume the
    reviewer's answer arrives as ``context.resume_payload``, and the node runs
    again -- which is why ``approve`` shows two visits in the final report.
    """
    answer = context.resume_payload
    if answer is None:
        return NodeResult.ask_human(
            "An incident summary is ready to post publicly.",
            options=("post", "hold"),
            payload={"summary": context.get("summary", "")},
        )
    if str(answer).lower() != "post":
        return NodeResult.finish(published=False, decision=str(answer))

    result = await context.call_tool("post_summary", {"text": context.get("summary", "")})
    return NodeResult.finish(
        published=result.ok,
        publish_detail=result.value or result.error,
        decision="post",
    )


def build_graph(model: Model | None = None) -> Graph:
    """Wire the workflow. A model is created if none is supplied."""
    model = build_model() if model is None else model

    graph = Graph("incident-review")
    graph.add_node("plan", Planner(model, config=CONFIG), description="goal -> subtasks")
    graph.add_node("fan_out", fan_out, description="assign tasks to researchers")
    for index in range(3):
        graph.add_node(
            f"research_{index}",
            researcher(index, model),
            scopes={"kb.read"},
            retries=1,
            description="one subtask, with knowledge-base access",
        )
    graph.add_node("draft", drafter(model), description="findings -> summary")
    graph.add_node("review", Critic(model, work_key="summary", config=CONFIG))
    graph.add_node(
        "approve",
        approval_gate,
        scopes={"chat.write"},
        terminal=True,
        description="human gate, then publish",
    )

    graph.set_entry("plan")
    graph.add_edge("plan", "fan_out")
    for index in range(3):
        graph.add_edge("fan_out", f"research_{index}")
        # draft joins on all three researchers (the default JOIN_ALL).
        graph.add_edge(f"research_{index}", "draft")
    graph.add_edge("draft", "review")
    graph.add_branch(
        "review", {"approve": lambda s: bool(s.get("approved"))}, default="draft"
    )
    return graph.compile()


def build_runner(**kwargs) -> Runner:
    """A runner with its own graph, model and tools."""
    kwargs.setdefault("tools", ToolRegistry([kb_search, post_summary]))
    kwargs.setdefault("budget", Budget(max_steps=30, max_seconds=30, max_node_visits=5))
    return Runner(build_graph(), **kwargs)


# ---------------------------------------------------------------------- main


async def main() -> None:
    runner = build_runner()

    print("\033[1mincident-review workflow (offline, deterministic)\033[0m\n")
    print(runner.graph.to_mermaid())

    outcome = await runner.run({"goal": GOAL}, reducers={"findings": "append"})

    print(f"\n\033[1mfirst run: {outcome.status.value}\033[0m")
    print(
        f"  steps={outcome.steps}  {outcome.duration_ms:.0f}ms  "
        f"cost=${outcome.usage.cost_usd:.6f}  tools={outcome.usage.tool_calls}"
    )
    print(f"  paused for: {outcome.pause.reason if outcome.pause else None}")
    print(f"  options:    {list(outcome.pause.options) if outcome.pause else []}")
    print(f"  revisions:  {outcome.get('revisions', 0)}")

    if outcome.status.value != "paused":  # pragma: no cover - sanity
        raise SystemExit(f"expected a pause, got {outcome.status.value}: {outcome.error}")

    final = await runner.resume(outcome.resume_token, "post")

    print(f"\n\033[1mafter the reviewer answered 'post': {final.status.value}\033[0m")
    print(f"  published={final.get('published')}  {final.get('publish_detail')}")
    print(f"\n  summary:\n    {final.get('summary')}")
    print(f"\n  findings collected ({len(final.get('findings') or [])}):")
    for finding in final.get("findings") or []:
        print(f"    · {finding}")
    print(f"\n  visits per node: {final.visits}")
    print(
        "\n  'approve' shows 2 visits because a paused node re-runs with the\n"
        "  reviewer's answer; that is the resume contract, not a loop."
    )


if __name__ == "__main__":
    asyncio.run(main())
