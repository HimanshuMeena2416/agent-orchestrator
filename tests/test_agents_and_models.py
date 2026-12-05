from __future__ import annotations

import json

import pytest

from orchestrator.agents import (
    AgentConfig,
    Critic,
    Planner,
    Router,
    Worker,
    render,
    tasks_from_state,
)
from orchestrator.graph import Graph
from orchestrator.models import Rule, ScriptedModel, SequenceModel, parse_json
from orchestrator.runner import Runner
from orchestrator.tools import ToolRegistry, tool
from orchestrator.types import NodeResult, RunStatus

# ------------------------------------------------------------------- models


def test_scripted_rules_match_on_prompt_substrings():
    model = ScriptedModel([Rule("decompose", "A"), Rule("review", "B")], fallback="?")
    assert_reply(model, "please decompose this", "A")
    assert_reply(model, "please review this", "B")
    assert_reply(model, "something else", "?")


def assert_reply(model, prompt, expected):
    import asyncio

    reply = asyncio.run(model.complete("sys", prompt))
    assert reply.text == expected


async def test_on_call_lets_a_sequence_be_scripted():
    """A critic that rejects twice then approves is a sequence; against a real
    model it is unreproducible, scripted it is an ordinary test."""
    model = ScriptedModel(
        [
            Rule("review", "revise", on_call=1),
            Rule("review", "revise", on_call=2),
            Rule("review", "approve", on_call=3),
        ]
    )
    replies = [(await model.complete("s", "review it")).text for _ in range(3)]
    assert replies == ["revise", "revise", "approve"]


async def test_a_regex_rule_is_supported():
    model = ScriptedModel([Rule(r"step \d+", "matched", regex=True)], fallback="no")
    assert (await model.complete("s", "do step 7 now")).text == "matched"


async def test_usage_is_reported_for_every_call():
    model = ScriptedModel([Rule("x", "yyyy")], cost_per_call_usd=0.001)
    reply = await model.complete("system", "x")
    assert reply.usage.model_calls == 1
    assert reply.usage.prompt_tokens > 0
    assert reply.usage.cost_usd == pytest.approx(0.001)


async def test_prompts_are_recorded_for_assertions():
    model = ScriptedModel([])
    await model.complete("the system prompt", "the user prompt")
    assert model.calls == [("the system prompt", "the user prompt")]
    assert model.call_count == 1


async def test_the_sequence_model_ignores_the_prompt():
    model = SequenceModel(["one", "two"])
    assert (await model.complete("s", "anything")).text == "one"
    assert (await model.complete("s", "anything")).text == "two"
    assert (await model.complete("s", "anything")).text == ""


@pytest.mark.parametrize(
    "text",
    [
        '{"verdict": "approve"}',
        '```json\n{"verdict": "approve"}\n```',
        '```\n{"verdict": "approve"}\n```',
        'Sure! Here you go:\n{"verdict": "approve"}\nHope that helps.',
    ],
)
def test_json_is_extracted_from_what_models_actually_emit(text):
    assert parse_json(text) == {"verdict": "approve"}


def test_unparseable_json_returns_the_default():
    assert parse_json("not json at all", default={"fallback": True}) == {"fallback": True}
    assert parse_json("", default=None) is None


# ------------------------------------------------------------------ prompts


def test_render_substitutes_without_touching_json_braces():
    """str.format on these prompts raises a KeyError whose message is a JSON
    key -- at runtime, inside an agent."""
    template = 'Reply with {"verdict": "approve"} and at most <<max>> items.'
    assert render(template, max=3) == (
        'Reply with {"verdict": "approve"} and at most 3 items.'
    )


# ------------------------------------------------------------------ planner


def planner_graph(model, config=None) -> Graph:
    graph = Graph("plan-only")
    graph.add_node("plan", Planner(model, config=config or AgentConfig()), terminal=True)
    graph.set_entry("plan")
    return graph


async def test_the_planner_produces_tasks():
    model = ScriptedModel(
        [
            Rule(
                "decompose",
                json.dumps({"tasks": [{"description": "one"}, {"description": "two"}]}),
            )
        ]
    )
    outcome = await Runner(planner_graph(model)).run({"goal": "do the thing"})
    assert outcome.ok
    tasks = outcome.get("tasks")
    assert [t["description"] for t in tasks] == ["one", "two"]


async def test_the_planner_respects_its_task_cap():
    many = {"tasks": [{"description": f"t{i}"} for i in range(20)]}
    model = ScriptedModel([Rule("decompose", json.dumps(many))])
    outcome = await Runner(planner_graph(model, AgentConfig(max_tasks=3))).run(
        {"goal": "g"}
    )
    assert len(outcome.get("tasks")) == 3


async def test_a_bare_list_of_strings_is_accepted():
    model = ScriptedModel([Rule("decompose", json.dumps(["alpha", "beta"]))])
    outcome = await Runner(planner_graph(model)).run({"goal": "g"})
    assert [t["description"] for t in outcome.get("tasks")] == ["alpha", "beta"]


async def test_an_unusable_plan_falls_back_to_the_goal_as_one_task():
    """One unplanned attempt beats failing the run outright."""
    model = ScriptedModel([Rule("decompose", "I'm afraid I can't do that")])
    outcome = await Runner(planner_graph(model)).run({"goal": "fix the bug"})
    assert outcome.ok
    tasks = outcome.get("tasks")
    assert len(tasks) == 1
    assert tasks[0]["description"] == "fix the bug"
    assert "unusable" in outcome.history[-1].note


async def test_entries_without_a_description_are_dropped():
    model = ScriptedModel(
        [Rule("decompose", json.dumps({"tasks": [{"kind": "x"}, {"description": "keep"}]}))]
    )
    outcome = await Runner(planner_graph(model)).run({"goal": "g"})
    assert [t["description"] for t in outcome.get("tasks")] == ["keep"]


def test_tasks_rehydrate_from_state():
    tasks = tasks_from_state([{"description": "a", "kind": "research"}, {"nope": 1}])
    assert len(tasks) == 1
    assert tasks[0].kind == "research"


# ------------------------------------------------------------------- worker


@tool(description="Look something up.", scopes={"kb.read"})
async def lookup(query: str) -> str:
    return f"facts about {query}"


@tool(description="Always fails.", scopes={"kb.read"})
async def broken(query: str) -> str:
    raise RuntimeError("index down")


async def test_the_worker_uses_tools_and_reports_a_result():
    model = ScriptedModel([Rule("carry out", "done, using the facts")])
    graph = Graph("work")
    graph.add_node(
        "work",
        Worker(model, tool_names=("lookup",)),
        scopes={"kb.read"},
        terminal=True,
    )
    graph.set_entry("work")

    outcome = await Runner(graph, tools=ToolRegistry([lookup, broken])).run(
        {"task": {"description": "latency"}}
    )
    assert outcome.get("result") == "done, using the facts"
    assert outcome.usage.tool_calls == 1
    assert "1 tool result" in outcome.history[-1].note


async def test_a_failed_tool_is_reported_to_the_model_not_hidden():
    """An agent that does not know a lookup failed answers as if it worked."""
    model = ScriptedModel([Rule("carry out", "ok")])
    graph = Graph("work")
    graph.add_node(
        "work", Worker(model, tool_names=("broken",)), scopes={"kb.read"}, terminal=True
    )
    graph.set_entry("work")

    await Runner(graph, tools=ToolRegistry([lookup, broken])).run(
        {"task": {"description": "x"}}
    )
    _, user = model.calls[-1]
    assert "FAILED" in user


async def test_critique_feedback_reaches_the_worker_on_a_revision():
    model = ScriptedModel([Rule("carry out", "revised")])
    graph = Graph("work")
    graph.add_node("work", Worker(model), terminal=True)
    graph.set_entry("work")

    await Runner(graph).run({"task": {"description": "x"}, "critique": "add the cause"})
    _, user = model.calls[-1]
    assert "add the cause" in user


# ------------------------------------------------------------------- critic


def critic_graph(model, config=None) -> Graph:
    graph = Graph("review")
    graph.add_node(
        "review", Critic(model, config=config or AgentConfig()), terminal=True
    )
    graph.set_entry("review")
    return graph


async def test_an_approval_is_recorded():
    model = ScriptedModel(
        [Rule("review", json.dumps({"verdict": "approve", "reasons": ["good"]}))]
    )
    outcome = await Runner(critic_graph(model)).run({"goal": "g", "result": "work"})
    assert outcome.get("approved") is True
    assert "good" in outcome.get("critique")


async def test_a_revision_request_increments_the_counter():
    model = ScriptedModel(
        [Rule("review", json.dumps({"verdict": "revise", "reasons": ["thin"]}))]
    )
    outcome = await Runner(critic_graph(model)).run({"goal": "g", "result": "work"})
    assert outcome.get("approved") is False
    assert outcome.get("revisions") == 1


async def test_the_revision_cap_forces_an_approval_and_records_the_concerns():
    """A critic that never approves is otherwise an unbounded bill."""
    model = ScriptedModel(
        [Rule("review", json.dumps({"verdict": "revise", "reasons": ["still thin"]}))]
    )
    outcome = await Runner(critic_graph(model, AgentConfig(max_revisions=2))).run(
        {"goal": "g", "result": "work", "revisions": 2}
    )
    assert outcome.get("approved") is True
    assert outcome.get("forced_approval") is True
    assert "still thin" in outcome.get("critique")
    assert "revision cap" in outcome.history[-1].note


async def test_an_unparseable_verdict_approves_rather_than_trapping_the_run():
    model = ScriptedModel([Rule("review", "I have thoughts but no JSON")])
    outcome = await Runner(critic_graph(model)).run({"goal": "g", "result": "work"})
    assert outcome.get("approved") is True
    assert "could not be parsed" in outcome.get("critique")


async def test_an_invalid_verdict_value_also_approves():
    model = ScriptedModel([Rule("review", json.dumps({"verdict": "maybe"}))])
    outcome = await Runner(critic_graph(model)).run({"goal": "g", "result": "work"})
    assert outcome.get("approved") is True


async def test_empty_work_is_not_sent_to_the_model():
    model = ScriptedModel([Rule("review", json.dumps({"verdict": "approve"}))])
    outcome = await Runner(critic_graph(model)).run({"goal": "g", "result": "   "})
    assert outcome.get("approved") is False
    assert model.call_count == 0


# ------------------------------------------------------------------- router


async def test_a_router_records_its_decision_in_the_trace():
    graph = Graph("route")
    graph.add_node(
        "decide",
        Router(lambda ctx: "left" if ctx.get("flag") else "right"),
        terminal=True,
    )
    graph.set_entry("decide")
    outcome = await Runner(graph).run({"flag": True})
    assert outcome.get("route") == "left"
    assert outcome.history[-1].note == "route=left"


# --------------------------------------------------------- the full pattern


async def test_plan_work_review_revise_terminates_and_is_reproducible():
    model = ScriptedModel(
        [
            Rule("decompose", json.dumps({"tasks": [{"description": "investigate"}]})),
            Rule("carry out", "a draft"),
            Rule("review", json.dumps({"verdict": "revise", "reasons": ["thin"]}), on_call=1),
            Rule("review", json.dumps({"verdict": "approve", "reasons": ["ok"]}), on_call=2),
        ]
    )

    graph = Graph("loop")
    graph.add_node("plan", Planner(model))
    graph.add_node("work", Worker(model, output_key="result"))
    graph.add_node("review", Critic(model, work_key="result"))
    graph.add_node("done", lambda ctx: NodeResult(writes={"finished": True}), terminal=True)
    graph.set_entry("plan")
    graph.add_edge("plan", "work")
    graph.add_edge("work", "review")
    graph.add_branch("review", {"done": lambda s: bool(s.get("approved"))}, default="work")

    outcome = await Runner(graph).run({"goal": "explain the outage"})
    assert outcome.status is RunStatus.COMPLETED
    assert outcome.get("finished") is True
    assert outcome.get("revisions") == 1
    assert outcome.visits["work"] == 2


def test_task_ids_are_content_derived_not_random():
    """Regression: a uuid here put randomness into run state, making two
    identical runs produce different state."""
    from orchestrator.types import Task

    a = Task.create("investigate the outage", kind="research")
    b = Task.create("investigate the outage", kind="research")
    assert a.task_id == b.task_id
    assert a.task_id.startswith("task_")


def test_position_keeps_duplicate_descriptions_distinct():
    from orchestrator.types import Task

    first = Task.create("same text", index=0)
    second = Task.create("same text", index=1)
    assert first.task_id != second.task_id


def test_a_different_kind_gives_a_different_id():
    from orchestrator.types import Task

    assert Task.create("x", kind="research").task_id != Task.create("x", kind="write").task_id


def test_a_task_round_trips_with_its_id_intact():
    from orchestrator.types import Task

    original = Task.create("do the thing", index=2, kind="write")
    assert Task.from_dict(original.as_dict()).task_id == original.task_id


def test_rehydrating_a_task_without_an_id_derives_one_deterministically():
    from orchestrator.types import Task

    a = Task.from_dict({"description": "no id here", "kind": "research"})
    b = Task.from_dict({"description": "no id here", "kind": "research"})
    assert a.task_id == b.task_id
