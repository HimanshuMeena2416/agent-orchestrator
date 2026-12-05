# agent-orchestrator

A runtime for multi-agent LLM workflows whose central property is that **a
parallel run is reproducible**.

Agents here are node handlers. Control flow lives in a graph, effects live in
the runner, and that separation is what makes the rest possible: budgets that
actually bind, human-in-the-loop pauses that survive a process restart, typed
tools an agent cannot exceed its permissions with, and a trace you can read.

```bash
python -m pip install -e '.[dev]'
make run     # the full workflow, offline, no API key
make test    # 202 tests, 95% coverage
```

The runtime has **no dependencies**. Graph, scheduler, state, budgets, schema
validation, tools and tracing are all standard library.

---

## The design decision everything follows from

Execution proceeds in **barriers**, not as a free-for-all:

```
1. take the frontier                      {research_0, research_1, research_2}
2. drop nodes at their visit cap
3. run them all concurrently              ← genuinely parallel
4. wait for all of them                   ← the barrier
5. apply writes in sorted node order      ← deterministic
6. compute the next frontier from edges
```

Steps 4 and 5 are the whole point. Three agents really do run at once, but the
*observable* result does not depend on which finished first, because nothing is
written until all have finished and writes are then ordered by node name.

```python
# bravo finishes first, charlie second, alpha last.
# The recorded order is alphabetical, every time.
outcome.get("log") == ["alpha", "bravo", "charlie"]
```

The cost is that the slowest node in a barrier sets the step's latency. That is
the right trade: a multi-agent system whose output changes with scheduler
jitter cannot be tested, and cannot be debugged from a trace. A node that must
not block its peers belongs in its own step.

Two consequences come free:

- **Write conflicts are detected, not resolved by coin flip.** Two parallel
  nodes writing the same key raises `StateConflict` and names both writers,
  and the barrier is refused whole so state is never half-applied. When
  concurrent writes *are* intended, you declare a reducer — so the intent is
  in the code rather than in someone's head.
- **A pause is a return value, not a blocking call.** A node returns a
  `PauseRequest`; the runner checkpoints and returns. There is no `input()`
  anywhere, which is why this can be deployed.

---

## A workflow

```python
graph = Graph("incident-review")
graph.add_node("plan", Planner(model))
graph.add_node("fan_out", fan_out)
for i in range(3):
    graph.add_node(f"research_{i}", researcher(i, model), scopes={"kb.read"}, retries=1)
graph.add_node("draft", drafter(model))
graph.add_node("review", Critic(model, work_key="summary"))
graph.add_node("approve", approval_gate, scopes={"chat.write"}, terminal=True)

graph.set_entry("plan")
graph.add_edge("plan", "fan_out")
for i in range(3):
    graph.add_edge("fan_out", f"research_{i}")
    graph.add_edge(f"research_{i}", "draft")        # joins on all three
graph.add_edge("draft", "review")
graph.add_branch("review", {"approve": lambda s: s.get("approved")}, default="draft")
```

```python
runner = Runner(graph, tools=ToolRegistry([kb_search, post_summary]),
                budget=Budget(max_steps=30, max_seconds=30, max_node_visits=5))

outcome = await runner.run({"goal": GOAL}, reducers={"findings": "append"})
# status=paused  steps=10  cost=$0.0016  tools=3
# paused for: "An incident summary is ready to post publicly."

final = await runner.resume(outcome.resume_token, "post")
# status=completed  published=True
```

`make graph` prints it as Mermaid:

```mermaid
flowchart TD
    plan --> fan_out
    fan_out --> research_0
    fan_out --> research_1
    fan_out --> research_2
    research_0 --> draft
    research_1 --> draft
    research_2 --> draft
    draft --> review
    review -->|approve| approve
    review -->|default| draft
```

---

## The parts worth reading

**[`budget.py`](orchestrator/budget.py) — the characteristic failure is not a
crash, it is a loop that costs money.**
A planner that keeps replanning, a critic that never approves, a worker that
retries forever: none of these raise an exception, and all of them are
unbounded without this file. Four independent limits, because runs escape in
four different ways — steps, wall clock, tokens, cost — plus a **per-node
visit cap**, which is the cheapest possible cycle breaker and catches a
two-node ping-pong long before the global step limit would. Every limit is
checked *before* work is dispatched, because a budget enforced afterwards has
already been exceeded.

```python
outcome.status   # RunStatus.EXHAUSTED
outcome.error    # "every pending node hit its visit cap (4): ['spin']"
outcome.state    # partial work is kept, not discarded
```

**[`tools.py`](orchestrator/tools.py) — scopes, schemas, timeouts.**
A tool declares the capability it needs (`net.read`, `chat.write`); a node is
granted a set, and `context.call_tool` uses *the node's* scopes — a handler
cannot widen its own permissions. Arguments are validated against the same
schema the model was shown, because two sources of truth is how an agent ends
up confidently calling a parameter that no longer exists. And a tool marked
`side_effects=True` is **never retried on timeout**: a payment that timed out
may well have succeeded, and retrying it is worse than failing.

Validation errors are written to be handed back to a model, and all of them are
reported at once:

```
limit: 99 is above maximum 10
mode: 'vibes' is not one of ['fast', 'thorough']
(root): missing required property 'query'
```

**[`graph.py`](orchestrator/graph.py) — everything checkable is checked before
anything runs.**
`compile()` rejects unknown edge targets, a missing entry point, unreachable
nodes, and dead ends that did not declare themselves terminal. Discovering a
typo in an edge target halfway through a paid run is avoidable. Cycles are
*allowed* — the useful agent patterns are loops — which is exactly why the
budget module is load-bearing rather than decorative. `add_branch` takes a
`default`, because a conditional branch where no condition holds is the single
most common way a graph gets stuck.

**[`agents.py`](orchestrator/agents.py) — agents that cannot trap the run.**
The `Critic` **approves** when its own output cannot be parsed: a critic whose
reply is unreadable must not be able to hold the run in a revision loop
forever. The revision cap is enforced inside the agent as well as by the graph,
so it holds even if someone rewires the edges, and a forced approval records
the unresolved concerns rather than hiding them. The `Planner` falls back to
treating the goal as a single task when its reply is unusable — one unplanned
attempt beats none, and the critic still gets to judge the result.

**[`tracing.py`](orchestrator/tracing.py) — spans, not a log.**
When a run produces the wrong answer the question is never "what was the
output", it is "which agent decided that, from what, and what did it cost".

```
└─ incident-review [run] ⏸ waiting on a human  ·  0.8ms  1010tok  $0.001600
   ├─ plan [node]  ·  0.0ms  162tok  $0.000200
   │  └─ scripted [model]  ·  0.0ms  162tok  $0.000200
   ├─ fan_out [node]  ·  0.0ms
   ├─ research_0 [node]  ·  0.1ms  50tok  $0.000200
   │  ├─ kb_search [tool]  ·  0.0ms
   │  └─ scripted [model]  ·  0.0ms  50tok  $0.000200
   ├─ research_1 [node]  ·  0.0ms  71tok  $0.000200
   │  ├─ kb_search [tool]  ·  0.0ms
   │  └─ scripted [model]  ·  0.0ms  71tok  $0.000200
   ├─ research_2 [node]  ·  0.0ms  48tok  $0.000200
   │  ├─ kb_search [tool]  ·  0.0ms
   │  └─ scripted [model]  ·  0.0ms  48tok  $0.000200
   ├─ draft [node]  ·  0.0ms  137tok  $0.000200
   ├─ review [node]  ·  0.0ms  174tok  $0.000200
   ├─ draft [node]  ·  0.0ms  171tok  $0.000200   ← the revision
   └─ review [node]  ·  0.0ms  197tok  $0.000200
```

Usage is **not double counted** up the tree: a node span carries its own usage
*and* contains the model and tool spans carrying theirs, so only the spans
nobody else accounts for are summed. A paused run is marked as waiting on a
human rather than as an error — marking it failed makes every trace of a
working workflow look broken.

---

## Runs with no API key

`ScriptedModel` matches patterns against the prompt and returns a fixed reply,
deterministically — and `on_call=n` makes it return a *different* reply the
nth time a pattern is seen:

```python
Rule("review work", json.dumps({"verdict": "revise", ...}), on_call=1)
Rule("review work", json.dumps({"verdict": "approve", ...}), on_call=2)
```

That is what makes the behaviours worth testing testable at all. "A critic that
rejects once then approves" is a *sequence*; against a real model it is
unreproducible, scripted it is an ordinary test case. Set `OPENAI_API_KEY` and
swap in `OpenAIModel` — or point its `base_url` at anything OpenAI-shaped,
including the `llm-gateway` sibling project.

A scripted model carries per-rule counters, so the example builds a **fresh one
per run**. A shared one leaks state between runs and makes the second run of
the "same" workflow behave differently from the first — precisely the hidden
state that makes an agent system irreproducible.

---

## Human in the loop

```python
async def approval_gate(context):
    if context.resume_payload is None:
        return NodeResult.ask_human(
            "An incident summary is ready to post publicly.",
            options=("post", "hold"),
            payload={"summary": context.get("summary")},
        )
    if context.resume_payload != "post":
        return NodeResult.finish(published=False)
    result = await context.call_tool("post_summary", {"text": context.get("summary")})
    return NodeResult.finish(published=result.ok)
```

The checkpoint is JSON on disk and readable with `cat` — a pause is a
human-facing event, so a readable checkpoint is worth more than a compact one.
Budget consumption and visit counts are restored on resume, so **a run cannot
evade its limits by pausing**. State that is not JSON-serialisable is refused
with an explanation at the pause rather than failing obscurely:

```
cannot pause for human review: run state is not JSON-serialisable
(Object of type object is not JSON serializable). Keep non-serialisable
objects out of the blackboard.
```

`agent-orchestrator checkpoints .checkpoints` lists what is waiting on a human.

---

## Tests

```bash
make test     # 202 tests, offline, ~0.5s
make cover    # 95% line coverage
make lint
```

CI runs three jobs beyond the suite:

- **determinism** — the same workflow twice, asserting the state, step count,
  visits and per-step writes are identical. The README's central claim is a
  test, not a sentence.

  This job earned its place on the first push: it failed. Run state still
  contained `uuid4` task ids, so two identical runs differed — the guarantee
  was false in exactly the place it was advertised. Task ids are now derived
  from their content and position (`stable_id`), which also makes re-planning
  idempotent. The local test had been comparing a few keys rather than the
  whole state; it now compares everything, because a guarantee is only tested
  if the test is as strict as the guarantee.
- **no-dependencies** — installs with no extras and asserts nothing
  third-party is present, then runs a real workflow.
- the **example workflow** itself, which is part of the test suite rather than
  a sample left to rot.

---

## Not in scope

- **Single process.** State, checkpoints and budgets are per-run and in-memory
  (checkpoints optionally on disk). Distributing a run across workers would
  need the state barrier to become a transaction.
- **No streaming.** A node returns when it is done; partial output does not
  propagate.
- **No automatic tool-calling loop.** `Worker` calls the tools it was told to
  call. Letting a model drive an unbounded tool loop is the thing this
  repository is arguing against.
- **`has_cycle` is informational.** Cycles are legal; termination is the
  budget's job, not the graph's.
- **Checkpoints are not encrypted**, and run state often contains whatever the
  agents read. Treat `.checkpoints/` as sensitive.

## License

MIT — see [LICENSE](LICENSE).
