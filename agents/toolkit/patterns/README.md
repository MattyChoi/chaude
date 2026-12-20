# Adding a new swarm pattern

A **pattern** is one shape of agent swarm: a function that turns a `SwarmSpec` into a compiled
LangGraph graph. `team.py` (a planner, parallel workers, review, synthesizer, critic) is the first
one. A **swarm** is a spec that uses a pattern; many swarms can share one pattern.

| You want | You write |
| --- | --- |
| A new swarm with an existing shape | Only a spec (step 4) |
| A new shape of swarm | A pattern (steps 1–3), then a spec (step 4) |

## 1. Write the builder: `agents/toolkit/patterns/<name>.py`

The builder takes `(spec, checkpointer)` and returns a compiled graph. Read everything
swarm-specific (prompts, roles, tools, limits) from `spec`, never from module constants.
This minimal example gives the task to one agent with tools:

```python
"""The "solo" pattern: one agent with tools answers the task."""

from __future__ import annotations

from typing import Any, NotRequired, TypedDict

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from agents.toolkit.context import ctx_from
from agents.toolkit.llm import make_llm
from agents.toolkit.loop import run_tool_loop
from agents.toolkit.metrics import track_node
from agents.toolkit.spec import SwarmSpec


class SoloInput(TypedDict):
    task: str


class SoloState(SoloInput):
    final: NotRequired[str]


def build(
    spec: SwarmSpec, checkpointer: BaseCheckpointSaver[Any] | None = None
) -> CompiledStateGraph[SoloState, None, SoloInput, SoloState]:
    role = spec.fallback_role
    rs = spec.roles[role]

    def agent(state: SoloState, config: RunnableConfig) -> dict[str, Any]:
        with track_node(f"{spec.name}:agent"):
            ctx = ctx_from(config)
            ctx.log("phase", text="Working on it")  # shows up in the chat
            ws = {  # this worker's scratch: active tools, and which swarm it belongs to
                "active": spec.starting_tools(role),
                "depth": 0,
                "task": state["task"],
                "role": role,
                "swarm": spec.name,
            }
            cfg: RunnableConfig = {"configurable": {"run_id": ctx.run_id, "worker": ws}}
            msgs: list[BaseMessage] = [
                SystemMessage(rs.prompt + spec.common_rules),
                HumanMessage(state["task"]),
            ]
            llm = make_llm(temperature=rs.temperature, max_tokens=rs.max_tokens)
            node = f"{spec.name}:{role}"
            return {"final": run_tool_loop(llm, msgs, node, cfg, max_steps=spec.max_tool_steps)}

    g = StateGraph(SoloState, input_schema=SoloInput)
    g.add_node("agent", agent)
    g.add_edge(START, "agent")
    g.add_edge("agent", END)
    return g.compile(checkpointer=checkpointer)
```

**The rules a pattern must follow**, so the shared runtime can run it:

- **Input and output.** The server starts every run with `{"task": str}` and reads
  the answer from the state's `final` key. Accept that input and write `final`.
- **Pass `checkpointer` to `compile()`.** That is what lets a run resume after a restart. Keep
  state to plain JSON-like values (str, int, lists, dicts, LangChain messages) so it can be saved.
- **Find the run with `ctx_from(config)`.** Use it to log events (`plan`, `round`, `tool`,
  `delegate` and `phase` are shown in the chat) and to read todos.
- **Run tools through `run_tool_loop`.** The `cfg` it gets needs `run_id` and a `worker` dict with
  `active` and `swarm`. That gives every tool approvals, `ask_user`, `load_tools`, compaction and
  metrics for free.
- **Call `make_llm` through the module** (`make_llm(...)` inside the node, not a copy made at
  import time), so tests can replace it with `<pattern>.make_llm = fake`.
- **`delegate` only works in the `team` pattern** (it starts a team worker). Leave it out of the
  tools of swarms that use other patterns.

## 2. Register the pattern: `agents/toolkit/factory.py`

```python
from agents.toolkit.patterns import solo, team

PATTERNS: dict[str, Pattern] = {
    "team": team.build,
    "solo": solo.build,
}
```

## 3. Add spec fields if the pattern needs them: `agents/toolkit/spec.py`

Prompts go in `spec.prompts` by name, with no new field needed (the team pattern reads
`planner`, `review`, `synth` and `critic`). Add a field to `SwarmSpec` only for a new kind of
setting, give it a default so existing specs keep working, and check required prompts in your
`build()` (see the end of `team.build`).

## 4. Write a swarm that uses it: `agents/swarms/<swarm>/spec.py`

```python
from agents.toolkit.factory import register
from agents.toolkit.spec import RoleSpec, SwarmSpec

NOTES = register(
    SwarmSpec(
        name="notes",
        description="Keeps the user's todo list and remembers their preferences.",
        pattern="solo",
        roles={
            "assistant": RoleSpec(
                "You keep the user's todo list. Be brief.",
                ("todo_write", "todo_read", "remember", "recall"),
                temperature=0.3,
            )
        },
    )
)
```

Then import it in `agents/swarms/__init__.py`, next to `RESEARCH`, and add it to `__all__`.
`register()` checks the spec at startup: unknown pattern, unknown tools, no roles, a bad
`default_role` or a duplicate name all fail with a clear message. Tools come from the registry
(`agents/toolkit/tools/`); a swarm's own new tools go in its folder and are added to `REGISTRY`.

## 5. Test it with a scripted model

```python
import agents.toolkit.patterns.solo as solo
from agents.toolkit import context
from agents.toolkit.factory import build_swarm, get_swarm

solo.make_llm = FakeModel()  # bind_tools() and invoke() return scripted AIMessages
run = context.new_run("add buy milk to my list")
out = build_swarm(get_swarm("notes")).invoke({"task": run.task}, context.run_config(run))
assert out["final"] == "Added: buy milk"
```

Run state lives in Redis, so tests need one: `make test` starts a throwaway `redis:8` container
(`tests/conftest.py`). Put pattern checks in a `tests/<name>_check.py` script run by a
`tests/test_<name>.py` wrapper, like the existing ones. Then run `make lint`, `make types` and
`make test`.

## 6. Reach it from the server

Every registered swarm is served with no further code. The server compiles one graph per swarm
at startup (a broken spec stops it there), and each run stores its swarm's name, so resume
after a restart and `GET /runs/{id}` use the same swarm.

```bash
curl localhost:8200/swarms                                    # name, description, pattern, roles
curl -X POST localhost:8200/runs -H 'content-type: application/json' \
     -d '{"task": "add buy milk to my list", "swarm": "notes"}'
```

`"swarm"` defaults to `research`; an unknown name gets a 400 listing the available ones.
Schedules created inside a run fire in that run's swarm. Run metrics (`agent_runs_total`,
`agent_run_duration_seconds`) carry a `swarm` label. The chat front only uses `research` for now.

A swarm with short turns, such as a chat bot, should set `uses_gpu_slot=False` in its spec: it
then never queues behind a long team run that holds the GPU slot.
