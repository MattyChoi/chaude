"""
LangGraph agent swarm.

    planner ──Send──▶ worker (researcher | coder | analyst) X N in parallel
                        │
                        ▼
                    synthesizer ◀──── revise ───┐
                        │                       │
                        ▼                       │
                    critic ──── not approved ───┘
                        │ approved / max revisions
                        ▼
                        END

All agents share one local Qwen behind llama-server. Parallel workers become
concurrent requests; with PARALLEL=1 they queue (visible in Grafana as
"requests deferred"), with PARALLEL>=2 they decode concurrently.
"""

from __future__ import annotations

import json
import operator
import re
from typing import Annotated, Any, Literal, NotRequired, TypedDict

from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import Runnable
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field, ValidationError

from agents.swarm.common import MAX_REVISIONS, MAX_TOOL_STEPS, MAX_WORKERS
from agents.swarm.llm import make_llm
from agents.swarm.metrics import REVISIONS, TOOL_CALLS, record_llm, track_node
from agents.swarm.tasks import CRITIC, PLANNER, SYNTH, WORKER, WORKER_TOOLS
from agents.swarm.tools import ALL_TOOLS

Role = Literal["researcher", "coder", "analyst"]


# ------------------------------------------------------------------- state
class Subtask(BaseModel):
    id: int
    role: Role
    instruction: str


class Plan(BaseModel):
    subtasks: list[Subtask] = Field(min_length=1)


class Verdict(BaseModel):
    approved: bool
    feedback: str = ""


class SwarmInput(TypedDict):
    task: str


class SwarmState(SwarmInput):
    # Required keys are always written by an upstream node before they are read.
    subtasks: list[dict[str, Any]]
    results: Annotated[list[dict[str, Any]], operator.add]  # workers append concurrently
    draft: str
    feedback: NotRequired[str]
    revisions: NotRequired[int]
    final: NotRequired[str]


class WorkerState(TypedDict):
    task: str
    subtask: dict[str, Any]


# ------------------------------------------------------------------ helpers
def _parse_json(text: str) -> dict[str, Any]:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    m = re.search(r"\{.*\}", text, flags=re.S)
    parsed: dict[str, Any] = json.loads(m.group(0) if m else text)
    return parsed


def _run_tool_loop(
    llm: Runnable[LanguageModelInput, AIMessage], messages: list[BaseMessage], node: str
) -> str:
    for _ in range(MAX_TOOL_STEPS):
        reply: AIMessage = llm.invoke(messages)
        record_llm(node, reply)
        messages.append(reply)
        if not reply.tool_calls:
            return str(reply.content)
        for tc in reply.tool_calls:
            tool = ALL_TOOLS.get(tc["name"])
            try:
                out = tool.invoke(tc["args"]) if tool else f"unknown tool {tc['name']}"
                TOOL_CALLS.labels(tc["name"], "ok" if tool else "unknown").inc()
            except Exception as e:  # tool errors go back to the model
                out = f"ERROR: {e}"
                TOOL_CALLS.labels(tc["name"], "error").inc()
            messages.append(ToolMessage(content=str(out), tool_call_id=tc["id"] or tc["name"]))
    return str(messages[-1].content) + "\n\n(stopped: tool step limit reached)"


# -------------------------------------------------------------------- nodes
def planner(state: SwarmState) -> dict[str, Any]:
    with track_node("planner"):
        llm = make_llm(temperature=0.3, max_tokens=1024, json_mode=True)
        reply = llm.invoke([SystemMessage(PLANNER), HumanMessage(state["task"])])
        record_llm("planner", reply)
        try:
            plan = Plan.model_validate(_parse_json(str(reply.content)))
            subtasks = [s.model_dump() for s in plan.subtasks[:MAX_WORKERS]]
        except (ValidationError, json.JSONDecodeError, ValueError):
            subtasks = [{"id": 1, "role": "researcher", "instruction": state["task"]}]
        return {"subtasks": subtasks, "revisions": 0, "results": []}


def fan_out(state: SwarmState) -> list[Send]:
    return [Send("worker", {"task": state["task"], "subtask": s}) for s in state["subtasks"]]


def worker(state: WorkerState) -> dict[str, Any]:
    sub = state["subtask"]
    role = sub["role"]
    with track_node(f"worker:{role}", worker=True):
        llm = make_llm(temperature=0.6, max_tokens=2048)
        tools = [ALL_TOOLS[n] for n in WORKER_TOOLS[role]]
        llm_with_tools = llm.bind_tools(tools)
        msgs: list[BaseMessage] = [
            SystemMessage(WORKER[role]),
            HumanMessage(
                f"Overall task: {state['task']}\n\n"
                f"Your subtask (#{sub['id']}): {sub['instruction']}"
            ),
        ]
        out = _run_tool_loop(llm_with_tools, msgs, f"worker:{role}")
        return {
            "results": [
                {"id": sub["id"], "role": role, "instruction": sub["instruction"], "output": out}
            ]
        }


def synthesizer(state: SwarmState) -> dict[str, Any]:
    with track_node("synthesizer"):
        llm = make_llm(temperature=0.4, max_tokens=4096)
        parts = "\n\n".join(
            f"### Subtask {r['id']} ({r['role']}): {r['instruction']}\n{r['output']}"
            for r in sorted(state["results"], key=lambda r: r["id"])
        )
        prompt = f"Original task:\n{state['task']}\n\nTeam results:\n{parts}"
        if feedback := state.get("feedback"):
            prompt += (
                f"\n\nPrevious draft:\n{state.get('draft', '')}"
                f"\n\nReviewer feedback to address:\n{feedback}"
            )
        reply = llm.invoke([SystemMessage(SYNTH), HumanMessage(prompt)])
        record_llm("synthesizer", reply)
        return {"draft": str(reply.content)}


def critic(state: SwarmState) -> dict[str, Any]:
    with track_node("critic"):
        llm = make_llm(temperature=0.1, max_tokens=512, json_mode=True)
        reply = llm.invoke(
            [
                SystemMessage(CRITIC),
                HumanMessage(f"Task:\n{state['task']}\n\nDraft:\n{state['draft']}"),
            ]
        )
        record_llm("critic", reply)
        try:
            v = Verdict.model_validate(_parse_json(str(reply.content)))
        except (ValidationError, json.JSONDecodeError, ValueError):
            v = Verdict(approved=True)
        revisions = state.get("revisions", 0)
        if v.approved or revisions >= MAX_REVISIONS:
            REVISIONS.observe(revisions)
            return {"final": state["draft"], "feedback": ""}
        return {"feedback": v.feedback, "revisions": revisions + 1}


def after_critic(state: SwarmState) -> str:
    return END if state.get("final") else "synthesizer"


# -------------------------------------------------------------------- graph
def build_graph() -> CompiledStateGraph[SwarmState, None, SwarmInput, SwarmState]:
    g = StateGraph(SwarmState, input_schema=SwarmInput)
    g.add_node("planner", planner)
    g.add_node("worker", worker)
    g.add_node("synthesizer", synthesizer)
    g.add_node("critic", critic)
    g.add_edge(START, "planner")
    g.add_conditional_edges("planner", fan_out, ["worker"])
    g.add_edge("worker", "synthesizer")
    g.add_edge("synthesizer", "critic")
    g.add_conditional_edges("critic", after_critic, ["synthesizer", END])
    return g.compile()
