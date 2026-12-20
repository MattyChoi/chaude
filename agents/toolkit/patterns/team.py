"""The "team" pattern: a lead plans, workers run in parallel, the lead reviews, writes, checks.

    planner ──Send──▶ worker (any role in the spec) x N in parallel
                        │   (each worker: tool loop with search/load of extra tools,
                        │    delegation to helpers, compaction of long conversations)
                        ▼
                    review ──── gaps found ──Send──▶ worker (follow-ups, next round)
                        │ enough / spec.max_rounds reached
                        ▼
                    synthesizer ◀──── revise ───┐
                        │                       │
                        ▼                       │
                    critic ──── not approved ───┘
                        │ approved / spec.max_revisions
                        ▼
                        END

All agents share one local Qwen behind llama-server. Parallel workers become concurrent
requests; with PARALLEL=1 they queue (visible in Grafana as "requests deferred"), with
PARALLEL>=2 they decode concurrently.
"""

from __future__ import annotations

import json
import operator
import re
from typing import Annotated, Any, NotRequired, TypedDict

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field, ValidationError

from agents.toolkit.context import ctx_from
from agents.toolkit.llm import make_llm
from agents.toolkit.loop import run_tool_loop
from agents.toolkit.metrics import REVISIONS, ROUNDS, record_llm, track_node
from agents.toolkit.spec import SwarmSpec
from agents.toolkit.tools.base import memory_snippet, skills_snippet


# ------------------------------------------------------------------- state
# Roles are plain strings here; each spec has its own set, checked in _check_roles.
class Subtask(BaseModel):
    id: int
    role: str
    instruction: str


class Plan(BaseModel):  # the planner's reply
    subtasks: list[Subtask] = Field(min_length=1)


class Verdict(BaseModel):  # the critic's reply
    approved: bool
    feedback: str = ""


class Review(BaseModel):  # the review's reply
    done: bool
    gaps: str = ""
    subtasks: list[Subtask] = Field(default_factory=list)


class SwarmInput(TypedDict):
    task: str


class SwarmState(SwarmInput):
    # Required keys are always written by an upstream node before they are read.
    subtasks: list[dict[str, Any]]
    results: Annotated[list[dict[str, Any]], operator.add]  # workers append concurrently
    draft: str
    round: NotRequired[int]  # worker round in progress (1 = the planner's round)
    followups: NotRequired[list[dict[str, Any]]]  # subtasks the review asked for
    feedback: NotRequired[str]
    revisions: NotRequired[int]
    final: NotRequired[str]


class WorkerState(TypedDict):
    task: str
    subtask: dict[str, Any]
    context: NotRequired[str]  # follow-up rounds: what the team found so far


# ------------------------------------------------------------------ helpers
def _parse_json(text: str) -> dict[str, Any]:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    m = re.search(r"\{.*\}", text, flags=re.S)
    parsed: dict[str, Any] = json.loads(m.group(0) if m else text)
    return parsed


def _check_roles(spec: SwarmSpec, subtasks: list[Subtask]) -> None:
    """A role the spec doesn't have makes the whole reply unreadable"""
    if bad := sorted({s.role for s in subtasks} - spec.roles.keys()):
        raise ValueError(f"unknown roles {bad}")


def worker_prompt(spec: SwarmSpec, role: str) -> str:
    prompt = spec.roles[role].prompt + spec.common_rules
    if skills := skills_snippet():
        prompt += f"\n\nSkills (call load_skill before doing one of these):\n{skills}"
    if memory := memory_snippet():
        prompt += f"\n\nThings remembered from earlier runs:\n{memory}"
    return prompt


def _results_text(results: list[dict[str, Any]]) -> str:
    """Context for the review node, and for follow-up workers."""
    return "\n\n".join(
        f"### Subtask {r['id']} ({r['role']}): {r['instruction']}\n{r['output']}"
        for r in sorted(results, key=lambda r: r["id"])
    )


def run_worker(
    role: str,
    instruction: str,
    task: str,
    run_id: str,
    depth: int = 0,
    context: str = "",
    swarm: str = "",
) -> str:
    """One worker's whole job: used by the worker node and by the delegate tool. `swarm`
    names the spec whose role this is (empty: the default swarm)."""
    from agents.toolkit.factory import DEFAULT_SWARM, get_swarm  # factory imports this module

    spec = get_swarm(swarm or DEFAULT_SWARM)
    rs = spec.roles[role]
    llm = make_llm(temperature=rs.temperature, max_tokens=rs.max_tokens)
    ws = {
        "active": spec.starting_tools(role, depth),
        "depth": depth,
        "task": task,
        "role": role,
        "swarm": spec.name,  # so delegate and other tools find this run's spec
    }
    cfg: RunnableConfig = {"configurable": {"run_id": run_id, "worker": ws}}
    msgs: list[BaseMessage] = [
        SystemMessage(worker_prompt(spec, role)),
        HumanMessage(
            f"Overall task: {task}\n\nYour subtask: {instruction}"
            + (f"\n\nWhat the team found so far:\n{context}" if context else "")
        ),
    ]
    return run_tool_loop(llm, msgs, f"worker:{role}", cfg, max_steps=spec.max_tool_steps)


# -------------------------------------------------------------------- graph
def build(
    spec: SwarmSpec, checkpointer: BaseCheckpointSaver[Any] | None = None
) -> CompiledStateGraph[SwarmState, None, SwarmInput, SwarmState]:
    """The team graph for one spec. The nodes below close over `spec`."""
    prompts = spec.prompts

    def planner(state: SwarmState, config: RunnableConfig) -> dict[str, Any]:
        with track_node("planner"):
            llm = make_llm(temperature=0.3, max_tokens=1024, json_mode=True)
            reply = llm.invoke([SystemMessage(prompts["planner"]), HumanMessage(state["task"])])
            record_llm("planner", reply)
            try:
                plan = Plan.model_validate(_parse_json(str(reply.content)))
                _check_roles(spec, plan.subtasks)
                subtasks = [s.model_dump() for s in plan.subtasks[: spec.max_workers]]
            except (ValidationError, json.JSONDecodeError, ValueError):
                role = spec.fallback_role
                subtasks = [{"id": 1, "role": role, "instruction": state["task"]}]
            ctx_from(config).log("plan", subtasks=subtasks)
            return {"subtasks": subtasks, "revisions": 0, "results": [], "round": 1}

    def worker(state: WorkerState, config: RunnableConfig) -> dict[str, Any]:
        sub = state["subtask"]
        role = sub["role"]
        with track_node(f"worker:{role}", worker=True):
            out = run_worker(
                role,
                sub["instruction"],
                state["task"],
                ctx_from(config).run_id,
                context=state.get("context", ""),
                swarm=spec.name,
            )
            return {
                "results": [
                    {
                        "id": sub["id"],
                        "role": role,
                        "instruction": sub["instruction"],
                        "output": out,
                    }
                ]
            }

    def review(state: SwarmState, config: RunnableConfig) -> dict[str, Any]:
        """After each round: are the results enough, or should another round fill the gaps?
        The lead-agent loop from Claude's Research feature, capped at spec.max_rounds."""
        with track_node("review"):
            rnd = state.get("round", 1)
            if rnd >= spec.max_rounds:
                ROUNDS.observe(rnd)
                return {"followups": []}
            llm = make_llm(temperature=0.2, max_tokens=1024, json_mode=True)
            reply = llm.invoke(
                [
                    SystemMessage(prompts["review"]),
                    HumanMessage(
                        f"Task:\n{state['task']}\n\nRound {rnd} of at most {spec.max_rounds}. "
                        f"Results so far:\n{_results_text(state['results'])[:24000]}"
                    ),
                ]
            )
            record_llm("review", reply)
            try:
                verdict = Review.model_validate(_parse_json(str(reply.content)))
                _check_roles(spec, verdict.subtasks)
            except (ValidationError, json.JSONDecodeError, ValueError):
                verdict = Review(done=True)  # unreadable review: don't loop on it
            if verdict.done or not verdict.subtasks:
                ROUNDS.observe(rnd)
                return {"followups": []}
            start = max((r["id"] for r in state["results"]), default=0) + 1
            follow = [
                {**s.model_dump(), "id": start + i}
                for i, s in enumerate(verdict.subtasks[: spec.max_workers])
            ]
            ctx_from(config).log("round", round=rnd + 1, gaps=verdict.gaps, subtasks=follow)
            return {"followups": follow, "subtasks": state["subtasks"] + follow, "round": rnd + 1}

    def synthesizer(state: SwarmState, config: RunnableConfig) -> dict[str, Any]:
        with track_node("synthesizer"):
            ctx_from(config).log("phase", text="Writing the answer")
            llm = make_llm(temperature=0.4, max_tokens=4096)
            prompt = f"Original task:\n{state['task']}\n\nTeam results:\n"
            prompt += _results_text(state["results"])
            open_items = [t["content"] for t in ctx_from(config).todos if t["status"] != "done"]
            if open_items:
                prompt += "\n\nTodo items the team did not finish (mention them):\n- "
                prompt += "\n- ".join(open_items)
            if feedback := state.get("feedback"):
                prompt += (
                    f"\n\nPrevious draft:\n{state.get('draft', '')}"
                    f"\n\nReviewer feedback to address:\n{feedback}"
                )
            reply = llm.invoke([SystemMessage(prompts["synth"]), HumanMessage(prompt)])
            record_llm("synthesizer", reply)
            return {"draft": str(reply.content)}

    def critic(state: SwarmState, config: RunnableConfig) -> dict[str, Any]:
        with track_node("critic"):
            ctx_from(config).log("phase", text="Checking the draft")
            llm = make_llm(temperature=0.1, max_tokens=512, json_mode=True)
            reply = llm.invoke(
                [
                    SystemMessage(prompts["critic"]),
                    HumanMessage(f"Task:\n{state['task']}\n\nDraft:\n{state['draft']}"),
                ]
            )
            record_llm("critic", reply)
            try:
                v = Verdict.model_validate(_parse_json(str(reply.content)))
            except (ValidationError, json.JSONDecodeError, ValueError):
                v = Verdict(approved=True)
            revisions = state.get("revisions", 0)
            if v.approved or revisions >= spec.max_revisions:
                REVISIONS.observe(revisions)
                return {"final": state["draft"], "feedback": ""}
            return {"feedback": v.feedback, "revisions": revisions + 1}

    def fan_out(state: SwarmState) -> list[Send]:
        return [Send("worker", {"task": state["task"], "subtask": s}) for s in state["subtasks"]]

    def after_review(state: SwarmState) -> list[Send] | str:
        follow = state.get("followups") or []
        if not follow:
            return "synthesizer"
        found = _results_text(state["results"])[:6000]
        return [
            Send("worker", {"task": state["task"], "subtask": s, "context": found}) for s in follow
        ]

    def after_critic(state: SwarmState) -> str:
        return END if state.get("final") else "synthesizer"

    missing = {"planner", "review", "synth", "critic"} - prompts.keys()
    if missing:
        raise ValueError(f"swarm {spec.name}: the team pattern needs prompts {sorted(missing)}")

    g = StateGraph(SwarmState, input_schema=SwarmInput)
    g.add_node("planner", planner)
    g.add_node("worker", worker)
    g.add_node("review", review)
    g.add_node("synthesizer", synthesizer)
    g.add_node("critic", critic)

    g.add_edge(START, "planner")
    g.add_conditional_edges("planner", fan_out, ["worker"])
    g.add_edge("worker", "review")
    g.add_conditional_edges("review", after_review, ["worker", "synthesizer"])
    g.add_edge("synthesizer", "critic")
    g.add_conditional_edges("critic", after_critic, ["synthesizer", END])
    return g.compile(checkpointer=checkpointer)
