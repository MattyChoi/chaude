"""
LangGraph agent swarm.

    planner ──Send──▶ worker (researcher | coder | analyst) X N in parallel
                        │   (each worker: tool loop with search/load of extra tools,
                        │    delegation to helpers, compaction of long conversations)
                        ▼
                    review ──── gaps found ──Send──▶ worker (follow-ups, next round)
                        │ enough / AGENT_MAX_ROUNDS reached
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

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field, ValidationError

from agents.swarm.common import MAX_REVISIONS, MAX_ROUNDS, MAX_TOOL_STEPS, MAX_WORKERS
from agents.swarm.compaction import compact
from agents.swarm.context import ctx_from, worker_state
from agents.swarm.llm import make_llm
from agents.swarm.metrics import REVISIONS, ROUNDS, TOOL_CALLS, record_llm, track_node
from agents.swarm.tasks import COMMON_RULES, CRITIC, PLANNER, REVIEW, SYNTH, WORKER
from agents.swarm.tools.base import IMAGE_MARKER, memory_snippet, skills_snippet
from agents.swarm.tools.registry import REGISTRY, starting_tools

Role = Literal["researcher", "coder", "analyst"]


# ------------------------------------------------------------------- state
# For the worker node
class Subtask(BaseModel):
    id: int
    role: Role
    instruction: str


# for the planner node
class Plan(BaseModel):
    subtasks: list[Subtask] = Field(min_length=1)


# for the critic node
class Verdict(BaseModel):
    approved: bool
    feedback: str = ""


# for the review node
class Review(BaseModel):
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


def worker_prompt(role: str) -> str:
    prompt = WORKER[role] + COMMON_RULES
    if skills := skills_snippet():
        prompt += f"\n\nSkills (call load_skill before doing one of these):\n{skills}"
    if memory := memory_snippet():
        prompt += f"\n\nThings remembered from earlier runs:\n{memory}"
    return prompt


def _summarize(msgs: list[BaseMessage]) -> str:
    reply = make_llm(temperature=0.2, max_tokens=800).invoke(msgs)
    return str(reply.content)


def _run_tool_loop(
    base_llm: BaseChatModel, messages: list[BaseMessage], node: str, cfg: RunnableConfig
) -> str:
    """Call the model, run the tools it asks for, repeat. cfg carries the run id and this
    worker's scratch dict; load_tools adds names to its active list and we re-bind the model."""
    ws = worker_state(cfg)
    ctx = ctx_from(cfg)
    bound: list[str] | None = None
    llm = None
    for _ in range(MAX_TOOL_STEPS):
        # attach necessary tools to llm
        if llm is None or bound != ws["active"]:  # first step, or load_tools enabled more
            bound = list(ws["active"])
            llm = base_llm.bind_tools([REGISTRY[n] for n in bound if n in REGISTRY])

        # compact the messages if too long
        messages[:] = compact(messages, _summarize)

        # get reply
        reply = llm.invoke(messages)
        assert isinstance(reply, AIMessage)
        record_llm(node, reply)
        messages.append(reply)
        if not reply.tool_calls:
            return str(reply.content)

        # If reply.tool_calls, run each tool and add the results to the messages
        images: list[tuple[str, str]] = []
        for tc in reply.tool_calls:
            tool_name = tc["name"]
            tool = REGISTRY.get(tool_name) if tool_name in ws["active"] else None
            try:
                if tool is None:
                    out, status = (
                        f"tool {tool_name} is not enabled; use search_tools and load_tools",
                        "unknown",
                    )
                else:
                    out, status = str(tool.invoke(tc["args"], config=cfg)), "ok"
            except Exception as e:  # tool errors go back to the model so it can fix its call
                out, status = f"ERROR: {e}", "error"
            TOOL_CALLS.labels(tool_name, status).inc()
            ctx.log("tool", node=node, tool=tool_name, status=status)
            if out.startswith(IMAGE_MARKER):
                label = f"Image {len(images) + 1} ({tool_name} {tc['args'].get('path', '')})"
                images.append((label, out.removeprefix(IMAGE_MARKER)))
                out = f"{label} loaded; it is attached after this turn's tool results."
            messages.append(ToolMessage(content=out, tool_call_id=tc["id"] or tool_name))
        for label, url in images:  # OpenAI-style image input; needs a vision model + mmproj
            messages.append(
                HumanMessage(
                    content=[
                        {"type": "text", "text": f"{label}:"},
                        {"type": "image_url", "image_url": {"url": url}},
                    ]
                )
            )
    return str(messages[-1].content) + "\n\n(stopped: tool step limit reached)"


def _results_text(results: list[dict[str, Any]]) -> str:
    """Used for giving context for the review node, and back to the worker nodes if
    follow up is needed."""
    return "\n\n".join(
        f"### Subtask {r['id']} ({r['role']}): {r['instruction']}\n{r['output']}"
        for r in sorted(results, key=lambda r: r["id"])
    )


def run_worker(
    role: str, instruction: str, task: str, run_id: str, depth: int = 0, context: str = ""
) -> str:
    """One worker's whole job: used by the worker node and by the delegate tool."""
    llm = make_llm(temperature=0.6, max_tokens=2048)
    ws = {"active": starting_tools(role, depth), "depth": depth, "task": task, "role": role}
    cfg: RunnableConfig = {"configurable": {"run_id": run_id, "worker": ws}}
    msgs: list[BaseMessage] = [
        SystemMessage(worker_prompt(role)),
        HumanMessage(
            f"Overall task: {task}\n\nYour subtask: {instruction}"
            + (f"\n\nWhat the team found so far:\n{context}" if context else "")
        ),
    ]
    return _run_tool_loop(llm, msgs, f"worker:{role}", cfg)


# -------------------------------------------------------------------- nodes
def planner(state: SwarmState, config: RunnableConfig) -> dict[str, Any]:
    with track_node("planner"):
        llm = make_llm(temperature=0.3, max_tokens=1024, json_mode=True)
        reply = llm.invoke([SystemMessage(PLANNER), HumanMessage(state["task"])])
        record_llm("planner", reply)
        try:
            plan = Plan.model_validate(_parse_json(str(reply.content)))
            subtasks = [s.model_dump() for s in plan.subtasks[:MAX_WORKERS]]
        except (ValidationError, json.JSONDecodeError, ValueError):
            subtasks = [{"id": 1, "role": "researcher", "instruction": state["task"]}]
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
        )
        return {
            "results": [
                {"id": sub["id"], "role": role, "instruction": sub["instruction"], "output": out}
            ]
        }


def review(state: SwarmState, config: RunnableConfig) -> dict[str, Any]:
    """After each round: are the results enough, or should another round fill the gaps?
    This is the lead-agent loop from Claude's Research feature, capped at MAX_ROUNDS."""
    with track_node("review"):
        rnd = state.get("round", 1)
        if rnd >= MAX_ROUNDS:
            ROUNDS.observe(rnd)
            return {"followups": []}
        llm = make_llm(temperature=0.2, max_tokens=1024, json_mode=True)
        reply = llm.invoke(
            [
                SystemMessage(REVIEW),
                HumanMessage(
                    f"Task:\n{state['task']}\n\nRound {rnd} of at most {MAX_ROUNDS}. "
                    f"Results so far:\n{_results_text(state['results'])[:24000]}"
                ),
            ]
        )
        record_llm("review", reply)
        try:
            verdict = Review.model_validate(_parse_json(str(reply.content)))
        except (ValidationError, json.JSONDecodeError, ValueError):
            verdict = Review(done=True)  # unreadable review: don't loop on it
        if verdict.done or not verdict.subtasks:
            ROUNDS.observe(rnd)
            return {"followups": []}
        start = max((r["id"] for r in state["results"]), default=0) + 1
        follow = [
            {**s.model_dump(), "id": start + i}
            for i, s in enumerate(verdict.subtasks[:MAX_WORKERS])
        ]
        ctx_from(config).log("round", round=rnd + 1, gaps=verdict.gaps, subtasks=follow)
        return {"followups": follow, "subtasks": state["subtasks"] + follow, "round": rnd + 1}


def synthesizer(state: SwarmState, config: RunnableConfig) -> dict[str, Any]:
    with track_node("synthesizer"):
        ctx_from(config).log("phase", text="Writing the answer")
        llm = make_llm(temperature=0.4, max_tokens=4096)
        parts = "\n\n".join(
            f"### Subtask {r['id']} ({r['role']}): {r['instruction']}\n{r['output']}"
            for r in sorted(state["results"], key=lambda r: r["id"])
        )
        prompt = f"Original task:\n{state['task']}\n\nTeam results:\n{parts}"
        open_items = [t["content"] for t in ctx_from(config).todos if t["status"] != "done"]
        if open_items:
            prompt += "\n\nTodo items the team did not finish (mention them):\n- "
            prompt += "\n- ".join(open_items)
        if feedback := state.get("feedback"):
            prompt += (
                f"\n\nPrevious draft:\n{state.get('draft', '')}"
                f"\n\nReviewer feedback to address:\n{feedback}"
            )
        reply = llm.invoke([SystemMessage(SYNTH), HumanMessage(prompt)])
        record_llm("synthesizer", reply)
        return {"draft": str(reply.content)}


def critic(state: SwarmState, config: RunnableConfig) -> dict[str, Any]:
    with track_node("critic"):
        ctx_from(config).log("phase", text="Checking the draft")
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


def fan_out(state: SwarmState) -> list[Send]:
    return [Send("worker", {"task": state["task"], "subtask": s}) for s in state["subtasks"]]


def after_review(state: SwarmState) -> list[Send] | str:
    follow = state.get("followups") or []
    if not follow:
        return "synthesizer"
    found = _results_text(state["results"])[:6000]
    return [Send("worker", {"task": state["task"], "subtask": s, "context": found}) for s in follow]


def after_critic(state: SwarmState) -> str:
    return END if state.get("final") else "synthesizer"


# -------------------------------------------------------------------- graph
def build_graph(
    checkpointer: BaseCheckpointSaver[Any] | None = None,
) -> CompiledStateGraph[SwarmState, None, SwarmInput, SwarmState]:
    """The swarm graph. With a checkpointer, state is saved after every node under the
    run's thread_id, and invoke(None, config) resumes a run from its last save."""
    g = StateGraph(SwarmState, input_schema=SwarmInput)

    # Add nodes for each role
    g.add_node("planner", planner)
    g.add_node("worker", worker)
    g.add_node("review", review)
    g.add_node("synthesizer", synthesizer)
    g.add_node("critic", critic)

    # Add edges of the flow through each node
    g.add_edge(START, "planner")
    g.add_conditional_edges("planner", fan_out, ["worker"])
    g.add_edge("worker", "review")
    g.add_conditional_edges("review", after_review, ["worker", "synthesizer"])
    g.add_edge("synthesizer", "critic")
    g.add_conditional_edges("critic", after_critic, ["synthesizer", END])
    return g.compile(checkpointer=checkpointer)
