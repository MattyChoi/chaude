"""Per-run state shared by every tool in one swarm run.

LangGraph hands each node a RunnableConfig. We put a run id in
config["configurable"]["run_id"]; tools declare a `config: RunnableConfig` parameter
(LangChain injects it and hides it from the model) and look up the RunContext here. That
gives tools a place for the todo list, delegation budget, the "ask the user" channel and
approval decisions, without globals leaking between concurrent runs.
"""

from __future__ import annotations

import os
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from langchain_core.runnables import RunnableConfig

ASK_TIMEOUT = float(os.environ.get("AGENT_ASK_TIMEOUT", "600"))  # seconds to wait for a human
# Tools that need a human "yes" before they run. MCP servers can also opt in from mcp.json.
APPROVE_TOOLS = {
    t.strip()
    for t in os.environ.get("AGENT_APPROVE_TOOLS", "schedule_task,browser_type").split(",")
    if t.strip()
}
APPROVAL_MODE = os.environ.get("AGENT_APPROVAL_MODE", "ask")  # ask | auto | deny
KEEP_FINISHED = 3600  # seconds a finished run stays queryable


@dataclass
class Question:
    id: str
    text: str
    kind: str = "question"  # question | approval
    answer: str | None = None
    event: threading.Event = field(default_factory=threading.Event)


@dataclass
class RunContext:
    run_id: str
    interactive: bool = False  # True when a person can answer questions (POST /runs)
    todos: list[dict[str, str]] = field(default_factory=list)
    delegations: int = 0
    events: list[dict[str, Any]] = field(default_factory=list)
    pending: dict[str, Question] = field(default_factory=dict)
    lock: threading.Lock = field(default_factory=threading.Lock)
    task: str = ""
    status: str = "running"  # running | done | error
    result: dict[str, Any] | None = None
    started: float = field(default_factory=time.time)
    finished: float | None = None

    def log(self, kind: str, **data: Any) -> None:
        with self.lock:
            self.events.append({"t": round(time.time(), 3), "kind": kind, **data})

    # ------------------------------------------------------------ human channel
    def ask(self, text: str, kind: str = "question") -> str | None:
        """Block this worker until a person answers, or return None if nobody can."""
        if not self.interactive:
            return None
        q = Question(id=uuid.uuid4().hex[:8], text=text, kind=kind)
        with self.lock:
            self.pending[q.id] = q
        self.log("asked", question_id=q.id, question_type=kind, text=text)
        answered = q.event.wait(ASK_TIMEOUT)
        with self.lock:
            self.pending.pop(q.id, None)
        return q.answer if answered else None

    def answer(self, question_id: str, text: str) -> bool:
        with self.lock:
            q = self.pending.get(question_id)
        if not q:
            return False
        q.answer = text
        q.event.set()
        self.log("answered", question_id=question_id)
        return True

    def skip(self, question_id: str) -> bool:
        """Wake the waiting worker with no answer, as if the question had timed out."""
        with self.lock:
            q = self.pending.get(question_id)
        if not q:
            return False
        q.event.set()  # q.answer stays None
        self.log("skipped", question_id=question_id)
        return True

    def approve(self, tool: str, summary: str, force: bool = False) -> tuple[bool, str]:
        """Permission check before a side-effecting tool runs."""
        if not force and tool not in APPROVE_TOOLS:
            return True, "not required"
        if APPROVAL_MODE == "auto":
            return True, "auto-approved"
        if APPROVAL_MODE == "deny":
            return False, "approvals are disabled (AGENT_APPROVAL_MODE=deny)"
        reply = self.ask(f"Allow {tool}? {summary}\nReply yes or no.", kind="approval")
        if reply is None:
            return False, "no person available to approve it"
        ok = reply.strip().lower() in {"y", "yes", "ok", "approve", "approved"}
        self.log("approval", tool=tool, approved=ok)
        return ok, "approved by user" if ok else "declined by user"


_RUNS: dict[str, RunContext] = {}
_RUNS_LOCK = threading.Lock()


def new_run(task: str = "", interactive: bool = False) -> RunContext:
    ctx = RunContext(run_id=uuid.uuid4().hex[:12], interactive=interactive, task=task)
    now = time.time()
    with _RUNS_LOCK:
        for rid in [r for r, c in _RUNS.items() if c.finished and now - c.finished > KEEP_FINISHED]:
            del _RUNS[rid]
        _RUNS[ctx.run_id] = ctx
    return ctx


def run_config(ctx: RunContext) -> RunnableConfig:
    """Pass this to graph.invoke/stream so every node and tool finds the run."""
    return {"configurable": {"run_id": ctx.run_id}}


def get_run(run_id: str) -> RunContext | None:
    return _RUNS.get(run_id)


def ctx_from(config: RunnableConfig | None) -> RunContext:
    """The run this tool call belongs to; a private one for direct calls and tests."""
    run_id = ((config or {}).get("configurable") or {}).get("run_id")
    ctx = _RUNS.get(run_id) if run_id else None
    # Not registered: a run started without run_config gets a private, non-interactive context.
    return ctx or RunContext(run_id=run_id or uuid.uuid4().hex[:12])


def worker_state(config: RunnableConfig | None) -> dict[str, Any]:
    """Per-worker scratch (active tool set, depth, browser session) passed in configurable."""
    if not config:
        return {}
    ws: dict[str, Any] = config.setdefault("configurable", {}).setdefault("worker", {})
    return ws
