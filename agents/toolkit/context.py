"""Per-run state shared by every tool in one swarm run, kept in Redis.

LangGraph hands each node a RunnableConfig. We put a run id in
config["configurable"]["run_id"]; tools declare a `config: RunnableConfig` parameter
(LangChain injects it and hides it from the model) and look up the RunContext here. That
gives tools a place for the todo list, delegation budget, the "ask the user" channel and
approval decisions, without globals leaking between concurrent runs.

The state itself lives in Redis (keys in runstore.py), not in this object: a RunContext is
just a run id with methods. Any process can load any run with get_run(), stream its events,
and answer its questions, and runs outlive a restart of the agents service.

One execution owns a run at a time: its owner token is in run:<id>:alive. If that key
expires while the run is still going (Redis unreachable for HEARTBEAT s) and another process
claims the run, the old execution notices on its next beat, stops at its next graph step
(check_owned) and can't finish the run (finish refuses), so the new owner's work stands.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

from langchain_core.runnables import RunnableConfig
from redis.client import Pipeline

from agents.toolkit.runstore import (
    EVENTS_MAX,
    HEARTBEAT,
    KEEP_FINISHED,
    RUN_TTL,
    SKIPPED,
    key,
    me,
    r,
)

log = logging.getLogger("swarm.context")

ASK_TIMEOUT = float(os.environ.get("AGENT_ASK_TIMEOUT", "600"))  # seconds to wait for a human
# Tools that need a human "yes" before they run. MCP servers can also opt in from mcp.json.
APPROVE_TOOLS = {
    t.strip()
    for t in os.environ.get("AGENT_APPROVE_TOOLS", "schedule_task,browser_type").split(",")
    if t.strip()
}
APPROVAL_MODE = os.environ.get("AGENT_APPROVAL_MODE", "ask")  # ask | auto | deny


def _ms(seconds: float) -> int:
    return max(int(seconds * 1000), 1)


class RunTakenOverError(RuntimeError):
    """Another execution claimed this run; this one must stop without finishing it."""


@dataclass
class Question:
    id: str
    text: str
    kind: str = "question"  # question | approval


@dataclass
class RunContext:
    run_id: str
    interactive: bool = False  # True when a person can answer questions (POST /runs)
    owner: str = field(default_factory=lambda: f"{me()}:{uuid.uuid4().hex[:8]}")
    lost: threading.Event = field(default_factory=threading.Event, repr=False, compare=False)

    # ------------------------------------------------------------- run record
    def _field(self, name: str) -> str | None:
        value: str | None = r().hget(key(self.run_id), name)  # type: ignore[assignment]
        return value

    @property
    def resumable(self) -> bool:
        """Whether a restart may resume this run: false for POST /run, whose result only
        goes back over that request. Records from before the field existed: resumable."""
        return self._field("resumable") != "0"

    @property
    def swarm(self) -> str:
        """The swarm that runs this one, by name. "" for runs stored before runs had a
        swarm; the runtime treats that as the default swarm."""
        return self._field("swarm") or ""

    @property
    def task(self) -> str:
        return self._field("task") or ""

    @property
    def status(self) -> str:
        """running | done | error | lost. Lost: it says running, but no process is."""
        status = self._field("status") or "lost"
        if status == "running" and not r().exists(key(self.run_id, "alive")):
            return "lost"
        return status

    @property
    def result(self) -> dict[str, Any] | None:
        raw = self._field("result")
        return json.loads(raw) if raw else None

    @property
    def started(self) -> float:
        return float(self._field("started") or 0)

    @property
    def finished(self) -> float | None:
        raw = self._field("finished")
        return float(raw) if raw else None

    @property
    def todos(self) -> list[dict[str, str]]:
        todos: list[dict[str, str]] = json.loads(self._field("todos") or "[]")
        return todos

    def set_todos(self, todos: list[dict[str, str]]) -> None:
        r().hset(key(self.run_id), "todos", json.dumps(todos))
        self.log("todos", todos=todos)

    @property
    def delegations(self) -> int:
        return int(self._field("delegations") or 0)

    @delegations.setter
    def delegations(self, n: int) -> None:
        r().hset(key(self.run_id), "delegations", n)

    def add_delegation(self) -> int:
        """Atomic: two workers delegating at once can't both slip under the limit."""
        return int(r().hincrby(key(self.run_id), "delegations", 1))

    def finish(self, status: str, result: dict[str, Any]) -> bool:
        """Store the outcome, start the 'keep for an hour' clock, wake every reader. False,
        writing nothing, if another execution owns the run now (see the module docstring)."""
        alive = key(self.run_id, "alive")
        wrote = False

        def write(p: Pipeline) -> None:  # runs under WATCH alive: retried if it changes
            nonlocal wrote
            wrote = False
            if p.get(alive) not in (None, self.owner):
                return
            p.multi()
            p.hset(
                key(self.run_id),
                mapping={
                    "status": status,
                    "result": json.dumps(result, default=str),
                    "finished": time.time(),
                },
            )
            for part in ("", "events", "pending", "dropped"):
                p.expire(key(self.run_id, part), KEEP_FINISHED)
            p.delete(alive)
            wrote = True

        r().transaction(write, alive)
        if not wrote:
            return False
        self.log("finished", status=status)
        return True

    # ------------------------------------------------------------------ events
    def log(self, kind: str, **data: Any) -> None:
        ev = {"t": round(time.time(), 3), "kind": kind, **data}
        stream = key(self.run_id, "events")
        p = r().pipeline()
        p.xadd(stream, {"e": json.dumps(ev, default=str)}, maxlen=EVENTS_MAX, approximate=True)
        p.expire(stream, RUN_TTL, nx=True)  # only when it has no TTL yet
        p.execute()

    def events_since(
        self, last_id: str = "0-0", block_ms: int | None = None
    ) -> tuple[list[dict[str, Any]], str]:
        """Events after last_id and the id to pass next time. block_ms waits for new ones."""
        got: Any = r().xread({key(self.run_id, "events"): last_id}, count=500, block=block_ms)
        events: list[dict[str, Any]] = []
        for _stream, entries in got or []:
            for entry_id, fields in entries:
                events.append(json.loads(fields["e"]))
                last_id = entry_id
        return events, last_id

    @property
    def events(self) -> list[dict[str, Any]]:
        """Every event so far (tests and small tools; streaming readers use events_since)."""
        entries: Any = r().xrange(key(self.run_id, "events"))
        return [json.loads(fields["e"]) for _id, fields in entries]

    # ------------------------------------------------------------ human channel
    @property
    def pending(self) -> dict[str, Question]:
        """Open questions, by id."""
        raw: dict[str, str] = r().hgetall(key(self.run_id, "pending"))  # type: ignore[assignment]
        out = {}
        for qid, value in raw.items():
            q = json.loads(value)
            out[qid] = Question(qid, q["text"], q.get("kind", "question"))
        return out

    def ask(self, text: str, kind: str = "question") -> str | None:
        """Block this worker until a person answers, or return None if nobody can."""
        if not self.interactive:
            return None
        qid = uuid.uuid4().hex[:8]
        pending = key(self.run_id, "pending")
        p = r().pipeline()
        p.hset(pending, qid, json.dumps({"text": text, "kind": kind}))
        p.expire(pending, RUN_TTL)
        p.execute()
        # Logged after the HSET: a reader woken by this event always finds the question.
        self.log("asked", question_id=qid, question_type=kind, text=text)
        answer_key = key(self.run_id, f"answer:{qid}")
        got: Any = r().blpop([answer_key], timeout=ASK_TIMEOUT)
        if got:
            reply: str | None = got[1]
        elif r().hdel(pending, qid):  # timed out, still unanswered: withdraw the question
            reply = None
        else:
            # an answer came in as the wait ran out.
            reply = r().lpop(answer_key)  # type: ignore[assignment]
        return None if reply in (None, SKIPPED) else reply

    def _deliver(self, question_id: str, text: str) -> bool:
        """Push the reply for the waiting worker. The question leaves `pending` here, not
        when the worker wakes, so a reader never sees an answered question as still open.

        False if the question is no longer open, so two answers can't both be delivered."""
        pending = key(self.run_id, "pending")
        answer_key = key(self.run_id, f"answer:{question_id}")
        delivered = False

        def push(p: Pipeline) -> None:  # runs under WATCH pending: retried if it changes
            nonlocal delivered
            delivered = False
            if not p.hexists(pending, question_id):
                return
            p.multi()
            p.hdel(pending, question_id)
            p.rpush(answer_key, text)
            p.expire(answer_key, max(int(ASK_TIMEOUT), 1))
            delivered = True

        r().transaction(push, pending)
        return delivered

    def answer(self, question_id: str, text: str) -> bool:
        if not self._deliver(question_id, text):
            return False
        self.log("answered", question_id=question_id)
        return True

    def drop_questions(self) -> None:
        """Called on resume: the dead worker's questions can't be answered any more (nothing
        waits for the answer), and the resumed worker asks again under new ids. Their ids go to
        run:<id>:dropped, so a chat that showed one can tell a restart from a timeout."""
        pending, dropped = key(self.run_id, "pending"), key(self.run_id, "dropped")

        def move(p: Pipeline) -> None:  # runs under WATCH pending: retried if it changes
            qids = p.hkeys(pending)
            p.multi()
            if qids:
                p.sadd(dropped, *qids)
                p.expire(dropped, RUN_TTL)
            p.delete(pending)

        r().transaction(move, pending)

    def question_dropped(self, question_id: str) -> bool:
        """Whether a restart dropped this question (see drop_questions)."""
        return bool(r().sismember(key(self.run_id, "dropped"), question_id))

    def skip(self, question_id: str) -> bool:
        """Wake the waiting worker with no answer, as if the question had timed out."""
        if not self._deliver(question_id, SKIPPED):
            return False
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

    # --------------------------------------------------------------- liveness
    def beat(self) -> bool:
        """Renew this execution's hold on the run. False once another execution holds it."""
        alive, ms = key(self.run_id, "alive"), _ms(HEARTBEAT)
        if r().set(alive, self.owner, ifeq=self.owner, px=ms):
            return True
        return bool(r().set(alive, self.owner, nx=True, px=ms))

    def claim(self) -> bool:
        """Take over a lost run: true for exactly one caller, and only while the run still
        says running and nobody heartbeats it. Status and key are checked and the key is set
        in one transaction: finish() writes the status and deletes the key together, so a
        run that finishes at the same moment is never claimed."""
        run, alive = key(self.run_id), key(self.run_id, "alive")
        claimed = False

        def take(p: Pipeline) -> None:  # runs under WATCH run, alive: retried if either changes
            nonlocal claimed
            claimed = False
            if p.hget(run, "status") != "running" or p.exists(alive):
                return
            p.multi()
            p.set(alive, self.owner, px=_ms(HEARTBEAT))
            claimed = True

        r().transaction(take, run, alive)
        return claimed

    def check_owned(self) -> None:
        """Raise RunTakenOverError if the heartbeat found another execution holding the run.
        Called between graph steps: a step already running finishes first."""
        if self.lost.is_set():
            raise RunTakenOverError(f"run {self.run_id} was taken over by another process")


@contextmanager
def heartbeat(ctx: RunContext, also: Callable[[], None] | None = None) -> Iterator[None]:
    """Keep ctx's alive key fresh while the block runs (and call `also`, e.g. to renew a
    lock). A run whose process dies stops beating and reads as lost after HEARTBEAT s."""
    stop = threading.Event()

    def beat() -> None:
        if not ctx.beat() and not ctx.lost.is_set():
            ctx.lost.set()
            log.warning("run %s was taken over by another process; stopping it", ctx.run_id)

    def loop() -> None:
        # One failed beat must not end the thread: the run would read as lost while it is
        # still running, and the next process to start would resume it a second time. The
        # beat and `also` are tried separately so one failing doesn't skip the other; `also`
        # keeps going after a takeover, as the run still holds its GPU slot until it stops.
        while not stop.wait(HEARTBEAT / 3):
            try:
                beat()
            except Exception:
                log.exception("heartbeat for run %s failed; retrying", ctx.run_id)
            if also:
                try:
                    also()
                except Exception:
                    log.exception("heartbeat callback for run %s failed", ctx.run_id)

    beat()
    t = threading.Thread(target=loop, daemon=True, name=f"beat-{ctx.run_id}")
    t.start()
    try:
        yield
    finally:
        stop.set()


def new_run(
    task: str = "", interactive: bool = False, resumable: bool = True, swarm: str = ""
) -> RunContext:
    ctx = RunContext(run_id=uuid.uuid4().hex[:12], interactive=interactive)
    p = r().pipeline()
    p.hset(
        key(ctx.run_id),
        mapping={
            "task": task,
            "status": "running",
            "interactive": int(interactive),
            "resumable": int(resumable),
            "swarm": swarm,  # which swarm's graph runs it; "" = the default swarm
            "started": time.time(),
        },
    )
    p.expire(key(ctx.run_id), RUN_TTL)
    # Alive from the start, so a run isn't "lost" in the moment before its thread beats.
    p.set(key(ctx.run_id, "alive"), ctx.owner, px=_ms(HEARTBEAT))
    p.execute()
    return ctx


def run_config(ctx: RunContext) -> RunnableConfig:
    """Pass this to graph.invoke/stream so every node and tool finds the run. thread_id is
    what the checkpointer files this run's checkpoints under."""
    return {"configurable": {"run_id": ctx.run_id, "thread_id": ctx.run_id}}


def get_run(run_id: str) -> RunContext | None:
    """Any process can load any run: the state lives in Redis, not in this process."""
    interactive = r().hget(key(run_id), "interactive")
    if interactive is None:
        return None
    return RunContext(run_id, interactive=interactive == "1")


def ctx_from(config: RunnableConfig | None) -> RunContext:
    """The run this tool call belongs to; a private one for direct calls and tests."""
    run_id = ((config or {}).get("configurable") or {}).get("run_id")
    ctx = get_run(run_id) if run_id else None
    # Not registered: a run started without run_config gets a private, non-interactive context.
    return ctx or RunContext(run_id=run_id or uuid.uuid4().hex[:12])


def worker_state(config: RunnableConfig | None) -> dict[str, Any]:
    """Per-worker scratch (active tool set, depth, browser session) passed in configurable."""
    if not config:
        return {}
    ws: dict[str, Any] = config.setdefault("configurable", {}).setdefault("worker", {})
    return ws
