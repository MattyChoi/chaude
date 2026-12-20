"""HTTP front for the swarm + Prometheus /metrics.

POST /run   {"task": "...", "swarm"?}  -> {"final": ..., "subtasks": [...], "results": [...]}
POST /run?stream=true                  -> NDJSON of node updates as they finish
POST /runs  {"task": "...", "swarm"?}  -> {"run_id": ...}  interactive run in the background
GET  /runs/{id}?since=<stream id>      -> status, todos, open questions, new events, result,
                                          next_since (pass it back as since)
POST /runs/{id}/answer                 -> {"question_id", "answer"}: ask_user or an approval
GET  /swarms                           -> the registered swarms: name, description, roles
GET  /metrics, GET /health

Runs started with /run can't ask questions (nobody is waiting to answer): ask_user tells the
model to assume, and tools that need approval are refused. Use /runs (or run_task.py).

Run state lives in Redis (agents/toolkit/runstore.py) and the graph is checkpointed there after
every node, so a restart resumes runs that were in flight. Runs from /run
aren't resumed: their result only goes back over that request, which a restart has cut.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
import uuid
from collections.abc import AsyncIterator, Iterator
from contextlib import contextmanager
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import Response, StreamingResponse
from langgraph.checkpoint.redis import RedisSaver
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel
from redis.lock import Lock

import agents.swarms  # noqa: F401  (registers every built-in swarm with the factory)
from agents import chat
from agents.toolkit.context import RunContext, get_run, heartbeat, new_run, run_config
from agents.toolkit.factory import DEFAULT_SWARM, SWARMS, Graph, build_swarm, get_swarm
from agents.toolkit.metrics import RUN_DUR, RUNS
from agents.toolkit.runstore import HEARTBEAT, REDIS_URL, me, r
from agents.toolkit.tools import scheduler

app = FastAPI(title="qwen-swarm")
log = logging.getLogger("uvicorn.error")  # shows up in `docker compose logs agents`

CHECKPOINT_TTL = {"default_ttl": 24 * 60, "refresh_on_read": True}
checkpointer = RedisSaver(redis_url=REDIS_URL, ttl=CHECKPOINT_TTL)
checkpointer.setup()

GRAPHS: dict[str, Graph] = {n: build_swarm(s, checkpointer) for n, s in SWARMS.items()}
_graphs_lock = threading.Lock()


ORPHANED = (
    "The agents service restarted before this run finished. Runs started with POST /run "
    "aren't resumed: their result goes back over that request only. Send the task again."
)
GPU_LOCK_TTL = 60  # seconds; renewed by the heartbeat, so it only lapses if this process dies

# Ids of the runs this process is executing.
_executing: set[str] = set()

LEADER_KEY, LEADER_TTL = "scheduler:leader", 30


def _known_swarm(name: str) -> str:
    if name not in SWARMS:
        known = ", ".join(sorted(SWARMS))
        raise HTTPException(400, f"unknown swarm {name!r}; available: {known}")
    return name


def graph_for(swarm: str) -> Graph:
    """The compiled graph of a swarm, by name ("" means the default swarm)."""
    name = swarm or DEFAULT_SWARM
    with _graphs_lock:
        if name not in GRAPHS:
            GRAPHS[name] = build_swarm(get_swarm(name), checkpointer)
        return GRAPHS[name]


class RunRequest(BaseModel):
    task: str
    swarm: str = DEFAULT_SWARM  # a registered swarm's name; see GET /swarms


class Answer(BaseModel):
    question_id: str
    answer: str


def _summary(out: Any, t0: float) -> dict[str, Any]:
    return {
        "final": out.get("final"),
        "subtasks": out.get("subtasks"),
        "results": out.get("results"),
        "revisions": out.get("revisions", 0),
        "seconds": round(time.perf_counter() - t0, 2),
    }


def _gpu_lock() -> Lock:
    # thread_local=False: the heartbeat thread renews a lock the run's thread holds.
    lock: Lock = r().lock("gpu:slot", timeout=GPU_LOCK_TTL, thread_local=False)
    return lock


@contextmanager
def _executing_here(run_id: str) -> Iterator[None]:
    _executing.add(run_id)
    try:
        yield
    finally:
        _executing.discard(run_id)


@contextmanager
def run_slot(ctx: RunContext) -> Iterator[None]:
    """Mark the run as executing here, heartbeat it and hold the GPU slot for the block. The
    heartbeat starts before the wait, so a run queued behind another one doesn't read as lost.
    A swarm whose spec sets uses_gpu_slot=False skips the slot and never waits."""
    spec = get_swarm(ctx.swarm or DEFAULT_SWARM)
    lock = _gpu_lock() if spec.uses_gpu_slot else None

    def renew() -> None:
        if lock is not None and lock.owned():
            lock.reacquire()  # reset the lock's TTL to GPU_LOCK_TTL

    with _executing_here(ctx.run_id), heartbeat(ctx, also=renew):
        if lock is None:
            yield
            return
        try:
            if lock.locked():
                ctx.log("phase", text="Waiting for the GPU: another team run is going")
            lock.acquire(blocking=True)
            yield
        finally:
            if lock.owned():
                lock.release()


def _finish(ctx: RunContext, status: str, result: dict[str, Any]) -> str:
    """Store the outcome, then delete the run's checkpoints. If another execution has taken the
    run over, nothing is written or deleted (it needs the checkpoints). Returns the label for
    the runs metric: status, or "taken_over"."""
    if not ctx.finish(status, result):
        log.warning("run %s belongs to another process now; leaving it to that one", ctx.run_id)
        return "taken_over"
    try:
        checkpointer.delete_thread(ctx.run_id)
    except Exception:  # the run is finished either way; the TTL removes them later
        log.exception("couldn't delete the checkpoints of run %s", ctx.run_id)
    return status


def _execute(ctx: RunContext, resume: bool = False) -> dict[str, Any]:
    """Run the graph to completion in this thread and store the outcome in Redis.
    resume=True continues from the run's last checkpoint."""
    t0 = time.perf_counter()
    swarm = ctx.swarm or DEFAULT_SWARM
    try:
        out: Any = {}
        with run_slot(ctx):
            # stream, not invoke: between steps this checks that the run is still ours.
            # "values" yields the whole state after each step; the last one is invoke's result.
            # None continues from the last checkpoint. A run lost before its first one (its
            # process died while it waited for the GPU, say) has none: start the task over.
            config = run_config(ctx)
            from_checkpoint = resume and checkpointer.get_tuple(config) is not None
            inp: dict[str, Any] | None = None if from_checkpoint else {"task": ctx.task}
            for state in graph_for(swarm).stream(inp, config=config, stream_mode="values"):
                out = state
                ctx.check_owned()
        summary = _summary(out, t0)
        outcome = _finish(ctx, "done", summary)
        RUNS.labels(swarm, "ok" if outcome == "done" else outcome).inc()
        return summary
    except Exception as e:
        RUNS.labels(swarm, _finish(ctx, "error", {"error": str(e)})).inc()
        return {"error": str(e)}
    finally:
        RUN_DUR.labels(swarm).observe(time.perf_counter() - t0)


def _start_exec_thread(ctx: RunContext, resume: bool = False) -> None:
    threading.Thread(
        target=_execute, args=(ctx, resume), daemon=True, name=f"run-{ctx.run_id}"
    ).start()


def start_background(task: str, interactive: bool, swarm: str = DEFAULT_SWARM) -> RunContext:
    ctx = new_run(task, interactive=interactive, swarm=swarm)
    _start_exec_thread(ctx)
    return ctx


def _fire_scheduled(task: str, swarm: str = "") -> None:
    # Scheduled runs are unattended: nobody can answer questions or approve tools.
    ctx = start_background(task, interactive=False, swarm=swarm or DEFAULT_SWARM)
    log.info("scheduled run %s (%s) started: %s", ctx.run_id, ctx.swarm, task[:120])


# OpenAI-compatible /v1 for chat UIs: <alias>-auto routes each message, <alias>-swarm always
# uses the team (agents/chat.py).
chat.install(app, lambda task: start_background(task, interactive=True))


# ------------------------------------------------------------- startup jobs
def resume_lost_runs() -> list[str]:
    """Resume every run that says running but has no heartbeat. Each is claimed first
    (RunContext.claim), so two processes never resume the same run. Runs that aren't
    resumable (POST /run) are closed as an error instead: nobody can collect their result."""
    resumed = []
    for run_key in r().scan_iter(match="run:*", _type="HASH"):
        if run_key.count(":") != 1:  # run:<id>:pending is a hash too
            continue
        run_id = run_key.split(":", 1)[1]
        if r().hget(run_key, "status") != "running":
            continue
        if run_id in _executing:
            continue  # executing here: its own next beat takes the key back
        ctx = get_run(run_id)
        if ctx is None or not ctx.claim():
            continue  # gone, finished, still alive, or another process claimed it first
        if not ctx.resumable:
            log.info("closing run %s: started by POST /run, whose caller is gone", run_id)
            _finish(ctx, "error", {"error": ORPHANED})
            continue
        ctx.drop_questions()  # the resumed worker asks them again
        ctx.log("phase", text="Resuming after a restart")
        log.info("resuming run %s", run_id)
        _start_exec_thread(ctx, resume=True)
        resumed.append(run_id)
    return resumed


def lead_scheduler(stop: threading.Event | None = None, every: float = 10) -> None:
    """Only one process runs the scheduler: whoever holds scheduler:leader. The others check
    every `every` s and take over if the leader stops renewing the key.

    The leader stops its scheduler when another process holds the key (its own expired, after
    a long pause say), or when it couldn't renew for LEADER_TTL - every seconds (Redis
    unreachable: its key may be about to expire and someone else to take over). Either way
    schedules never fire in two processes for longer than one check."""
    ident, leading, renewed = f"{me()}:{uuid.uuid4().hex[:6]}", False, 0.0
    while not (stop and stop.is_set()):
        ms = max(int(LEADER_TTL * 1000), 1)
        try:
            # IFEQ renews only our own key; NX takes it only if nobody holds it.
            holds = bool(
                r().set(LEADER_KEY, ident, ifeq=ident, px=ms)
                or r().set(LEADER_KEY, ident, nx=True, px=ms)
            )
            if holds:
                renewed = time.monotonic()
        except Exception:
            log.exception("scheduler leader check failed")
            holds = leading and time.monotonic() - renewed < LEADER_TTL - every
        try:
            if holds and not leading:
                scheduler.start(_fire_scheduled)
                leading = True
                log.info("this process runs the scheduler")
            elif holds:
                scheduler.sync()  # pick up schedules other processes wrote to the file
            elif leading:
                scheduler.stop()
                leading = False
                log.warning("this process no longer runs the scheduler")
        except Exception:
            log.exception("scheduler start/sync/stop failed")
        if stop:
            stop.wait(every)
        else:
            time.sleep(every)


def watch_lost_runs(stop: threading.Event | None = None, every: float = HEARTBEAT / 3) -> None:
    """Look for lost runs every few seconds, not only at startup: right after a restart the
    dead process's alive keys still have up to HEARTBEAT seconds to live, so its runs only
    read as lost a little later. A crash of another process is caught the same way."""
    while not (stop and stop.is_set()):
        try:
            resume_lost_runs()
        except Exception:  # Redis briefly unreachable: try again next round
            log.exception("lost-run scan failed")
        if stop:
            stop.wait(every)
        else:
            time.sleep(every)


@app.on_event("startup")
def _startup() -> None:
    threading.Thread(target=watch_lost_runs, daemon=True, name="lost-run-watch").start()
    threading.Thread(target=lead_scheduler, daemon=True, name="scheduler-leader").start()


# ------------------------------------------------------------------ routes
@app.post("/run", response_model=None)
async def run(req: RunRequest, stream: bool = False) -> dict[str, object] | Response:
    # Not resumable: the result only goes back over this request.
    swarm = _known_swarm(req.swarm)
    ctx = await asyncio.to_thread(new_run, req.task, resumable=False, swarm=swarm)
    if not stream:
        out = await asyncio.to_thread(_execute, ctx)
        if "error" in out:
            return Response(json.dumps(out), status_code=500, media_type="application/json")
        return out

    async def events() -> AsyncIterator[str]:
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def produce() -> None:
            t0 = time.perf_counter()
            final: dict[str, Any] = {}
            try:
                # run_slot's heartbeat matters here too: without it a restart would find this
                # run "running" with no heartbeat and resume a second copy.
                with run_slot(ctx):
                    updates: Iterator[dict[str, Any]] = graph_for(swarm).stream(
                        {"task": req.task}, run_config(ctx), stream_mode="updates"
                    )
                    for update in updates:
                        ctx.check_owned()  # stop between steps if another process has it
                        for node in update.values():
                            if isinstance(node, dict):
                                final.update(node)
                        loop.call_soon_threadsafe(queue.put_nowait, update)
                outcome = _finish(ctx, "done", _summary(final, t0))
                RUNS.labels(swarm, "ok" if outcome == "done" else outcome).inc()
            except Exception as e:
                RUNS.labels(swarm, _finish(ctx, "error", {"error": str(e)})).inc()
                loop.call_soon_threadsafe(queue.put_nowait, {"error": str(e)})
            finally:
                RUN_DUR.labels(swarm).observe(time.perf_counter() - t0)
                loop.call_soon_threadsafe(queue.put_nowait, None)

        loop.run_in_executor(None, produce)
        while (item := await queue.get()) is not None:
            yield json.dumps(item, default=str) + "\n"

    return StreamingResponse(events(), media_type="application/x-ndjson")


@app.post("/runs")
async def create_run(req: RunRequest) -> dict[str, str]:
    swarm = _known_swarm(req.swarm)
    ctx = await asyncio.to_thread(start_background, req.task, interactive=True, swarm=swarm)
    return {"run_id": ctx.run_id}


@app.get("/runs/{run_id}")
def run_status(run_id: str, since: str = "0-0") -> dict[str, Any]:
    ctx = get_run(run_id)
    if not ctx:
        raise HTTPException(404, "unknown or expired run")
    events, next_since = ctx.events_since(since)
    questions = [{"id": q.id, "kind": q.kind, "text": q.text} for q in ctx.pending.values()]
    return {
        "run_id": run_id,
        "swarm": ctx.swarm or DEFAULT_SWARM,
        "status": ctx.status,
        "task": ctx.task,
        "todos": ctx.todos,
        "questions": questions,
        "events": events,
        "next_since": next_since,
        "result": ctx.result,
    }


@app.post("/runs/{run_id}/answer")
def answer(run_id: str, a: Answer) -> dict[str, bool]:
    ctx = get_run(run_id)
    if not ctx or not ctx.answer(a.question_id, a.answer):
        raise HTTPException(404, "no such open question")
    return {"ok": True}


@app.get("/swarms")
def swarms() -> list[dict[str, Any]]:
    return [
        {
            "name": s.name,
            "description": s.description,
            "pattern": s.pattern,
            "roles": list(s.roles),
            "default": s.name == DEFAULT_SWARM,
        }
        for s in sorted(SWARMS.values(), key=lambda s: s.name)
    ]


@app.get("/metrics")
async def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/health")
def health() -> dict[str, bool]:
    return {"ok": bool(r().ping())}
