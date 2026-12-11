"""HTTP front for the swarm + Prometheus /metrics.

POST /run   {"task": "..."}            -> {"final": ..., "subtasks": [...], "results": [...]}
POST /run?stream=true                  -> NDJSON of node updates as they finish
POST /runs  {"task": "..."}            -> {"run_id": ...}  interactive run in the background
GET  /runs/{id}?since=N                -> status, todos, open questions, new events, result
POST /runs/{id}/answer                 -> {"question_id", "answer"}: ask_user or an approval
GET  /metrics, GET /health

Runs started with /run can't ask questions (nobody is waiting to answer): ask_user tells the
model to assume, and tools that need approval are refused. Use /runs (or run_task.py).
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from collections.abc import AsyncIterator
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel

from agents import chat
from agents.swarm.context import RunContext, get_run, new_run, run_config
from agents.swarm.graph import build_graph
from agents.swarm.metrics import RUN_DUR, RUNS
from agents.swarm.tools import scheduler

app = FastAPI(title="qwen-swarm")
graph = build_graph()
log = logging.getLogger("uvicorn.error")  # shows up in `docker compose logs agents`


class RunRequest(BaseModel):
    task: str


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


def _execute(ctx: RunContext) -> None:
    """Run the graph to completion in this thread and store the result on the context."""
    t0 = time.perf_counter()
    try:
        out = graph.invoke({"task": ctx.task}, config=run_config(ctx))
        ctx.result, ctx.status = _summary(out, t0), "done"
        RUNS.labels("ok").inc()
    except Exception as e:
        ctx.result, ctx.status = {"error": str(e)}, "error"
        RUNS.labels("error").inc()
    finally:
        ctx.finished = time.time()
        RUN_DUR.observe(time.perf_counter() - t0)


def start_background(task: str, interactive: bool) -> RunContext:
    ctx = new_run(task, interactive=interactive)
    threading.Thread(target=_execute, args=(ctx,), daemon=True, name=f"run-{ctx.run_id}").start()
    return ctx


def _fire_scheduled(task: str) -> None:
    # Scheduled runs are unattended: nobody can answer questions or approve tools.
    ctx = start_background(task, interactive=False)
    log.info("scheduled run %s started: %s", ctx.run_id, task[:120])


# OpenAI-compatible /v1 for chat UIs: <alias>-auto routes each message, <alias>-swarm always
# uses the team (agents/chat.py).
chat.install(app, lambda task: start_background(task, interactive=True))


@app.on_event("startup")
def _start_scheduler() -> None:
    scheduler.start(_fire_scheduled)


@app.post("/run", response_model=None)
async def run(req: RunRequest, stream: bool = False) -> dict[str, object] | Response:
    t0 = time.perf_counter()
    ctx = new_run(req.task)
    if not stream:
        try:
            out = await asyncio.to_thread(lambda: graph.invoke({"task": req.task}, run_config(ctx)))
            RUNS.labels("ok").inc()
            return _summary(out, t0)
        except Exception as e:
            RUNS.labels("error").inc()
            return Response(
                json.dumps({"error": str(e)}), status_code=500, media_type="application/json"
            )
        finally:
            ctx.finished = time.time()
            RUN_DUR.observe(time.perf_counter() - t0)

    async def events() -> AsyncIterator[str]:
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def produce() -> None:
            try:
                for update in graph.stream(
                    {"task": req.task}, run_config(ctx), stream_mode="updates"
                ):
                    loop.call_soon_threadsafe(queue.put_nowait, update)
                RUNS.labels("ok").inc()
            except Exception as e:
                RUNS.labels("error").inc()
                loop.call_soon_threadsafe(queue.put_nowait, {"error": str(e)})
            finally:
                ctx.finished = time.time()
                RUN_DUR.observe(time.perf_counter() - t0)
                loop.call_soon_threadsafe(queue.put_nowait, None)

        loop.run_in_executor(None, produce)
        while (item := await queue.get()) is not None:
            yield json.dumps(item, default=str) + "\n"

    return StreamingResponse(events(), media_type="application/x-ndjson")


@app.post("/runs")
async def create_run(req: RunRequest) -> dict[str, str]:
    return {"run_id": start_background(req.task, interactive=True).run_id}


@app.get("/runs/{run_id}")
async def run_status(run_id: str, since: int = 0) -> dict[str, Any]:
    ctx = get_run(run_id)
    if not ctx:
        raise HTTPException(404, "unknown or expired run")
    with ctx.lock:
        questions = [{"id": q.id, "kind": q.kind, "text": q.text} for q in ctx.pending.values()]
        events = ctx.events[since:]
        todos = list(ctx.todos)
    return {
        "run_id": run_id,
        "status": ctx.status,
        "task": ctx.task,
        "todos": todos,
        "questions": questions,
        "events": events,
        "next_since": since + len(events),
        "result": ctx.result,
    }


@app.post("/runs/{run_id}/answer")
async def answer(run_id: str, a: Answer) -> dict[str, bool]:
    ctx = get_run(run_id)
    if not ctx or not ctx.answer(a.question_id, a.answer):
        raise HTTPException(404, "no such open question")
    return {"ok": True}


@app.get("/metrics")
async def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/health")
async def health() -> dict[str, bool]:
    return {"ok": True}
