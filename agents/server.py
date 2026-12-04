"""HTTP front for the swarm + Prometheus /metrics.

POST /run   {"task": "..."}            -> {"final": ..., "subtasks": [...], "results": [...]}
POST /run?stream=true                  -> NDJSON of node updates as they finish
GET  /metrics
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from typing import Any

from fastapi import FastAPI
from fastapi.responses import Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel

from agents.swarm.graph import build_graph
from agents.swarm.metrics import RUN_DUR, RUNS

app = FastAPI(title="qwen-swarm")
graph = build_graph()


class RunRequest(BaseModel):
    task: str


@app.post("/run", response_model=None)
async def run(req: RunRequest, stream: bool = False) -> dict[str, object] | Response:
    t0 = time.perf_counter()
    if not stream:
        try:
            out = await asyncio.to_thread(graph.invoke, {"task": req.task})
            RUNS.labels("ok").inc()
            return {
                "final": out.get("final"),
                "subtasks": out.get("subtasks"),
                "results": out.get("results"),
                "revisions": out.get("revisions", 0),
                "seconds": round(time.perf_counter() - t0, 2),
            }
        except Exception as e:
            RUNS.labels("error").inc()
            return Response(
                json.dumps({"error": str(e)}), status_code=500, media_type="application/json"
            )
        finally:
            RUN_DUR.observe(time.perf_counter() - t0)

    async def events() -> AsyncIterator[str]:
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def produce() -> None:
            try:
                for update in graph.stream({"task": req.task}, stream_mode="updates"):
                    loop.call_soon_threadsafe(queue.put_nowait, update)
                RUNS.labels("ok").inc()
            except Exception as e:
                RUNS.labels("error").inc()
                loop.call_soon_threadsafe(queue.put_nowait, {"error": str(e)})
            finally:
                RUN_DUR.observe(time.perf_counter() - t0)
                loop.call_soon_threadsafe(queue.put_nowait, None)

        loop.run_in_executor(None, produce)
        while (item := await queue.get()) is not None:
            yield json.dumps(item, default=str) + "\n"

    return StreamingResponse(events(), media_type="application/x-ndjson")


@app.get("/metrics")
async def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/health")
async def health() -> dict[str, bool]:
    return {"ok": True}
