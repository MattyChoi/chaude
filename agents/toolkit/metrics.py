from __future__ import annotations

import time
from collections.abc import Generator
from contextlib import contextmanager

from langchain_core.messages import BaseMessage
from prometheus_client import Counter, Gauge, Histogram

RUNS = Counter("agent_runs_total", "Swarm runs", ["swarm", "status"])
RUN_DUR = Histogram(
    "agent_run_duration_seconds",
    "Swarm run latency",
    ["swarm"],
    buckets=(5, 10, 20, 30, 60, 90, 120, 180, 300, 600, 1200),
)
NODE_DUR = Histogram(
    "agent_node_duration_seconds",
    "Node latency",
    ["node"],
    buckets=(0.5, 1, 2, 5, 10, 20, 40, 80, 160, 320),
)
NODE_RUNS = Counter("agent_node_runs_total", "Node executions", ["node", "status"])
LLM_CALLS = Counter("agent_llm_calls_total", "LLM calls", ["node"])
LLM_TOKENS = Counter("agent_llm_tokens_total", "Tokens reported by the LLM", ["node", "type"])
TOOL_CALLS = Counter("agent_tool_calls_total", "Tool invocations", ["tool", "status"])
ACTIVE = Gauge("agent_active_workers", "Workers currently executing")
REVISIONS = Histogram(
    "agent_revisions", "Critic revision loops per run", buckets=(0, 1, 2, 3, 4, 5)
)
ROUNDS = Histogram("agent_rounds", "Worker rounds per run", buckets=(1, 2, 3, 4, 5))


@contextmanager
def track_node(node: str, worker: bool = False) -> Generator[None]:
    t0 = time.perf_counter()
    if worker:
        ACTIVE.inc()
    try:
        yield
        NODE_RUNS.labels(node, "ok").inc()
    except Exception:
        NODE_RUNS.labels(node, "error").inc()
        raise
    finally:
        if worker:
            ACTIVE.dec()
        NODE_DUR.labels(node).observe(time.perf_counter() - t0)


def record_llm(node: str, msg: BaseMessage) -> None:
    LLM_CALLS.labels(node).inc()
    usage = getattr(msg, "usage_metadata", None) or {}
    if usage:
        LLM_TOKENS.labels(node, "prompt").inc(usage.get("input_tokens", 0))
        LLM_TOKENS.labels(node, "completion").inc(usage.get("output_tokens", 0))
