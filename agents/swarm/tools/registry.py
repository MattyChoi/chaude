"""Which tools each worker starts with, and the tools for finding and loading the rest.

Small models pick tools worse as the list grows, and every tool definition costs prompt
tokens on every call. So each role starts with a short list (tasks.WORKER_TOOLS plus
tasks.CORE_TOOLS); everything else is "deferred": the model finds it with search_tools and
switches it on with load_tools, and the tool loop re-binds the model with the bigger list.
"""

from __future__ import annotations

import re

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, tool

from agents.swarm.common import MAX_DELEGATIONS
from agents.swarm.context import ctx_from, worker_state
from agents.swarm.tasks import CORE_TOOLS, WORKER_TOOLS
from agents.swarm.tools.base import BASE_TOOLS
from agents.swarm.tools.browser import BROWSER_TOOLS
from agents.swarm.tools.mcp import load_mcp_tools
from agents.swarm.tools.sandbox import SANDBOX_TOOLS
from agents.swarm.tools.scheduler import SCHEDULE_TOOLS
from agents.swarm.tools.web import WEB_TOOLS


@tool
def search_tools(query: str) -> str:
    """Find extra tools you don't have yet (browser, images, scheduling, connected apps via
    MCP...). Returns names and descriptions; then call load_tools with the names you need."""
    words = [w for w in re.findall(r"\w+", query.lower()) if len(w) > 2]
    scored = []
    for name, t in REGISTRY.items():
        hay = f"{name} {t.description}".lower()
        score = sum(w in hay for w in words)
        if score:
            scored.append((score, name, t.description.split("\n")[0][:160]))
    scored.sort(key=lambda s: -s[0])
    return "\n".join(f"{n}: {d}" for _, n, d in scored[:8]) or "no matching tools"


@tool
def load_tools(names: list[str], config: RunnableConfig) -> str:
    """Enable tools found with search_tools for the rest of your subtask."""
    active: list[str] = worker_state(config).setdefault("active", [])
    added = [n for n in names if n in REGISTRY and n not in active][:8]
    unknown = [n for n in names if n not in REGISTRY]
    active.extend(added)
    msg = f"enabled: {', '.join(added) or 'nothing new'}"
    return msg + (f"; unknown: {', '.join(unknown)}" if unknown else "")


@tool
def delegate(role: str, instruction: str, config: RunnableConfig) -> str:
    """Hand a self-contained piece of your subtask to a helper worker (researcher, coder or
    analyst) and get its result back. Give a complete instruction: the helper can't see your
    conversation. Use it to parallelize or to get a different specialist; don't delegate your
    whole subtask."""
    from agents.swarm import graph  # late import: graph imports this module

    if role not in WORKER_TOOLS:
        return f"unknown role {role}; use researcher, coder or analyst"
    ws = worker_state(config)
    if ws.get("depth", 0) >= 1:
        return "helpers can't delegate further; do this part yourself"
    ctx = ctx_from(config)
    with ctx.lock:
        if ctx.delegations >= MAX_DELEGATIONS:
            return "delegation budget for this run is used up; do this part yourself"
        ctx.delegations += 1
    ctx.log("delegate", role=role, instruction=instruction[:200])
    depth = int(ws.get("depth", 0)) + 1
    return graph.run_worker(role, instruction, str(ws.get("task", "")), ctx.run_id, depth=depth)


REGISTRY: dict[str, BaseTool] = {
    **BASE_TOOLS,
    **SANDBOX_TOOLS,
    **WEB_TOOLS,
    **BROWSER_TOOLS,
    **SCHEDULE_TOOLS,
    "search_tools": search_tools,
    "load_tools": load_tools,
    "delegate": delegate,
}
REGISTRY.update(load_mcp_tools())


def starting_tools(role: str, depth: int = 0) -> list[str]:
    names = WORKER_TOOLS[role] + CORE_TOOLS
    return [n for n in names if not (depth and n == "delegate")]
