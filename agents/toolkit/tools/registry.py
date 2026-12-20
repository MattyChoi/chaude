"""Which tools each worker starts with, and the tools for finding and loading the rest.

Small models pick tools worse as the list grows, and every tool definition costs prompt
tokens on every call. So each role starts with a short list (its RoleSpec.tools plus the
spec's core_tools, see agents/toolkit/spec.py); everything else is "deferred": the model finds
it with search_tools and switches it on with load_tools, and the tool loop re-binds the model
with the bigger list.
"""

from __future__ import annotations

import re

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, tool

from agents.toolkit.context import ctx_from, worker_state
from agents.toolkit.tools.base import BASE_TOOLS
from agents.toolkit.tools.browser import BROWSER_TOOLS
from agents.toolkit.tools.mcp import load_mcp_tools
from agents.toolkit.tools.sandbox import SANDBOX_TOOLS
from agents.toolkit.tools.scheduler import SCHEDULE_TOOLS
from agents.toolkit.tools.web import WEB_TOOLS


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
    # late imports: the factory and the patterns import this module
    from agents.toolkit.factory import DEFAULT_SWARM, get_swarm
    from agents.toolkit.patterns import team

    ws = worker_state(config)
    spec = get_swarm(str(ws.get("swarm") or DEFAULT_SWARM))  # the run's own swarm
    if role not in spec.roles:
        return f"unknown role {role}; use {', '.join(spec.roles)}"
    if ws.get("depth", 0) >= 1:
        return "helpers can't delegate further; do this part yourself"
    ctx = ctx_from(config)
    if ctx.add_delegation() > spec.max_delegations:  # atomic across workers, processes
        return "delegation budget for this run is used up; do this part yourself"
    ctx.log("delegate", role=role, instruction=instruction[:200])
    depth = int(ws.get("depth", 0)) + 1
    task = str(ws.get("task", ""))
    return team.run_worker(role, instruction, task, ctx.run_id, depth=depth, swarm=spec.name)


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


def starting_tools(role: str, depth: int = 0, swarm: str = "") -> list[str]:
    """The tools a role of `swarm` (default: the default swarm) starts with."""
    from agents.toolkit.factory import DEFAULT_SWARM, get_swarm

    return get_swarm(swarm or DEFAULT_SWARM).starting_tools(role, depth)
