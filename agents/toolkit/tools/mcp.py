"""Load tools from MCP servers listed in mcp.json (the format Claude Desktop uses).

    {"mcpServers": {
        "docs":   { "url": "http://my-docs-mcp:8000/mcp", "transport": "streamable_http"},
        "github": { "command": "github-mcp-server", "args": ["stdio"], "transport": "stdio",
                    "approve": true}
    }}

MCP tools are async; the swarm's tool loop is synchronous, so each one is wrapped in a sync
function that runs it on a fresh event loop. Servers marked "approve": true need a person's
OK for every call. Tools are renamed mcp__<server>__<tool> so servers never collide.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from pathlib import Path
from typing import Any

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, StructuredTool

from agents.toolkit.context import ctx_from

MCP_CONFIG = Path(os.environ.get("MCP_CONFIG", "/config/mcp.json"))
log = logging.getLogger("swarm.mcp")


def _text(result: Any) -> str:
    """MCP results arrive as content blocks; keep the text, note anything else."""
    if isinstance(result, list):
        parts = [
            b.get("text", "") if b.get("type") == "text" else f"[{b.get('type')} content omitted]"
            for b in result
            if isinstance(b, dict)
        ]
        return "\n".join(parts)
    return str(result)


def _wrap(t: BaseTool, server: str, approve: bool) -> StructuredTool:
    name = f"mcp__{server}__{t.name}"[:64]

    def call(config: RunnableConfig, **kwargs: Any) -> str:
        if approve:
            ok, why = ctx_from(config).approve(name, json.dumps(kwargs)[:500], force=True)
            if not ok:
                return f"Not run: {why}."
        return _text(asyncio.run(t.ainvoke(kwargs)))

    return StructuredTool.from_function(
        func=call, name=name, description=t.description or name, args_schema=t.args_schema
    )


def load_mcp_tools() -> dict[str, BaseTool]:
    if not MCP_CONFIG.exists():
        return {}
    from langchain_mcp_adapters.client import MultiServerMCPClient

    servers = json.loads(MCP_CONFIG.read_text()).get("mcpServers", {})
    tools: dict[str, BaseTool] = {}
    for server, cfg in servers.items():
        approve = bool(cfg.pop("approve", False))
        cfg.setdefault("transport", "stdio" if "command" in cfg else "streamable_http")
        try:
            found = asyncio.run(MultiServerMCPClient({server: cfg}).get_tools())
        except Exception as e:  # one broken server must not take the swarm down
            log.warning("MCP server %s unavailable: %s", server, e)
            continue
        for t in found:
            w = _wrap(t, server, approve)
            tools[w.name] = w
    log.info("loaded %d MCP tools from %d servers", len(tools), len(servers))
    return tools
