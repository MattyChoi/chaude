"""Safe tools for workers. File access is sandboxed to WORKSPACE_DIR."""

from __future__ import annotations

import ast
import math
import operator as op
import os
from collections.abc import Callable
from pathlib import Path

from langchain_core.tools import tool

WORKSPACE = Path(os.environ.get("WORKSPACE_DIR", "./workspace")).resolve()
WORKSPACE.mkdir(parents=True, exist_ok=True)

RAG_URL = os.environ.get("RAG_URL", "").rstrip("/")

_OPS = {
    ast.Add: op.add,
    ast.Sub: op.sub,
    ast.Mult: op.mul,
    ast.Div: op.truediv,
    ast.Pow: op.pow,
    ast.Mod: op.mod,
    ast.FloorDiv: op.floordiv,
    ast.USub: op.neg,
    ast.UAdd: op.pos,
}
_FUNCS: dict[str, Callable[..., float]] = {
    k: getattr(math, k)
    for k in ("sqrt", "log", "log10", "log2", "exp", "sin", "cos", "tan", "floor", "ceil", "fabs")
}
_CONSTS = {"pi": math.pi, "e": math.e}


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("exponent too large")
        return _OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS:
        return _FUNCS[node.func.id](*[_eval(a) for a in node.args])
    if isinstance(node, ast.Name) and node.id in _CONSTS:
        return _CONSTS[node.id]
    raise ValueError(f"unsupported expression: {ast.dump(node)[:60]}")


def _safe(path: str) -> Path:
    rel = Path(path)
    if rel.parts[:1] == ("workspace",):  # models often repeat the root's name
        rel = rel.relative_to("workspace")
    p = (WORKSPACE / rel).resolve()
    if not p.is_relative_to(WORKSPACE):
        raise ValueError("path escapes workspace")
    return p


@tool
def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression, e.g. '24*1024**3 / 2**30' or 'sqrt(2)*pi'."""
    return str(_eval(ast.parse(expression, mode="eval").body))


@tool
def list_workspace() -> str:
    """List files available in the shared workspace."""
    files = [str(p.relative_to(WORKSPACE)) for p in WORKSPACE.rglob("*") if p.is_file()]
    return "\n".join(sorted(files)[:200]) or "(workspace is empty)"


@tool
def read_file(path: str) -> str:
    """Read a text file from the shared workspace (first 20k chars)."""
    return _safe(path).read_text(errors="replace")[:20000]


@tool
def write_file(path: str, content: str) -> str:
    """Write a text file into the shared workspace (e.g. code the coder produced).

    `path` is relative to the workspace root, e.g. 'main.py', not 'workspace/main.py'.
    """
    p = _safe(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content)
    return f"wrote {len(content)} chars to {path}"


@tool
def search_knowledge(query: str) -> str:
    """Search the knowledge base (Slack, Confluence, Jira, Google Drive, local docs).
    Returns the most relevant passages with [n] numbers, titles and links. Use specific queries."""
    if not RAG_URL:
        return "knowledge base not configured (RAG_URL unset)"
    import json
    import urllib.request

    req = urllib.request.Request(
        f"{RAG_URL}/search",
        data=json.dumps({"query": query, "k": 5}).encode(),
        headers={"content-type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        hits = json.loads(r.read())["hits"]
    if not hits:
        return "no matching documents"
    blocks = []
    for i, h in enumerate(hits, 1):
        where = f"{h['source']}, {h['url']}" if h["url"] else h["source"]
        blocks.append(f"[{i}] {h['title']} ({where})\n{h['text'][:1500]}")
    return "\n\n".join(blocks)


ALL_TOOLS = {
    t.name: t for t in (calculator, list_workspace, read_file, write_file, search_knowledge)
}
