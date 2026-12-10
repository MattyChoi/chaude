"""Safe tools for workers. File access is sandboxed to WORKSPACE_DIR.

Claude-style tools here: precise edits, file search, PDFs and images, a todo list, asking
the user, long-term memory and skills. Tools that need other services live in their own
modules (sandbox_tools, web, browser_tools, scheduler, mcp_tools).
"""

from __future__ import annotations

import ast
import base64
import fnmatch
import math
import mimetypes
import operator as op
import os
import re
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from agents.swarm.context import ctx_from

_REPO = Path(__file__).resolve().parents[2]
WORKSPACE = Path(os.environ.get("WORKSPACE_DIR", _REPO / "workspace")).resolve()
WORKSPACE = Path(os.environ.get("WORKSPACE_DIR", "./workspace")).resolve()
WORKSPACE.mkdir(parents=True, exist_ok=True)
# The agents' own state (memory, schedules) lives OUTSIDE the workspace: the sandbox and the
# browser can write to the workspace, and they must not be able to plant memories or schedules.
STATE_DIR = Path(os.environ.get("AGENT_STATE_DIR", _REPO / ".agent-state")).resolve()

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


# ----------------------------------------------------------- edit and search
MAX_MATCHES = 200


def _files(root: Path) -> Iterator[Path]:
    for p in sorted(root.rglob("*")):
        if p.is_file() and not any(part.startswith(".") for part in p.relative_to(WORKSPACE).parts):
            yield p


@tool
def edit_file(path: str, old_text: str, new_text: str, replace_all: bool = False) -> str:
    """Replace exact text in a workspace file. old_text must match exactly (including
    indentation) and, unless replace_all is true, exactly once. Read the file first. Use this
    instead of write_file for small changes so nothing else in the file is lost."""
    p = _safe(path)
    text = p.read_text()
    count = text.count(old_text)
    if not old_text or count == 0:
        raise ValueError("old_text not found; read the file again and copy the exact text")
    if count > 1 and not replace_all:
        raise ValueError(
            f"old_text matches {count} times; add surrounding lines or set replace_all"
        )
    p.write_text(text.replace(old_text, new_text, -1 if replace_all else 1))
    return f"replaced {count if replace_all else 1} occurrence(s) in {path}"


@tool
def find_files(pattern: str) -> str:
    """Find workspace files by glob pattern, e.g. '**/*.py' or 'reports/*.md'. Newest first."""
    hits = [
        p
        for p in _files(WORKSPACE)
        if fnmatch.fnmatch(str(p.relative_to(WORKSPACE)), pattern)
        or fnmatch.fnmatch(p.name, pattern)
    ]
    hits.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    found = [str(p.relative_to(WORKSPACE)) for p in hits[:MAX_MATCHES]]
    return "\n".join(found) or "no files match"


@tool
def grep(pattern: str, path: str = ".", glob: str = "*", ignore_case: bool = False) -> str:
    """Search file contents with a regular expression. Returns path:line: text for each match.
    Narrow with path (a folder or file) and glob (e.g. '*.py')."""
    rx = re.compile(pattern, re.IGNORECASE if ignore_case else 0)
    base = _safe(path)
    files = [base] if base.is_file() else [p for p in _files(base) if fnmatch.fnmatch(p.name, glob)]
    out: list[str] = []
    for f in files:
        try:
            lines = f.read_text(errors="strict").splitlines()
        except (UnicodeDecodeError, OSError):
            continue  # binary or unreadable
        for n, line in enumerate(lines, 1):
            if rx.search(line):
                out.append(f"{f.relative_to(WORKSPACE)}:{n}: {line[:300]}")
                if len(out) >= MAX_MATCHES:
                    return "\n".join(out) + f"\n(stopped at {MAX_MATCHES} matches; narrow it)"
    return "\n".join(out) or "no matches"


# ------------------------------------------------------------ PDFs and images
@tool
def read_pdf(path: str, pages: str = "1-10") -> str:
    """Extract text from a PDF in the workspace. pages is a range like '1-5' or '3'."""
    from pypdf import PdfReader

    reader = PdfReader(str(_safe(path)))
    first, _, last = pages.partition("-")
    lo, hi = int(first), int(last or first)
    if hi - lo > 49:
        raise ValueError("read at most 50 pages per call")
    parts = []
    for i in range(lo - 1, min(hi, len(reader.pages))):
        text = reader.pages[i].extract_text() or "(no text layer: scanned page)"
        parts.append(f"--- page {i + 1} ---\n{text}")
    return f"{len(reader.pages)} pages total\n" + "\n".join(parts)[:30000]


VISION = os.environ.get("VISION_ENABLED", "false").lower() == "true"
IMAGE_MARKER = "__IMAGE__:"


@tool
def view_image(path: str) -> str:
    """Look at an image in the workspace (PNG, JPEG, WebP), e.g. a chart or screenshot."""
    if not VISION:
        return "vision is off: start llama-server with the model's mmproj and set VISION_ENABLED"
    p = _safe(path)
    mime = mimetypes.guess_type(p.name)[0] or ""
    if mime not in {"image/png", "image/jpeg", "image/webp", "image/gif"}:
        raise ValueError(f"not a supported image type: {mime or p.suffix}")
    if p.stat().st_size > 8 * 1024 * 1024:
        raise ValueError("image larger than 8 MB")
    # The tool loop turns this marker into an image message the model can see.
    return IMAGE_MARKER + f"data:{mime};base64," + base64.b64encode(p.read_bytes()).decode()


# ------------------------------------------------------------------ todo list
@tool
def todo_write(todos: list[dict[str, str]], config: RunnableConfig) -> str:
    """Replace the shared todo list for this run. Each item: {"content": "...", "status":
    "pending" | "in_progress" | "done", "owner": "your role"}. Use it to plan multi-step work
    and tick items off as you finish them; other workers and the lead can see it."""
    ctx = ctx_from(config)
    clean = []
    for t in todos[:50]:
        status = t.get("status", "pending")
        if status not in {"pending", "in_progress", "done"}:
            raise ValueError(f"bad status {status!r}")
        clean.append(
            {
                "content": str(t.get("content", ""))[:300],
                "status": status,
                "owner": t.get("owner", ""),
            }
        )
    with ctx.lock:
        ctx.todos = clean
    ctx.log("todos", todos=clean)
    return _render_todos(clean)


@tool
def todo_read(config: RunnableConfig) -> str:
    """Show this run's shared todo list."""
    return _render_todos(ctx_from(config).todos)


def _render_todos(todos: list[dict[str, str]]) -> str:
    mark = {"pending": "[ ]", "in_progress": "[~]", "done": "[x]"}
    lines = [
        f"{mark[t['status']]} {t['content']}" + (f" ({t['owner']})" if t["owner"] else "")
        for t in todos
    ]
    return "\n".join(lines) or "(no todos)"


# ----------------------------------------------------------------- ask the user
@tool
def ask_user(question: str, config: RunnableConfig) -> str:
    """Ask the person who started this run a clarifying question and wait for the answer.
    Use only when a wrong guess would waste the whole task. Ask one specific question."""
    answer = ctx_from(config).ask(question)
    if answer is None:
        return (
            "No answer available. Proceed with your most reasonable assumption and state it "
            "in your result."
        )
    return f"User answered: {answer}"


# --------------------------------------------------------------------- memory
MEMORY_FILE = STATE_DIR / "MEMORY.md"
MEMORY_PROMPT_LINES = 40


def memory_snippet() -> str:
    """The newest memories, added to every worker's system prompt (like a CLAUDE.md file)."""
    if not MEMORY_FILE.exists():
        return ""
    lines = [ln for ln in MEMORY_FILE.read_text().splitlines() if ln.startswith("- ")]
    return "\n".join(lines[-MEMORY_PROMPT_LINES:])


@tool
def remember(fact: str) -> str:
    """Save a durable fact for future runs: a user preference, a decision, a project convention.
    One short sentence. Never store secrets or personal data."""
    fact = " ".join(fact.split())[:300]
    if re.search(r"(?i)(api[_-]?key|password|secret|token)\s*[:=]", fact):
        raise ValueError("refusing to store something that looks like a secret")
    MEMORY_FILE.parent.mkdir(parents=True, exist_ok=True)
    with MEMORY_FILE.open("a") as f:
        f.write(f"- {fact} _(saved {datetime.now(UTC):%Y-%m-%d})_\n")
    return "saved"


@tool
def recall(query: str) -> str:
    """Search saved memories by keywords."""
    if not MEMORY_FILE.exists():
        return "no memories yet"
    words = {w for w in re.findall(r"\w+", query.lower()) if len(w) > 2}
    scored = []
    for line in MEMORY_FILE.read_text().splitlines():
        score = sum(w in line.lower() for w in words)
        if score:
            scored.append((score, line))
    scored.sort(key=lambda s: -s[0])
    return "\n".join(line for _, line in scored[:15]) or "nothing relevant remembered"


# --------------------------------------------------------------------- skills
SKILLS_DIR = Path(os.environ.get("SKILLS_DIR", _REPO / "skills")).resolve()


def _skills() -> dict[str, tuple[str, Path]]:
    found = {}
    for f in sorted(SKILLS_DIR.glob("*/SKILL.md")):
        head = f.read_text().split("---")
        meta = dict(re.findall(r"(?m)^(\w+):\s*(.+)$", head[1])) if len(head) >= 3 else {}
        found[meta.get("name", f.parent.name)] = (meta.get("description", ""), f)
    return found


def skills_snippet() -> str:
    """One line per skill for the system prompt; the full text loads only on demand."""
    return "\n".join(f"- {name}: {desc}" for name, (desc, _) in _skills().items())


@tool
def load_skill(name: str) -> str:
    """Load the full instructions of a skill listed in your system prompt before doing that
    kind of task."""
    skills = _skills()
    if name not in skills:
        return f"unknown skill; available: {', '.join(skills) or 'none'}"
    return skills[name][1].read_text().split("---", 2)[-1].strip()


BASE_TOOLS = {
    t.name: t
    for t in (
        calculator,
        list_workspace,
        read_file,
        write_file,
        search_knowledge,
        edit_file,
        find_files,
        grep,
        read_pdf,
        view_image,
        todo_write,
        todo_read,
        ask_user,
        remember,
        recall,
        load_skill,
    )
}
