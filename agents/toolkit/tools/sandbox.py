"""run_python / run_shell: execute code in the sandbox service, never in this process."""

from __future__ import annotations

import os

import httpx
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from agents.toolkit.context import ctx_from

SANDBOX_URL = os.environ.get("SANDBOX_URL", "").rstrip("/")


def _exec(kind: str, code: str, timeout: int, config: RunnableConfig) -> str:
    if not SANDBOX_URL:
        return "sandbox not configured (SANDBOX_URL unset)"
    ok, why = ctx_from(config).approve(f"run_{kind}", code[:500])
    if not ok:
        return f"Not run: {why}."
    r = httpx.post(
        f"{SANDBOX_URL}/exec",
        json={"kind": kind, "code": code, "timeout": timeout},
        timeout=timeout + 30,
    )
    r.raise_for_status()
    d = r.json()
    status = "TIMED OUT" if d["timed_out"] else f"exit code {d['exit_code']}"
    parts = [f"{status} after {d['seconds']}s"]
    if d["stdout"]:
        parts.append("stdout:\n" + d["stdout"])
    if d["stderr"]:
        parts.append("stderr:\n" + d["stderr"])
    return "\n".join(parts)


@tool
def run_python(code: str, config: RunnableConfig, timeout: int = 60) -> str:
    """Run a Python script in an isolated sandbox whose working directory is the shared
    workspace. No internet. numpy, pandas, matplotlib and pytest are installed. Print what you
    need to see; save charts with plt.savefig('name.png'). Use it to test code and to compute
    instead of guessing."""
    return _exec("python", code, timeout, config)


@tool
def run_shell(command: str, config: RunnableConfig, timeout: int = 60) -> str:
    """Run a bash command in the same isolated sandbox (e.g. 'python -m pytest -q', 'ls -la',
    'wc -l *.csv'). No internet, no package installs, no access outside the workspace."""
    return _exec("shell", command, timeout, config)


SANDBOX_TOOLS = {t.name: t for t in (run_python, run_shell)}
