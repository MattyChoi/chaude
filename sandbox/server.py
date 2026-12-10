"""Code-execution sandbox for the agent swarm.

Runs model-written Python or shell commands in /workspace and returns the output.
Isolation comes from layers, none of which is enough alone:
  * the container: no internet (internal-only network), read-only root filesystem,
    non-root user, all Linux capabilities dropped, memory/CPU/process limits (compose);
  * this server: a time limit per command, per-process resource limits, a clean
    environment with no secrets, output truncation, and a cap on concurrent jobs.
"""

from __future__ import annotations

import os
import resource
import signal
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

WORKDIR = os.environ.get("SANDBOX_WORKDIR", "/workspace")
MAX_OUTPUT = int(os.environ.get("SANDBOX_MAX_OUTPUT", "20000"))
MAX_TIMEOUT = int(os.environ.get("SANDBOX_MAX_TIMEOUT", "300"))
MEMORY_MB = int(os.environ.get("SANDBOX_MEMORY_MB", "2048"))
JOBS = threading.BoundedSemaphore(int(os.environ.get("SANDBOX_MAX_JOBS", "4")))

app = FastAPI(title="agent-sandbox")


class ExecRequest(BaseModel):
    kind: Literal["python", "shell"]
    code: str = Field(max_length=200_000)
    timeout: int = Field(default=60, ge=1)


def _limits(timeout: int) -> Callable[[], None]:
    def apply() -> None:
        resource.setrlimit(resource.RLIMIT_CPU, (timeout + 1, timeout + 1))
        resource.setrlimit(resource.RLIMIT_AS, (MEMORY_MB * 2**20, MEMORY_MB * 2**20))
        resource.setrlimit(resource.RLIMIT_FSIZE, (100 * 2**20, 100 * 2**20))  # files <= 100 MB
        resource.setrlimit(resource.RLIMIT_NOFILE, (256, 256))

    return apply


def _clip(text: str) -> str:
    if len(text) <= MAX_OUTPUT:
        return text
    return text[:MAX_OUTPUT] + f"\n... ({len(text) - MAX_OUTPUT} chars cut)"


def run(kind: str, code: str, timeout: int) -> dict[str, Any]:
    timeout = min(timeout, MAX_TIMEOUT)
    env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": "/tmp",
        "MPLBACKEND": "Agg",
        "PYTHONUNBUFFERED": "1",
        "LANG": "C.UTF-8",
    }
    suffix = ".py" if kind == "python" else ".sh"
    with tempfile.NamedTemporaryFile("w", suffix=suffix, delete=False) as f:
        f.write(code)
    script = Path(f.name)
    cmd = ["python", str(script)] if kind == "python" else ["bash", str(script)]
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        cwd=WORKDIR,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
        preexec_fn=_limits(timeout),
    )
    try:
        out, err = proc.communicate(timeout=timeout)
        timed_out = False
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)  # the whole process group, including children
        out, err = proc.communicate()
        timed_out = True
    finally:
        script.unlink(missing_ok=True)
    return {
        "exit_code": proc.returncode,
        "stdout": _clip(out),
        "stderr": _clip(err),
        "timed_out": timed_out,
        "seconds": round(time.perf_counter() - t0, 2),
    }


@app.post("/exec")
def exec_code(req: ExecRequest) -> dict[str, Any]:
    if not JOBS.acquire(timeout=30):
        raise HTTPException(429, "sandbox busy, try again")
    try:
        return run(req.kind, req.code, req.timeout)
    finally:
        JOBS.release()


@app.get("/health")
def health() -> dict[str, bool]:
    return {"ok": True}
