"""schedule_task / list_schedules / cancel_schedule, plus the scheduler that fires them.

Schedules live in AGENT_STATE_DIR/schedules.json so they survive restarts and you can read
or edit them by hand. agents/server.py starts the scheduler with a callback that launches a
normal (unattended) swarm run for each firing.

Every agents process shares the file, so changes to it hold a Redis lock (schedules:file) as
well as this process's thread lock; otherwise two processes adding a schedule at once could
each save their own copy and one schedule would be lost.
"""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from apscheduler.schedulers.background import (  # type: ignore[import-untyped]
    BackgroundScheduler,
)
from apscheduler.triggers.cron import CronTrigger  # type: ignore[import-untyped]
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from agents.toolkit.context import ctx_from, worker_state
from agents.toolkit.runstore import r
from agents.toolkit.tools.base import STATE_DIR

FILE = STATE_DIR / "schedules.json"
MAX_SCHEDULES = int(os.environ.get("AGENT_MAX_SCHEDULES", "20"))
TZ = os.environ.get("TZ", "UTC")
_lock = threading.Lock()  # this process's threads: the file and the running scheduler
_state: dict[str, Any] = {"scheduler": None, "fire": None}
FILE_LOCK, FILE_LOCK_TTL = "schedules:file", 10  # seconds; a change takes milliseconds


def _load() -> dict[str, dict[str, str]]:
    if not FILE.exists():
        return {}
    data: dict[str, dict[str, str]] = json.loads(FILE.read_text())
    return data


def _save(data: dict[str, dict[str, str]]) -> None:
    FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(FILE) + ".tmp")
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(FILE)  # atomic: a crash never leaves a half-written file


@contextmanager
def _changing_file() -> Iterator[None]:
    """Hold the file for a read-modify-write: the Redis lock keeps other agents processes out,
    _lock this process's other threads (including sync(), which takes only _lock). Raises
    redis.exceptions.LockError if another process holds it for FILE_LOCK_TTL seconds."""
    with r().lock(FILE_LOCK, timeout=FILE_LOCK_TTL, blocking_timeout=FILE_LOCK_TTL), _lock:
        yield


def _check_limit(data: dict[str, dict[str, str]], name: str) -> None:
    if name not in data and len(data) >= MAX_SCHEDULES:
        raise ValueError(f"limit of {MAX_SCHEDULES} schedules reached; cancel one first")


def _sync() -> None:
    """Make the running scheduler match the file."""
    sched = _state["scheduler"]
    if sched is None:
        return
    data = _load()
    for job in sched.get_jobs():
        if job.id not in data:
            job.remove()
    for name, s in data.items():
        sched.add_job(
            _state["fire"],
            CronTrigger.from_crontab(s["cron"], timezone=TZ),
            args=[s["task"], s.get("swarm", "")],  # "": the default swarm
            id=name,
            replace_existing=True,
            max_instances=1,
            coalesce=True,
        )


def start(fire: Callable[[str, str], None]) -> None:
    """fire(task, swarm) starts a run; swarm is "" for the default swarm."""
    sched = BackgroundScheduler(timezone=TZ)
    sched.start()
    _state.update(scheduler=sched, fire=fire)
    _sync()


def stop() -> None:
    """Stop firing schedules here: another process leads now (agents/server.py)."""
    with _lock:
        sched = _state["scheduler"]
        _state.update(scheduler=None, fire=None)
    if sched is not None:
        sched.shutdown(wait=False)  # a run already started keeps going


def sync() -> None:
    """Reload schedules.json into the running scheduler. The leader process calls this
    every few seconds, so schedules written by another process take effect."""
    with _lock:
        _sync()


def jobs() -> list[str]:
    sched = _state["scheduler"]
    return [] if sched is None else [j.id for j in sched.get_jobs()]


def fire_now(name: str) -> None:
    """Run a schedule's job immediately (used by tests)."""
    s = _load()[name]
    _state["scheduler"].get_job(name).func(s["task"], s.get("swarm", ""))


@tool
def schedule_task(name: str, cron: str, task: str, config: RunnableConfig) -> str:
    """Run a task on a schedule. cron is 5 fields (minute hour day month weekday), e.g.
    '0 8 * * 1-5' for 08:00 on weekdays. task is the full instruction the swarm will receive
    each time, written so it makes sense on its own. Needs the user's approval."""
    CronTrigger.from_crontab(cron, timezone=TZ)  # raises on a bad expression
    if not name.replace("-", "").replace("_", "").isalnum():
        raise ValueError("name may use letters, digits, - and _ only")
    _check_limit(_load(), name)  # fail before asking for approval; checked again below
    summary = f"'{name}' at '{cron}' ({TZ}): {task[:300]}"
    ok, why = ctx_from(config).approve("schedule_task", summary)
    if not ok:
        return f"Not scheduled: {why}."
    with _changing_file():
        data = _load()
        _check_limit(data, name)  # another schedule may have been added while we waited
        # The schedule fires in the swarm that created it ("" outside a swarm run).
        swarm = str(worker_state(config).get("swarm") or "")
        data[name] = {"cron": cron, "task": task, "swarm": swarm}
        _save(data)
        _sync()
    return f"scheduled '{name}' ({cron}, {TZ})"


@tool
def list_schedules() -> str:
    """List scheduled tasks."""
    lines = [f"{n}: {s['cron']} -> {s['task'][:120]}" for n, s in _load().items()]
    return "\n".join(lines) or "no schedules"


@tool
def cancel_schedule(name: str) -> str:
    """Delete a scheduled task by name."""
    with _changing_file():
        data = _load()
        if data.pop(name, None) is None:
            return f"no schedule named {name}"
        _save(data)
        _sync()
    return f"cancelled {name}"


SCHEDULE_TOOLS = {t.name: t for t in (schedule_task, list_schedules, cancel_schedule)}
