"""Checks for running several swarms in one service: a test-only "mini" swarm next to research.

Covers registration checks, POST /runs and POST /run with a swarm, GET /swarms, the default
swarm, the per-swarm GPU slot, resume after a crash in the right swarm, schedules that fire in
the swarm that made them, delegate inside a swarm, and the swarm label on run metrics.

Needs a Redis 8 at REDIS_URL; tests/test_swarms.py runs this with the container from
tests/conftest.py.
"""

# Monkeypatching module attributes (fake LLM, fake graphs) is the point of this script.
# mypy: disable-error-code="attr-defined,assignment,no-untyped-def"

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
TMP = Path(tempfile.mkdtemp(prefix="swarms-check-"))
os.environ.update(
    {
        "WORKSPACE_DIR": str(TMP / "workspace"),
        "AGENT_STATE_DIR": str(TMP / "state"),
        "MODEL_ALIAS": "qwen4",
        "AGENT_MAX_ROUNDS": "1",
        "MCP_CONFIG": str(TMP / "none.json"),
        "AGENT_APPROVAL_MODE": "auto",
    }
)
sys.path.insert(0, str(ROOT))

from fastapi.testclient import TestClient  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402
from langchain_core.runnables import RunnableConfig  # noqa: E402
from prometheus_client import generate_latest  # noqa: E402

from agents.toolkit import context, factory  # noqa: E402
from agents.toolkit.runstore import key, r  # noqa: E402
from agents.toolkit.spec import RoleSpec, SwarmSpec  # noqa: E402

if os.environ.get("REDIS_FLUSH_OK") == "1":
    r().flushdb()  # a throwaway test Redis: start clean

import agents.server as server  # noqa: E402  (after the flush: it creates checkpoint indexes)
import agents.toolkit.patterns.team as team  # noqa: E402
from agents.toolkit.tools import scheduler  # noqa: E402
from agents.toolkit.tools.registry import REGISTRY  # noqa: E402

MINI_PROMPTS = {
    "planner": "MINI PLANNER",
    "review": "MINI REVIEW",
    "synth": "MINI SYNTH",
    "critic": "MINI CRITIC",
}
MINI = factory.register(
    SwarmSpec(
        name="mini",
        description="A one-role test swarm.",
        pattern="team",
        roles={"helper": RoleSpec("You help.", ("calculator",))},
        prompts=MINI_PROMPTS,
        core_tools=("delegate",),
        uses_gpu_slot=False,
    )
)
PLAN = json.dumps({"subtasks": [{"id": 1, "role": "helper", "instruction": "add 2+2"}]})


class Scripted:
    """Stands in for make_llm(): answers by which system prompt it was given."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.replies = {
            "MINI PLANNER": PLAN,
            "MINI REVIEW": '{"done": true}',
            "MINI SYNTH": "mini final",
            "MINI CRITIC": '{"approved": true}',
        }

    def __call__(self, **_kw):
        return self

    def invoke(self, messages):
        system = messages[0].content
        self.calls.append(system)
        return AIMessage(self.replies[system])


class EchoGraph:
    """A stand-in for the research graph: answers at once."""

    def stream(self, inp, config=None, stream_mode=None):
        yield {"final": f"research: {inp['task']}"}


def wait_for(pred, what: str, timeout: float = 10) -> None:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return
        time.sleep(0.02)
    raise AssertionError(f"timed out waiting for {what}")


def done(tc: TestClient, run_id: str) -> dict[str, Any]:
    out: dict[str, Any] = {}

    def finished() -> bool:
        out.update(tc.get(f"/runs/{run_id}").json())
        return bool(out["status"] != "running")

    wait_for(finished, f"run {run_id}")
    return out


def main() -> None:
    llm = Scripted()
    team.make_llm = llm
    worked: list[tuple[str, str, int]] = []
    crash = {"on": False}

    def fake_worker(role, instruction, task, run_id, depth=0, context="", swarm=""):
        worked.append((swarm, role, depth))
        if crash["on"]:
            raise RuntimeError("process died mid-worker")
        return "4"

    team.run_worker = fake_worker
    server.GRAPHS["research"] = EchoGraph()
    tc = TestClient(server.app)  # no `with`: the startup threads (watcher, scheduler) stay off

    # --------------------------------------------------------- registration
    bad_cases: list[tuple[dict[str, Any], str]] = [
        ({"pattern": "nope"}, "unknown pattern"),
        ({"roles": {"x": RoleSpec("p", ("no_such_tool",))}}, "unknown tools"),
        ({"roles": {}}, "at least one role"),
        ({"default_role": "ghost"}, "isn't a role"),
        ({"name": "mini"}, "registered twice"),
    ]
    base: dict[str, Any] = {
        "name": "broken",
        "description": "x",
        "pattern": "team",
        "roles": {"helper": RoleSpec("p", ("calculator",))},
        "prompts": MINI_PROMPTS,
    }
    for change, message in bad_cases:
        try:
            factory.register(SwarmSpec(**{**base, **change}))
            raise AssertionError(f"register should refuse {change}")
        except ValueError as e:
            assert message in str(e), (change, e)
    try:
        factory.build_swarm(SwarmSpec(**{**base, "prompts": {"planner": "p"}}))
        raise AssertionError("the team pattern should refuse missing prompts")
    except ValueError as e:
        assert "needs prompts" in str(e), e
    assert "broken" not in factory.SWARMS
    print("ok  register: bad patterns, tools, roles, duplicates and missing prompts fail early")

    # --------------------------------------------------------- listing and choosing
    listed = {s["name"]: s for s in tc.get("/swarms").json()}
    assert listed["research"]["default"] and listed["research"]["pattern"] == "team"
    assert listed["mini"]["roles"] == ["helper"] and not listed["mini"]["default"]
    bad = tc.post("/runs", json={"task": "x", "swarm": "nope"})
    assert bad.status_code == 400 and "mini" in bad.json()["detail"], bad.text
    assert tc.post("/run", json={"task": "x", "swarm": "nope"}).status_code == 400

    rid = tc.post("/runs", json={"task": "add 2+2", "swarm": "mini"}).json()["run_id"]
    s = done(tc, rid)
    assert s["swarm"] == "mini" and s["status"] == "done", s
    assert s["result"]["final"] == "mini final", s
    assert worked == [("mini", "helper", 0)], worked
    assert set(llm.calls) <= set(MINI_PROMPTS.values()), llm.calls  # only mini's prompts

    rid = tc.post("/runs", json={"task": "hello"}).json()["run_id"]
    s = done(tc, rid)
    assert s["swarm"] == "research" and s["result"]["final"] == "research: hello", s
    out = tc.post("/run", json={"task": "sync", "swarm": "mini"}).json()
    assert out["final"] == "mini final", out
    print("ok  /swarms lists both; /runs and /run run the named swarm; default is research")

    # --------------------------------------------------------- the GPU slot
    hog = server._gpu_lock()
    assert hog.acquire(blocking=False)  # someone else's long run holds the GPU
    try:
        quick = tc.post("/runs", json={"task": "add 2+2", "swarm": "mini"}).json()["run_id"]
        assert done(tc, quick)["status"] == "done"  # mini skips the slot
        assert not any(
            "Waiting for the GPU" in str(e.get("text")) for e in done(tc, quick)["events"]
        )
        slow = tc.post("/runs", json={"task": "wait", "swarm": "research"}).json()["run_id"]
        waiting = context.get_run(slow)
        assert waiting is not None
        wait_for(
            lambda: any("Waiting for the GPU" in str(e.get("text")) for e in waiting.events),
            "research to queue for the GPU",
        )
        time.sleep(0.3)
        assert waiting.status == "running"  # still queued behind the hog
    finally:
        hog.release()
    assert done(tc, slow)["status"] == "done"
    print("ok  GPU slot: research waits for it, a swarm with uses_gpu_slot=False doesn't")

    # --------------------------------------------------------- resume in the right swarm
    worked.clear()
    llm.calls.clear()
    crash["on"] = True
    run = context.new_run("crashy", interactive=True, swarm="mini")
    try:
        server.graph_for("mini").invoke({"task": run.task}, context.run_config(run))
        raise AssertionError("the first attempt should crash")
    except RuntimeError:
        pass
    crash["on"] = False
    r().delete(key(run.run_id, "alive"))  # as after a restart: running, no heartbeat
    assert run.status == "lost"
    assert run.run_id in server.resume_lost_runs()
    wait_for(lambda: run.status != "running", "the resumed run")
    result = run.result
    assert run.status == "done" and result and result["final"] == "mini final", result
    assert llm.calls.count("MINI PLANNER") == 1  # the plan came from the checkpoint
    assert worked == [("mini", "helper", 0), ("mini", "helper", 0)], worked
    print("ok  resume: a crashed mini run resumes with mini's graph, not research's")

    # --------------------------------------------------------- schedules
    fired: list[tuple[str, str]] = []
    scheduler.start(lambda task, swarm: fired.append((task, swarm)))
    try:
        cfg: RunnableConfig = {
            "configurable": {"run_id": run.run_id, "worker": {"active": [], "swarm": "mini"}}
        }
        out = REGISTRY["schedule_task"].invoke(
            {"name": "ping", "cron": "0 8 * * *", "task": "ping"}, config=cfg
        )
        assert out.startswith("scheduled"), out
        saved = json.loads((TMP / "state" / "schedules.json").read_text())
        assert saved["ping"]["swarm"] == "mini", saved
        legacy = {**saved, "old": {"cron": "0 9 * * *", "task": "old task"}}  # no swarm field
        (TMP / "state" / "schedules.json").write_text(json.dumps(legacy))
        scheduler.sync()
        scheduler.fire_now("ping")
        scheduler.fire_now("old")
        assert fired == [("ping", "mini"), ("old task", "")], fired
    finally:
        scheduler.stop()
    server.GRAPHS["research"] = EchoGraph()
    server._fire_scheduled("scheduled ping", "mini")
    server._fire_scheduled("scheduled old", "")
    found: dict[str, str] = {}

    def both_started() -> bool:
        for k in r().scan_iter(match="run:*", _type="HASH"):
            if k.count(":") == 1 and (t := r().hget(k, "task")) in {
                "scheduled ping",
                "scheduled old",
            }:
                found[t] = r().hget(k, "swarm") or ""
        return len(found) == 2

    wait_for(both_started, "the scheduled runs")
    assert found == {"scheduled ping": "mini", "scheduled old": "research"}, found
    print("ok  schedules: saved with their swarm, fired in it; old entries use the default")

    # --------------------------------------------------------- delegate inside a swarm
    worked.clear()
    cfg = {"configurable": {"run_id": run.run_id, "worker": {"active": [], "swarm": "mini"}}}
    refused = REGISTRY["delegate"].invoke({"role": "coder", "instruction": "x"}, config=cfg)
    assert refused == "unknown role coder; use helper", refused
    assert REGISTRY["delegate"].invoke({"role": "helper", "instruction": "x"}, config=cfg) == "4"
    assert worked == [("mini", "helper", 1)], worked
    print("ok  delegate: uses the run's own swarm and its roles")

    # --------------------------------------------------------- metrics
    text = generate_latest().decode()
    assert 'agent_runs_total{status="ok",swarm="mini"}' in text or (
        'agent_runs_total{swarm="mini",status="ok"}' in text
    ), [line for line in text.splitlines() if line.startswith("agent_runs_total")]
    assert 'agent_run_duration_seconds_count{swarm="research"}' in text
    print("ok  metrics: runs and durations carry a swarm label")

    print("\nALL SWARM TESTS PASSED")


if __name__ == "__main__":
    main()
