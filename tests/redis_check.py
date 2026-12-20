"""Checks for run state in Redis: shared state, questions across processes,
atomic counters, lost runs, checkpoint resume, the GPU slot and the scheduler leader.

Needs Redis 8.12 (docker-compose.yml's version) at REDIS_URL. tests/test_redis.py runs this
file in its own process with a throwaway container from tests/conftest.py; to run it by hand:

    docker run -d --rm --name redis-test -p 127.0.0.1:6390:6379 redis:8.12
    REDIS_URL=redis://127.0.0.1:6390/0 REDIS_FLUSH_OK=1 uv run python tests/redis_check.py
"""

# Monkeypatching module attributes (fake LLM, fake graphs) is the point of this script.
# mypy: disable-error-code="attr-defined,assignment,no-untyped-def"

from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
TMP = Path(tempfile.mkdtemp(prefix="redis-check-"))
os.environ.update(
    {
        "WORKSPACE_DIR": str(TMP / "workspace"),
        "AGENT_STATE_DIR": str(TMP / "state"),
        "MODEL_ALIAS": "qwen4",
        "AGENT_MAX_ROUNDS": "1",
        "MCP_CONFIG": str(TMP / "none.json"),
    }
)
sys.path.insert(0, str(ROOT))

from langchain_core.messages import AIMessage  # noqa: E402

from agents.swarms.research.prompts import CRITIC, PLANNER, REVIEW, SYNTH  # noqa: E402
from agents.toolkit import context  # noqa: E402
from agents.toolkit.runstore import HEARTBEAT, key, r  # noqa: E402

if os.environ.get("REDIS_FLUSH_OK") == "1":
    r().flushdb()  # a throwaway test Redis: start clean

import agents.server as server  # noqa: E402  (after the flush: it creates checkpoint indexes)
import agents.toolkit.patterns.team as graph  # noqa: E402


class Scripted:
    """Stands in for make_llm(): answers by which system prompt it was given."""

    def __init__(self, replies: dict[str, str]):
        self.replies = replies
        self.calls: list[str] = []

    def __call__(self, **_kw):
        return self

    def invoke(self, messages):
        system = messages[0].content
        names = {PLANNER: "planner", REVIEW: "review", SYNTH: "synth", CRITIC: "critic"}
        name = names[system]
        self.calls.append(name)
        return AIMessage(self.replies[name])


def wait_for(pred, what: str, timeout: float = 10) -> None:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return
        time.sleep(0.02)
    raise AssertionError(f"timed out waiting for {what}")


def checkpoint_keys(run_id: str) -> list[str]:
    """The checkpointer's keys for a run (everything with its id that isn't run:<id>...)."""
    return [k for k in r().scan_iter(match=f"*{run_id}*") if not k.startswith("run:")]


def main() -> None:
    # --------------------------------------------- state shared through Redis
    a = context.new_run("shared task", interactive=True)
    b = context.get_run(a.run_id)  # what a second process would do
    assert b is not None and b.interactive and b.task == "shared task" and b.status == "running"
    a.log("plan", subtasks=[])
    events, last = b.events_since()
    assert [e["kind"] for e in events] == ["plan"], events
    got: dict[str, Any] = {}
    reader = threading.Thread(target=lambda: got.update(r=b.events_since(last, block_ms=5000)))
    reader.start()
    time.sleep(0.2)
    a.log("phase", text="working")
    reader.join(5)
    assert [e["kind"] for e in got["r"][0]] == ["phase"], got  # the blocked read woke up
    a.set_todos([{"content": "x", "status": "done", "owner": ""}])
    assert b.todos == a.todos and b.events[-1]["kind"] == "todos"
    assert context.get_run("nope") is None
    print("ok  run state: another RunContext sees events, todos; XREAD wakes on new events")

    # --------------------------------------- questions answered by another process
    answers: list[str | None] = []
    t = threading.Thread(target=lambda: answers.append(a.ask("Which region?")))
    t.start()
    wait_for(lambda: b.pending, "the question")
    ((qid, q),) = b.pending.items()
    assert q.text == "Which region?" and q.kind == "question"
    assert b.answer(qid, "eu-west") and not b.answer(qid, "again")  # delivered exactly once
    t.join(5)
    assert answers == ["eu-west"] and not a.pending
    t = threading.Thread(target=lambda: answers.append(a.ask("Skip me?")))
    t.start()
    wait_for(lambda: b.pending, "the second question")
    assert b.skip(next(iter(b.pending)))
    t.join(5)
    assert answers[-1] is None
    context.ASK_TIMEOUT = 0.3
    assert a.ask("Nobody answers") is None and not a.pending
    context.ASK_TIMEOUT = 600
    assert context.new_run("unattended").ask("Anyone?") is None  # not interactive: no wait
    kinds = [e["kind"] for e in a.events]
    assert kinds.count("asked") == 3 and "answered" in kinds and "skipped" in kinds, kinds
    print("ok  questions: answered or skipped from another RunContext, once; timeouts return None")

    # An answer that arrives as the worker's wait times out still reaches the worker: if
    # answer() says it was delivered, ask() returns it. The proxy delivers it right after
    # BLPOP gives up, before the worker withdraws the question.
    real_r, late = context.r, context.new_run("late answer", interactive=True)
    delivered: list[bool] = []

    class AnswersAsItTimesOut:
        def __getattr__(self, name):
            return getattr(real_r(), name)

        def blpop(self, keys, timeout=0):
            got = real_r().blpop(keys, timeout=timeout)
            if got is None:  # timed out: the answer arrives now
                qid = keys[0].rsplit(":", 1)[1]
                delivered.append(context.get_run(late.run_id).answer(qid, "just in time"))
            return got

    context.r, context.ASK_TIMEOUT = AnswersAsItTimesOut, 0.2
    try:
        reply = late.ask("Still there?")
    finally:
        context.r, context.ASK_TIMEOUT = real_r, 600
    assert delivered == [True] and reply == "just in time", (delivered, reply)
    assert not late.pending
    print("ok  late answer: an answer accepted as the wait times out reaches the worker")

    # --------------------------------------------------------- atomic counter
    c = context.new_run("t")
    threads = [threading.Thread(target=c.add_delegation) for _ in range(20)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert c.delegations == 20, c.delegations
    print("ok  add_delegation: 20 concurrent increments count 20")

    # ---------------------------------------------------------- lost and claimed
    d = context.new_run("t")
    assert d.status == "running" and not d.claim()  # alive: nobody may take it
    r().delete(key(d.run_id, "alive"))  # its process died
    assert d.status == "lost"
    assert d.claim() and not d.claim()  # exactly one taker
    d.finish("done", {"final": "ok"})
    assert d.status == "done" and d.result == {"final": "ok"} and d.finished

    # Ownership: each execution beats with its own token. Once another one has claimed the run
    # (here: after this one's key expired in a Redis outage), the old one can neither beat
    # nor finish it, so it can't overwrite the new owner's result or delete its alive key.
    old = context.new_run("t")
    assert old.beat()  # its own key: renewed
    r().delete(key(old.run_id, "alive"))  # expired while Redis was unreachable
    assert old.beat()  # nobody took it meanwhile: re-taken
    r().delete(key(old.run_id, "alive"))
    new = context.get_run(old.run_id)
    assert new is not None and new.claim()
    assert not old.beat()  # taken over
    assert r().get(key(old.run_id, "alive")) == new.owner  # and left alone
    assert not old.finish("done", {"final": "stale"})
    assert old.status == "running" and old.result is None
    assert new.finish("done", {"final": "fresh"}) and new.result == {"final": "fresh"}
    assert r().ttl(key(d.run_id)) <= context.KEEP_FINISHED
    assert d.events[-1] == {**d.events[-1], "kind": "finished", "status": "done"}
    print("ok  liveness: no heartbeat reads as lost; claim() lets one process take it")

    # ----------------------------------------------- resume from a checkpoint
    plan = json.dumps(
        {
            "subtasks": [
                {"id": 1, "role": "researcher", "instruction": "A"},
                {"id": 2, "role": "analyst", "instruction": "B"},
            ]
        }
    )
    llm = Scripted(
        {
            "planner": plan,
            "review": '{"done": true}',
            "synth": "final",
            "critic": '{"approved": true}',
        }
    )
    graph.make_llm = llm
    calls: list[str] = []
    crash = {"B": True}

    def flaky_worker(role, instruction, task, run_id, depth=0, context="", swarm=""):
        calls.append(instruction)
        if crash.get(instruction):
            raise RuntimeError("process died mid-worker")
        return f"{instruction} done"

    graph.run_worker = flaky_worker
    run = context.new_run("crashy task")
    try:
        server.graph_for("research").invoke({"task": run.task}, context.run_config(run))
        raise AssertionError("the first attempt should crash")
    except RuntimeError:
        pass
    assert sorted(calls) == ["A", "B"] and llm.calls == ["planner"]
    assert checkpoint_keys(run.run_id)  # the crash left checkpoints to resume from
    r().delete(key(run.run_id, "alive"))  # as after a restart: status running, no heartbeat
    assert run.status == "lost"
    crash["B"] = False
    resumed = server.resume_lost_runs()
    assert run.run_id in resumed, resumed
    wait_for(lambda: run.status != "running", "the resumed run")
    assert run.status == "done" and run.result and run.result["final"] == "final", run.result
    assert sorted(calls) == ["A", "B", "B"], calls  # A's finished work was kept; only B re-ran
    assert llm.calls.count("planner") == 1  # the plan came from the checkpoint
    assert any(e.get("text") == "Resuming after a restart" for e in run.events)
    assert run.run_id not in server.resume_lost_runs()  # finished: nothing to resume
    # Checkpoints only matter while a run can still be resumed; a finished run's are deleted
    # so they don't fill Redis (maxmemory with noeviction: a full Redis rejects every write).
    assert not checkpoint_keys(run.run_id), checkpoint_keys(run.run_id)

    # After a restart the dead process's heartbeat lingers for up to HEARTBEAT s: the watcher
    # keeps scanning, so the run is resumed once the key expires.
    calls.clear()
    crash["B"] = True
    late = context.new_run("crash again")
    with contextlib.suppress(RuntimeError):
        server.graph_for("research").invoke({"task": late.task}, context.run_config(late))
    crash["B"] = False
    r().set(key(late.run_id, "alive"), "dead-process", px=600)  # expires during the watch
    stop = threading.Event()
    watcher = threading.Thread(target=server.watch_lost_runs, args=(stop, 0.2))
    watcher.start()
    wait_for(lambda: late.status == "done", "the watcher to resume the run")
    stop.set()
    watcher.join(5)
    assert late.result and late.result["final"] == "final", late.result
    print("ok  resume: a crashed run continues from its checkpoint; finished workers aren't redone")

    # A run whose process died before its first checkpoint (e.g. while waiting for the GPU)
    # has nothing to continue from: resuming it starts the task over.
    calls.clear()
    early = context.new_run("died before the first node finished")
    assert not checkpoint_keys(early.run_id)
    r().delete(key(early.run_id, "alive"))
    assert early.run_id in server.resume_lost_runs()
    wait_for(lambda: early.status != "running", "the restarted run")
    assert early.status == "done" and early.result, (early.status, early.result)
    assert early.result["final"] == "final", early.result
    assert sorted(calls) == ["A", "B"], calls  # planned and worked from the start
    print("ok  resume, no checkpoint yet: the run starts over instead of ending empty")

    # A run that finishes between the watcher's status check and its claim isn't resumed.
    # finish() deletes the alive key, so a plain SET NX would succeed; claim() must also see
    # that the run is no longer running. get_run is what the watcher calls in that gap.
    racer = context.new_run("finishes just in time")
    real_get_run = server.get_run

    def get_run_while_it_finishes(run_id: str):
        if run_id == racer.run_id:
            assert racer.finish("done", {"final": "the real answer"})
        return real_get_run(run_id)

    server.get_run = get_run_while_it_finishes
    try:
        assert racer.run_id not in server.resume_lost_runs()
    finally:
        server.get_run = real_get_run
    assert racer.status == "done" and racer.result == {"final": "the real answer"}
    assert not r().exists(key(racer.run_id, "alive"))  # not claimed either
    assert not any(e.get("text") == "Resuming after a restart" for e in racer.events)
    print("ok  finished in between: a run that finishes as the watcher looks isn't resumed")

    # --------------------------------------------------------------- GPU slot
    spans: list[tuple[float, float]] = []

    class SlowGraph:
        def invoke(self, inp, config=None):
            t0 = time.monotonic()
            time.sleep(0.4)
            spans.append((t0, time.monotonic()))
            return {"final": "slow", "subtasks": [], "results": []}

        def stream(self, inp, config=None, stream_mode=None):
            yield self.invoke(inp, config)

    server.GRAPHS["research"] = SlowGraph()
    first, second = context.new_run("one"), context.new_run("two")
    t1 = threading.Thread(target=server._execute, args=(first,))
    t1.start()
    time.sleep(0.1)
    t2 = threading.Thread(target=server._execute, args=(second,))
    t2.start()
    t1.join(5)
    t2.join(5)
    (_, end1), (start2, _) = sorted(spans)
    assert start2 >= end1, spans  # never on the GPU at the same time
    assert any("Waiting for the GPU" in str(e.get("text")) for e in second.events)
    assert first.status == second.status == "done"
    assert not r().exists("gpu:slot")  # released
    print("ok  GPU slot: a second team run waits for the first, and the lock is released")

    # ----------------------------------------------------------- taken over
    # A run's key is claimed by another process while it is still running (a Redis outage
    # longer than HEARTBEAT): the heartbeat notices, the run stops at its next step and leaves
    # the run record to the new owner.
    steps: list[int] = []

    class StepGraph:
        def stream(self, inp, config=None, stream_mode=None):
            for i in range(50):
                steps.append(i)
                time.sleep(0.05)
                yield {"final": f"step {i}", "subtasks": [], "results": []}

    server.GRAPHS["research"] = StepGraph()
    context.HEARTBEAT = 0.3  # beat every 0.1 s
    try:
        victim = context.new_run("long")
        out: dict[str, Any] = {}
        th = threading.Thread(target=lambda: out.update(server._execute(victim)))
        th.start()
        wait_for(lambda: len(steps) >= 3, "the run to start")
        r().set(key(victim.run_id, "alive"), "other-process:token")  # claimed elsewhere
        th.join(5)
    finally:
        context.HEARTBEAT = HEARTBEAT
    assert "taken over" in str(out.get("error")), out
    assert len(steps) < 20, len(steps)  # stopped within a few steps, not at the end
    assert victim.status == "running" and victim.result is None  # left to the new owner
    assert r().get(key(victim.run_id, "alive")) == "other-process:token"
    assert not r().exists("gpu:slot")  # released on the way out
    print("ok  taken over: a run whose key another process claimed stops and keeps its hands off")

    # The same process doesn't take a run from itself: after its key expired (a Redis outage
    # during a long step), this process's watcher skips the run it is executing, and the
    # execution's next beat takes the key back. One execution throughout.
    steps.clear()
    context.HEARTBEAT = 0.3
    try:
        mine = context.new_run("long, mine")
        th = threading.Thread(target=server._execute, args=(mine,))
        th.start()
        wait_for(lambda: len(steps) >= 3, "the run to start")
        r().delete(key(mine.run_id, "alive"))  # expired
        assert mine.run_id not in server.resume_lost_runs()
        wait_for(lambda: r().exists(key(mine.run_id, "alive")), "the next beat")
        th.join(10)
    finally:
        context.HEARTBEAT = HEARTBEAT
    assert mine.status == "done" and mine.result and mine.result["final"] == "step 49"
    assert len(steps) == 50, len(steps)  # ran once, start to end
    assert mine.run_id not in server._executing  # forgotten once it ended
    print("ok  same process: the watcher skips a run this process is executing")

    # --------------------------------------------------------- not resumable
    # POST /run returns its result over that request only, and the caller never learns the run
    # id. If the process dies, nobody can collect the result, so the run isn't resumed: the
    # watcher closes it as an error instead (which also deletes its checkpoints).
    from fastapi.testclient import TestClient

    class Quick:
        def stream(self, inp, config=None, stream_mode=None):
            yield {"final": "quick", "subtasks": [], "results": []}

    server.GRAPHS["research"] = Quick()
    before = set(r().scan_iter(match="run:*", _type="HASH"))
    sync_reply = TestClient(server.app).post("/run", json={"task": "sync call"}).json()
    assert sync_reply["final"] == "quick", sync_reply
    (sync_key,) = set(r().scan_iter(match="run:*", _type="HASH")) - before
    assert r().hget(sync_key, "resumable") == "0"
    assert not context.get_run(sync_key.split(":")[1]).resumable
    assert context.new_run("background").resumable  # /runs, chat and scheduled runs

    orphan = context.new_run("sync call that lost its process", resumable=False)
    orphan.log("plan", subtasks=[])
    r().delete(key(orphan.run_id, "alive"))  # its process died
    assert orphan.run_id not in server.resume_lost_runs()
    assert orphan.status == "error" and "restarted" in orphan.result["error"], orphan.result
    assert not any(e.get("text") == "Resuming after a restart" for e in orphan.events)
    assert orphan.run_id not in server.resume_lost_runs()  # closed once, then left alone
    print("ok  not resumable: a lost POST /run run is closed as an error, not resumed")

    # ---------------------------------------------------------- schedules file
    # Two processes add schedules at the same moment; without the Redis lock each would save
    # its own copy of schedules.json and drop the other's.
    adder = (
        "import sys, time\n"
        "from agents.toolkit.tools import scheduler\n"
        "who, start = sys.argv[1], float(sys.argv[2])\n"
        "time.sleep(max(0.0, start - time.time()))\n"
        "for i in range(8):\n"
        "    out = scheduler.schedule_task.invoke(\n"
        "        {'name': f'{who}{i}', 'cron': '0 8 * * *', 'task': 'x'})\n"
        "    assert out.startswith('scheduled'), out\n"
    )
    start = str(time.time() + 8)  # both have imported by then
    env = {**os.environ, "AGENT_APPROVAL_MODE": "auto"}
    procs = [
        subprocess.Popen([sys.executable, "-c", adder, who, start], cwd=ROOT, env=env)
        for who in ("a", "b")
    ]
    assert all(p.wait(60) == 0 for p in procs)
    saved = json.loads((TMP / "state" / "schedules.json").read_text())
    assert sorted(saved) == sorted(f"{w}{i}" for w in "ab" for i in range(8)), sorted(saved)
    assert not r().exists("schedules:file")  # released
    print("ok  schedules file: two processes adding at once lose nothing")

    # ---------------------------------------------------------- scheduler leader
    started: list[str] = []
    server.scheduler.start = lambda fire: started.append("start")
    r().delete(server.LEADER_KEY)
    stop = threading.Event()
    leaders = [threading.Thread(target=server.lead_scheduler, args=(stop,)) for _ in range(2)]
    for th in leaders:
        th.start()
    time.sleep(0.5)
    stop.set()
    for th in leaders:
        th.join(15)
    assert started == ["start"], started  # two candidates, one leader
    assert str(r().get(server.LEADER_KEY)).startswith(context.me())
    print("ok  scheduler: one leader starts APScheduler")

    # A leader that finds another process holding the key (its own expired, say after a long
    # pause) stops its scheduler, so schedules don't fire in two processes. The renewal never
    # overwrites the other process's key.
    stopped: list[str] = []
    server.scheduler.stop = lambda: stopped.append("stop")
    started.clear()
    r().delete(server.LEADER_KEY)
    stop = threading.Event()
    leader = threading.Thread(target=server.lead_scheduler, args=(stop, 0.05))
    leader.start()
    wait_for(lambda: started == ["start"], "the leader to start")
    r().set(server.LEADER_KEY, "other-process:abc123")  # took over after this one's expired
    wait_for(lambda: stopped == ["stop"], "the old leader to step down")
    assert r().get(server.LEADER_KEY) == "other-process:abc123"
    stop.set()
    leader.join(5)
    print("ok  scheduler: a leader that lost the key stops its scheduler")

    # Redis unreachable: the leader can't renew, so after most of LEADER_TTL it assumes another
    # process may have taken over and steps down. The loop survives the errors and leads again
    # once Redis is back.
    stopped.clear(), started.clear()
    r().delete(server.LEADER_KEY)
    real_server_r, server.LEADER_TTL = server.r, 0.6

    def unreachable():
        raise ConnectionError("Redis is down")

    stop = threading.Event()
    leader = threading.Thread(target=server.lead_scheduler, args=(stop, 0.05))
    leader.start()
    try:
        wait_for(lambda: started == ["start"], "the leader to start")
        server.r = unreachable
        t0 = time.monotonic()
        wait_for(lambda: stopped == ["stop"], "the leader to step down")
        assert time.monotonic() - t0 < 0.6, "it should step down before its key could expire"
        server.r = real_server_r
        r().delete(server.LEADER_KEY)
        wait_for(lambda: started == ["start", "start"], "it to lead again")
    finally:
        server.r, server.LEADER_TTL = real_server_r, 30
        stop.set()
        leader.join(5)
    print("ok  scheduler: an unreachable Redis makes the leader step down, then lead again")

    print("\nALL REDIS TESTS PASSED")


if __name__ == "__main__":
    main()
