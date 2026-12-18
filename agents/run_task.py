#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""CLI: start an interactive swarm run, show progress, and answer its questions.

uv run agents/run_task.py "Design a Redis-backed rate limiter in Python and estimate
memory for 1M users"

When a worker calls ask_user, or a tool needs approval, the question appears here and your
typed answer is sent back to the run.
"""

import json
import sys
import time
import urllib.request
from typing import Any

BASE = "http://localhost:8200"


def call(method: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
    req = urllib.request.Request(
        BASE + path,
        method=method,
        headers={"content-type": "application/json"},
        data=json.dumps(body).encode() if body is not None else None,
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        data: dict[str, Any] = json.loads(r.read())
        return data


def show(ev: dict[str, Any]) -> None:
    if ev["kind"] == "tool":
        print(f"  [{ev['node']}] {ev['tool']} ({ev['status']})")
    elif ev["kind"] == "delegate":
        print(f"  [delegate] {ev['role']}: {ev['instruction']}")
    elif ev["kind"] == "todos":
        print("  [todos] " + "; ".join(f"{t['status']}: {t['content']}" for t in ev["todos"]))


def main() -> None:
    task = (
        " ".join(sys.argv[1:])
        or "Explain speculative decoding and estimate the speedup at 70% acceptance with 3 "
        "draft tokens."
    )
    run_id = call("POST", "/runs", {"task": task})["run_id"]
    print(f"run {run_id} started\n")
    since, answered = "0-0", set()  # a Redis stream id
    while True:
        s = call("GET", f"/runs/{run_id}?since={since}")
        for ev in s["events"]:
            show(ev)
        since = s["next_since"]
        for q in s["questions"]:
            if q["id"] in answered:
                continue
            print(f"\n?? {q['text']}")
            call("POST", f"/runs/{run_id}/answer", {"question_id": q["id"], "answer": input("> ")})
            answered.add(q["id"])
        if s["status"] != "running":
            break
        time.sleep(2)
    result = s["result"] or {}
    if "error" in result:
        sys.exit(f"error: {result['error']}")
    print("\n" + "=" * 80 + "\n")
    print(result.get("final"))


if __name__ == "__main__":
    main()
