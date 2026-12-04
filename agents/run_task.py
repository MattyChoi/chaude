#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""CLI: send a task to the swarm service and stream progress.

uv run agents/run_task.py "Design a Redis-backed rate limiter in Python and estimate
memory for 1M users"
"""

import json
import sys
import urllib.request

URL = "http://localhost:8200/run?stream=true"


def main() -> None:
    task = (
        " ".join(sys.argv[1:])
        or "Explain speculative decoding and estimate the speedup at 70% \
            acceptance with 3 draft tokens."
    )
    req = urllib.request.Request(
        URL, data=json.dumps({"task": task}).encode(), headers={"content-type": "application/json"}
    )
    final = None
    with urllib.request.urlopen(req, timeout=3600) as r:
        for line in r:
            ev = json.loads(line)
            if "error" in ev:
                sys.exit(f"error: {ev['error']}")
            for node, upd in ev.items():
                if node == "planner":
                    for s in upd["subtasks"]:
                        print(f"[plan] #{s['id']} {s['role']}: {s['instruction']}")
                elif node == "worker":
                    for res in upd["results"]:
                        print(f"[done] worker #{res['id']} ({res['role']})")
                elif node == "synthesizer":
                    print("[synth] draft ready")
                elif node == "critic":
                    if upd.get("final"):
                        final = upd["final"]
                        print("[critic] approved")
                    else:
                        print(f"[critic] revise: {upd.get('feedback', '')[:200]}")
    print("\n" + "=" * 80 + "\n")
    print(final)


if __name__ == "__main__":
    main()
