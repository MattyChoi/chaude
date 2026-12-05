#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""
Benchmark decode speed + speculative acceptance through the stack.

    uv run scripts/bench.py                       # 5 prompts against :11434
    uv run scripts/bench.py --runs 3 --max-tokens 512

Compare spec decoding on/off:
    SPEC_TYPE=none      docker compose up -d llama-server && uv run scripts/bench.py
    SPEC_TYPE=draft-mtp docker compose up -d llama-server && uv run scripts/bench.py
"""

import argparse
import json
import statistics
import time
import urllib.request

PROMPTS = [
    "Write a Python function that parses an nginx access log line into a dict. Include type hints.",
    "Explain how a B-tree differs from a binary search tree, in about 200 words.",
    (
        "Refactor this to be async:\n\ndef fetch_all(urls):\n    out = []\n"
        "    for u in urls:\n        out.append(requests.get(u).text)\n    return out"
    ),
    "List 10 practical tips for reducing Docker image size, one line each.",
    "Write a SQL query that returns the top 3 customers by revenue per month "
    "from orders(customer_id, amount, created_at).",
]


def run(url: str, prompt: str, max_tokens: int) -> dict:
    body = {
        "model": "bench",
        "max_tokens": max_tokens,
        "temperature": 0.6,
        "stream": False,
        "messages": [{"role": "user", "content": prompt}],
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"content-type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as r:
        j = json.loads(r.read())
    wall = time.perf_counter() - t0
    t = j.get("timings", {})
    return {
        "wall": wall,
        "tps": t.get("predicted_per_second", 0),
        "n": t.get("predicted_n", 0),
        "prefill_tps": t.get("prompt_per_second", 0),
        "draft": t.get("draft_n", 0),
        "accepted": t.get("draft_n_accepted", 0),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:11434")
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--max-tokens", type=int, default=400)
    a = ap.parse_args()

    run(a.url, "Say hi.", 8)  # warm-up
    rows = []
    for _ in range(a.runs):
        for p in PROMPTS:
            r = run(a.url, p, a.max_tokens)
            rows.append(r)
            acc = f"{r['accepted'] / r['draft']:.0%}" if r["draft"] else "n/a"
            print(f"{r['tps']:6.1f} tok/s  {r['n']:4d} tok  accept {acc:>4}  | {p[:50]!r}")
    tps = [r["tps"] for r in rows]
    d, ac = sum(r["draft"] for r in rows), sum(r["accepted"] for r in rows)
    print("-" * 72)
    print(
        f"decode tok/s  median {statistics.median(tps):.1f}  min {min(tps):.1f}  max {max(tps):.1f}"
    )
    print(f"prefill tok/s median {statistics.median(r['prefill_tps'] for r in rows):.0f}")
    print(f"draft acceptance {ac / d:.1%} ({ac}/{d})" if d else "speculative decoding: inactive")


if __name__ == "__main__":
    main()
