"""Retrieval evaluation: is the right document in the top k

    uv run python -m knowledge.evaluate rag/eval/questions.jsonl

Each line: {"question": "...", "expected": ["local:runbooks/billing.md", ...]}
(expected = doc ids; see /search output for ids). Reports:
    recall@k  share of questions where an expected doc appears in the top k
    MRR       mean of 1/rank of the first expected doc (1.0 = always first)
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from pathlib import Path

import httpx


def evaluate(questions: list[dict], search: Callable[[str, int], list[dict]], k: int = 6) -> dict:
    rows, hits_at_k, rr = [], 0, 0.0
    for q in questions:
        ranked = [h["doc_id"] for h in search(q["question"], k)]
        expected = set(q["expected"])
        rank = next((i for i, d in enumerate(ranked, 1) if d in expected), None)
        hits_at_k += rank is not None
        rr += 1 / rank if rank else 0
        rows.append((q["question"][:60], rank))
    n = max(len(questions), 1)
    return {"n": len(questions), "recall_at_k": hits_at_k / n, "mrr": rr / n, "k": k, "rows": rows}


def main() -> None:
    path = sys.argv[1] if len(sys.argv) > 1 else "rag/eval/questions.jsonl"
    url = "http://localhost:8300/search"
    qs = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]

    def search(q: str, k: int) -> list[dict]:
        return httpx.post(url, json={"query": q, "k": k}, timeout=60).json()["hits"]

    res = evaluate(qs, search)
    for question, rank in res["rows"]:
        print(f"{'✓' if rank else '✗'} rank={rank or '-':<3} {question}")
    print(
        f"\nrecall@{res['k']} = {res['recall_at_k']:.0%}   MRR = {res['mrr']:.2f}   (n={res['n']})"
    )


if __name__ == "__main__":
    main()
