#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Ask the knowledge base from the terminal.

uv run scripts/ask.py "how do I rotate the API key?"
uv run scripts/ask.py --as you@company.com "what did OPS-7 conclude?"  # with your permissions
uv run scripts/ask.py --search "BILL-503"                               # raw hits, no LLM
"""

import argparse
import json
import urllib.request


def post(url: str, body: dict, email: str | None) -> dict:
    headers = {"content-type": "application/json"}
    if email:
        headers["X-User-Email"] = email
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.loads(r.read())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--url", default="http://localhost:8300")
    ap.add_argument("--as", dest="email", help="ask as this user (permission-aware retrieval)")
    ap.add_argument("--search", action="store_true", help="show retrieved chunks only")
    args = ap.parse_args()

    if args.search:
        for i, h in enumerate(
            post(f"{args.url}/search", {"query": args.question}, args.email)["hits"], 1
        ):
            print(f"[{i}] {h['score']:+.2f}  {h['source']:<10} {h['title']}  {h['url']}")
            print("     " + h["text"][:200].replace("\n", " ") + "\n")
        return
    r = post(f"{args.url}/ask", {"question": args.question}, args.email)
    print(r["answer"] + "\n")
    for i, h in enumerate(r["sources"], 1):
        print(f"[{i}] {h['title']}  {h['url'] or h['source']}")


if __name__ == "__main__":
    main()
