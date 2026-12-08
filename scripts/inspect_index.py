#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Look inside the Qdrant knowledge index: which documents are there, and their chunks.

uv run scripts/inspect_index.py                         # every document: chunks, source, ACL
uv run scripts/inspect_index.py docs --source gdrive    # only one connector's documents
uv run scripts/inspect_index.py chunks local:Resume.pdf # every chunk of one document, in order
uv run scripts/inspect_index.py grep "kubernetes"       # chunks whose text contains a string
uv run scripts/inspect_index.py stats                   # totals per source

Add --json to any command for raw payloads. Reads Qdrant's REST API directly
(localhost:6333, exposed by compose), so rag-api doesn't need to be running and
ACLs are not applied: you see everything.
"""

from __future__ import annotations

import argparse
import json
import sys
import textwrap
import urllib.error
import urllib.request
from collections import defaultdict
from collections.abc import Iterator


class Qdrant:
    def __init__(self, url: str, collection: str) -> None:
        self.base = f"{url.rstrip('/')}/collections/{collection}"

    def _post(self, path: str, body: dict) -> dict:
        req = urllib.request.Request(
            f"{self.base}/{path}",
            data=json.dumps(body).encode(),
            headers={"content-type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read())["result"]
        except urllib.error.HTTPError as e:
            sys.exit(f"Qdrant error {e.code}: {e.read().decode()[:300]}")
        except urllib.error.URLError as e:
            sys.exit(f"cannot reach Qdrant at {self.base} ({e.reason}); is `make rag` up?")

    def scroll(self, flt: dict | None = None, fields: list[str] | bool = True) -> Iterator[dict]:
        """Every matching point's payload, paging through the whole collection."""
        offset = None
        while True:
            body: dict = {"limit": 256, "with_payload": fields, "with_vector": False}
            if flt:
                body["filter"] = flt
            if offset is not None:
                body["offset"] = offset
            res = self._post("points/scroll", body)
            for p in res["points"]:
                yield {"point_id": p["id"], **(p.get("payload") or {})}
            offset = res.get("next_page_offset")
            if offset is None:
                return


def bold(s: str) -> str:
    return f"\033[1m{s}\033[0m" if sys.stdout.isatty() else s


def match(key: str, value: str) -> dict:
    return {"must": [{"key": key, "match": {"value": value}}]}


def documents(q: Qdrant, source: str | None) -> list[dict]:
    """Group chunks into one row per doc_id."""
    fields = ["doc_id", "source", "title", "url", "acl", "updated_at", "content_hash"]
    docs: dict[str, dict] = {}
    counts: dict[str, int] = defaultdict(int)
    for p in q.scroll(match("source", source) if source else None, fields):
        counts[p["doc_id"]] += 1
        docs.setdefault(p["doc_id"], {k: p.get(k) for k in fields})
    rows = [{**d, "chunks": counts[i]} for i, d in docs.items()]
    return sorted(rows, key=lambda d: (d["source"] or "", d["doc_id"]))


def print_chunk(p: dict, width: int, full: bool) -> None:
    head = f"#{p.get('chunk_index')}  {p.get('doc_id')}"
    if p.get("section"):
        head += f"  > {p['section']}"
    print(f"{bold(head)}  ({len(p.get('text', ''))} chars, point {p['point_id']})")
    text = p.get("text", "")
    if not full and len(text) > width * 4:
        text = text[: width * 4] + " …"
    for para in text.splitlines() or [""]:
        print(textwrap.indent(textwrap.fill(para, width) if para else "", "    "))
    print()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--url", default="http://localhost:6333")
    ap.add_argument("--collection", default="knowledge")
    ap.add_argument("--json", action="store_true", help="print raw JSON instead of a table")
    sub = ap.add_subparsers(dest="cmd")
    d = sub.add_parser("docs", help="list documents (default)")
    d.add_argument("--source", help="local, gdrive, slack, confluence, jira")
    c = sub.add_parser("chunks", help="show every chunk of one document")
    c.add_argument("doc_id")
    c.add_argument("--full", action="store_true", help="don't truncate long chunks")
    g = sub.add_parser("grep", help="chunks whose text contains a string (case-insensitive)")
    g.add_argument("pattern")
    g.add_argument("--source")
    g.add_argument("--full", action="store_true")
    sub.add_parser("stats", help="document and chunk totals per source")
    args = ap.parse_args()
    q, width = Qdrant(args.url, args.collection), 96

    if args.cmd in (None, "docs"):
        rows = documents(q, getattr(args, "source", None))
        if args.json:
            print(json.dumps(rows, indent=2))
            return
        for r in rows:
            print(bold(r["doc_id"]))
            print(f"    {r['chunks']} chunks · {r['source']} · updated {r['updated_at']}")
            print(f"    title: {r['title']}")
            print(f"    acl:   {', '.join(r['acl'] or [])}")
            if r["url"]:
                print(f"    url:   {r['url']}")
        print(f"\n{len(rows)} documents, {sum(r['chunks'] for r in rows)} chunks")

    elif args.cmd == "chunks":
        pts = sorted(q.scroll(match("doc_id", args.doc_id)), key=lambda p: p["chunk_index"])
        if not pts:
            sys.exit(f"no chunks for doc_id {args.doc_id!r} (run `docs` to list ids)")
        if args.json:
            print(json.dumps(pts, indent=2))
            return
        first = pts[0]
        print(f"{first['title']}  [{first['source']}]  acl: {', '.join(first['acl'])}\n")
        for p in pts:
            print_chunk(p, width, args.full)

    elif args.cmd == "grep":
        needle = args.pattern.lower()
        flt = match("source", args.source) if args.source else None
        hits = [p for p in q.scroll(flt) if needle in p.get("text", "").lower()]
        hits.sort(key=lambda p: (p["doc_id"], p["chunk_index"]))
        if args.json:
            print(json.dumps(hits, indent=2))
            return
        for p in hits:
            print_chunk(p, width, args.full)
        print(f"{len(hits)} matching chunks")

    elif args.cmd == "stats":
        doc_ids: dict[str, set[str]] = defaultdict(set)
        chunks: dict[str, int] = defaultdict(int)
        for p in q.scroll(fields=["doc_id", "source"]):
            doc_ids[p["source"]].add(p["doc_id"])
            chunks[p["source"]] += 1
        out = {s: {"docs": len(ids), "chunks": chunks[s]} for s, ids in doc_ids.items()}
        if args.json:
            print(json.dumps(out, indent=2))
            return
        print(f"{'source':<12}{'docs':>8}{'chunks':>10}")
        for s, v in sorted(out.items()):
            print(f"{s:<12}{v['docs']:>8}{v['chunks']:>10}")


if __name__ == "__main__":
    main()
