"""Ingestion: connectors -> chunk -> embed -> index, incrementally, on a schedule.

    python -m rag.knowledge.ingest --once         # one sync of every enabled source
    python -m rag.knowledge.ingest --once --full  # ignore checkpoints, re-read everything
    python -m rag.knowledge.ingest --loop         # sync every RAG_SYNC_INTERVAL s (the container)

Incremental sync has three layers, as in production pipelines:
    1. Checkpoint per source ("give me what changed since T") keeps API calls cheap.
    2. Content hash per document skips re-embedding when nothing indexable changed
        (e.g. a Jira issue whose only change was a watcher).
    3. Reconciliation removes documents that no longer exist at the source.

A failure in one source never blocks the others, and its checkpoint isn't advanced.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from rag.knowledge.chunking import chunk_document
from rag.knowledge.connectors import Connector
from rag.knowledge.index import Index
from rag.knowledge.metrics import CHUNKS, DOCS, INDEX_SIZE, LAST_SYNC, SYNC_SECONDS

log = logging.getLogger("rag.ingest")
SAFETY = timedelta(
    minutes=5
)  # re-read a small overlap: clocks skew, APIs are eventually consistent


class State:
    """Per-source checkpoints in a small JSON file (kept in a Docker volume)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.data = json.loads(path.read_text()) if path.exists() else {}

    def since(self, source: str) -> datetime | None:
        v = self.data.get(source)
        return datetime.fromisoformat(v) - SAFETY if v else None

    def mark(self, source: str, when: datetime) -> None:
        self.data[source] = when.isoformat()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.data, indent=2))
        tmp.replace(self.path)  # atomic: a crash never leaves a half-written checkpoint


def sync_source(
    conn: Connector,
    index: Index,
    state: State,
    chunk_tokens: int = 350,
    overlap: int = 50,
    full: bool = False,
) -> dict:
    started = datetime.now(UTC)
    t0 = time.perf_counter()
    stats = {"indexed": 0, "unchanged": 0, "deleted": 0, "chunks": 0, "errors": 0}
    for doc in conn.fetch(None if full else state.since(conn.name)):
        try:
            if index.stored_hash(doc.id) == doc.content_hash:
                stats["unchanged"] += 1
                DOCS.labels(conn.name, "unchanged").inc()
                continue
            chunks = chunk_document(doc, chunk_tokens, overlap)
            n = index.upsert(doc, chunks) if chunks else 0
            stats["indexed"] += 1
            stats["chunks"] += n
            DOCS.labels(conn.name, "indexed").inc()
            CHUNKS.labels(conn.name).inc(n)
        except Exception:  # one bad document must not stop the sync
            stats["errors"] += 1
            DOCS.labels(conn.name, "error").inc()
            log.exception("failed to index %s", doc.id)

    current = conn.all_ids()
    if current is not None:  # reconcile deletions where the source can enumerate cheaply
        for gone in index.doc_ids(conn.name) - current:
            index.delete(gone)
            stats["deleted"] += 1
            DOCS.labels(conn.name, "deleted").inc()

    if stats["errors"] == 0:
        state.mark(conn.name, started)
        LAST_SYNC.labels(conn.name).set(time.time())
    SYNC_SECONDS.labels(conn.name).observe(time.perf_counter() - t0)
    INDEX_SIZE.set(index.count())
    log.info("%s: %s", conn.name, stats)
    return stats


def run_all(connectors: list[Connector], index: Index, state: State, **kw: Any) -> dict:
    results = {}
    for conn in connectors:
        try:
            results[conn.name] = sync_source(conn, index, state, **kw)
        except Exception as e:  # auth errors, outages: log, keep going with other sources
            log.exception("sync failed for %s", conn.name)
            results[conn.name] = {"error": str(e)}
    return results


def main() -> None:
    from qdrant_client import QdrantClient

    from .config import Settings
    from .connectors import enabled_connectors
    from .embedding import FastEmbedder

    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--loop", action="store_true")
    ap.add_argument("--full", action="store_true", help="ignore checkpoints")
    ap.add_argument("--source", help="only this connector (local, slack, confluence, jira, gdrive)")
    ap.add_argument("--metrics-port", type=int, default=8301)
    args = ap.parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )

    s = Settings()
    index = Index(
        QdrantClient(url=s.qdrant_url),
        s.collection,
        FastEmbedder(s.dense_model, s.sparse_model, s.model_cache),
    )
    index.ensure()
    state = State(Path(s.state_dir) / "checkpoints.json")
    conns = [c for c in enabled_connectors() if not args.source or c.name == args.source]
    log.info("enabled connectors: %s", [c.name for c in conns])

    if args.loop:
        from prometheus_client import start_http_server

        start_http_server(args.metrics_port)
        while True:
            run_all(
                conns,
                index,
                state,
                chunk_tokens=s.chunk_tokens,
                overlap=s.chunk_overlap,
                full=args.full,
            )
            args.full = False
            time.sleep(s.sync_interval_s)
    else:
        print(
            json.dumps(
                run_all(
                    conns,
                    index,
                    state,
                    chunk_tokens=s.chunk_tokens,
                    overlap=s.chunk_overlap,
                    full=args.full,
                ),
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
