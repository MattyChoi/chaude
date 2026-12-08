"""Retrieval: hybrid search -> permission filter -> rerank -> diversify.

    query ──┬─ dense vector  ──► top-N by meaning ──┐
            └─ BM25 vector   ──► top-N by keywords ─┴─► RRF fusion (inside Qdrant,
                                                        ACL filter applied to both)
                                                        │
                    cross-encoder rerank (CPU) ◄────────┘
                                │
                    per-document cap + score floor ──► top-k hits

Reciprocal Rank Fusion merges two ranked lists using only ranks (1/(60+rank)), so
dense and BM25 scores never need to be on the same scale.
"""

from __future__ import annotations

import time

from qdrant_client import QdrantClient, models

from rag.knowledge.embedding import Embedder, Reranker
from rag.knowledge.index import DENSE, SPARSE
from rag.knowledge.metrics import RETRIEVE_SECONDS, RETRIEVED
from rag.knowledge.models import Hit


def acl_filter(principals: list[str], sources: list[str] | None = None) -> models.Filter | None:
    must: list[models.Condition] = []
    if "*" not in principals:  # "*" = admin / single-user mode: no ACL restriction
        must.append(
            models.FieldCondition(
                key="acl", match=models.MatchAny(any=sorted(set(principals) | {"public"}))
            )
        )
    if sources:
        must.append(models.FieldCondition(key="source", match=models.MatchAny(any=sources)))
    return models.Filter(must=must) if must else None


class Retriever:
    def __init__(
        self,
        client: QdrantClient,
        collection: str,
        embedder: Embedder,
        reranker: Reranker | None,
        candidates: int = 40,
        per_doc_cap: int = 2,
        min_rerank_score: float = -6.0,
    ) -> None:
        self.client, self.collection = client, collection
        self.embedder, self.reranker = embedder, reranker
        self.candidates, self.per_doc_cap, self.min_rerank_score = (
            candidates,
            per_doc_cap,
            min_rerank_score,
        )

    def search(
        self, query: str, principals: list[str], k: int = 6, sources: list[str] | None = None
    ) -> list[Hit]:
        t0 = time.perf_counter()
        flt = acl_filter(principals, sources)
        res = self.client.query_points(
            self.collection,
            prefetch=[
                models.Prefetch(
                    query=self.embedder.dense_query(query),
                    using=DENSE,
                    limit=self.candidates,
                    filter=flt,
                ),
                models.Prefetch(
                    query=self.embedder.sparse_query(query),
                    using=SPARSE,
                    limit=self.candidates,
                    filter=flt,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=self.candidates,
            with_payload=True,
        ).points
        RETRIEVE_SECONDS.labels("hybrid").observe(time.perf_counter() - t0)

        hits = [
            Hit(
                chunk_id=str(p.id),
                doc_id=p.payload["doc_id"],
                source=p.payload["source"],
                title=p.payload.get("title", ""),
                url=p.payload.get("url", ""),
                section=p.payload.get("section", ""),
                text=p.payload.get("text", ""),
                score=float(p.score),
                updated_at=p.payload.get("updated_at", ""),
            )
            for p in res
            if p.payload
        ]
        if self.reranker and hits:
            t1 = time.perf_counter()
            scores = self.reranker.scores(query, [f"{h.title}\n{h.text}" for h in hits])
            for h, s in zip(hits, scores, strict=True):
                h.score = s
            hits = [
                h
                for h in sorted(hits, key=lambda h: h.score, reverse=True)
                if h.score >= self.min_rerank_score
            ]
            RETRIEVE_SECONDS.labels("rerank").observe(time.perf_counter() - t1)

        # diversity: at most N chunks per document, so one long doc can't crowd out the rest
        out, per_doc = [], {}
        for h in hits:
            if per_doc.get(h.doc_id, 0) < self.per_doc_cap:
                out.append(h)
                per_doc[h.doc_id] = per_doc.get(h.doc_id, 0) + 1
            if len(out) == k:
                break
        RETRIEVED.observe(len(out))
        return out
