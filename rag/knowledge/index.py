"""Qdrant index: one point per chunk, two named vectors (dense + sparse), rich payload.

Payload fields are indexed so filters are fast: ACL filtering, per-source search,
"only docs updated after X", and delete-by-document all become index lookups.

TODO: add a versioning system so we can keep old versions of docs around for diffing, etc.
"""

from __future__ import annotations

from qdrant_client import QdrantClient, models

from rag.knowledge.embedding import Embedder
from rag.knowledge.models import Chunk, Document

DENSE, SPARSE = "dense", "bm25"


class Index:
    def __init__(self, client: QdrantClient, collection: str, embedder: Embedder) -> None:
        self.client, self.collection, self.embedder = client, collection, embedder

    def ensure(self) -> None:
        if self.client.collection_exists(self.collection):
            return
        self.client.create_collection(
            collection_name=self.collection,
            vectors_config={
                DENSE: models.VectorParams(
                    size=self.embedder.dense_dim, distance=models.Distance.COSINE
                )
            },
            # IDF modifier: Qdrant computes BM25's inverse-document-frequency itself
            sparse_vectors_config={SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF)},
        )
        for field, schema in [
            ("doc_id", models.PayloadSchemaType.KEYWORD),
            ("source", models.PayloadSchemaType.KEYWORD),
            ("acl", models.PayloadSchemaType.KEYWORD),
            ("updated_at", models.PayloadSchemaType.DATETIME),
        ]:
            self.client.create_payload_index(
                collection_name=self.collection, field_name=field, field_schema=schema
            )

    def _doc_filter(self, doc_id: str) -> models.Filter:
        return models.Filter(
            must=[models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id))]
        )

    def delete(self, doc_id: str) -> None:
        self.client.delete(
            self.collection, points_selector=models.FilterSelector(filter=self._doc_filter(doc_id))
        )

    def count(self) -> int:
        return self.client.count(self.collection, exact=True).count

    def stored_hash(self, doc_id: str) -> str | None:
        points, _ = self.client.scroll(
            self.collection,
            scroll_filter=self._doc_filter(doc_id),
            limit=1,
            with_payload=["content_hash"],
        )
        if points and points[0].payload:
            return points[0].payload.get("content_hash")
        return None

    def upsert(self, doc: Document, chunks: list[Chunk], batch: int = 64) -> int:
        """Replace all chunks of a document (delete-then-insert keeps no stale tail chunks)."""
        self.delete(doc.id)
        texts = [c.embed_text for c in chunks]
        written = 0
        for i in range(0, len(chunks), batch):
            part, text = chunks[i : i + batch], texts[i : i + batch]
            dense, sparse = self.embedder.dense(text), self.embedder.sparse(text)
            self.client.upsert(
                self.collection,
                points=[
                    models.PointStruct(
                        id=c.id,
                        vector={DENSE: d, SPARSE: s},
                        payload={
                            "doc_id": doc.id,
                            "source": doc.source,
                            "title": doc.title,
                            "url": doc.url,
                            "section": c.section,
                            "chunk_index": c.index,
                            "text": c.text,
                            "acl": doc.acl,
                            "updated_at": doc.updated_at.isoformat(),
                            "content_hash": doc.content_hash,
                            "metadata": doc.metadata,
                        },
                    )
                    for c, d, s in zip(part, dense, sparse, strict=True)
                ],
            )
            written += len(part)
        return written

    def doc_ids(self, source: str) -> set[str]:
        """All doc ids currently indexed for a source (for deletion reconciliation)."""
        ids: set[str] = set()
        offset = None
        flt = models.Filter(
            must=[models.FieldCondition(key="source", match=models.MatchValue(value=source))]
        )
        while True:
            points, offset = self.client.scroll(
                self.collection,
                scroll_filter=flt,
                limit=512,
                offset=offset,
                with_payload=["doc_id"],
            )
            ids.update(p.payload["doc_id"] for p in points if p.payload)
            if offset is None:
                return ids
