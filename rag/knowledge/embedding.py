"""Embeddings (dense + sparse) and reranking, all on CPU via fastembed (ONNX Runtime).

The three models:
    dense  (bge-small-en-v1.5, 384-d): meaning -> finds paraphrases ("reboot" ~ "restart")
    sparse (BM25):                     exact terms -> finds error codes, ticket keys, names
    rerank (MiniLM cross-encoder):     reads query+chunk together -> precise final ordering

Hybrid retrieval + reranking is the standard production recipe; each fixes the
other's blind spots.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Any, Protocol

from qdrant_client import models


class Embedder(Protocol):
    dense_dim: int

    def dense(self, texts: list[str]) -> list[list[float]]: ...
    def dense_query(self, text: str) -> list[float]: ...
    def sparse(self, texts: list[str]) -> list[models.SparseVector]: ...
    def sparse_query(self, text: str) -> models.SparseVector: ...


class Reranker(Protocol):
    def scores(self, query: str, texts: list[str]) -> list[float]: ...


class FastEmbedder:
    def __init__(self, dense_model: str, sparse_model: str, cache_dir: str | None = None) -> None:
        from fastembed import SparseTextEmbedding, TextEmbedding

        self._dense = TextEmbedding(dense_model, cache_dir=cache_dir)
        self._sparse = SparseTextEmbedding(sparse_model)
        self.cache_dir = cache_dir
        self.dense_dim = len(next(iter(self._dense.embed("probe"))))

    def dense(self, texts: list[str]) -> list[list[float]]:
        return [v.tolist() for v in self._dense.passage_embed(texts)]

    def dense_query(self, text: str) -> list[float]:
        return next(iter(self._dense.query_embed(text))).tolist()

    @staticmethod
    def _sve(e: Any) -> models.SparseVector:
        return models.SparseVector(
            indices=e.indices.tolist(),
            values=e.values.tolist(),
        )

    def sparse(self, texts: list[str]) -> list[models.SparseVector]:
        return [self._sve(e) for e in self._sparse.passage_embed(texts)]

    def sparse_query(self, text: str) -> models.SparseVector:
        return self._sve(next(iter(self._sparse.query_embed(text))))


class FastReranker:
    def __init__(self, model: str, cache_dir: str | None = None) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self._m = TextCrossEncoder(model, cache_dir=cache_dir)

    def scores(self, query: str, texts: list[str]) -> list[float]:
        return [float(s) for s in self._m.rerank(query, texts)]


# ---------------------------------------------------------------- test doubles
_WORD = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def _bucket(tok: str, n: int) -> int:
    return int(hashlib.md5(tok.encode()).hexdigest(), 16) % n


class HashEmbedder:
    """Deterministic, dependency-free stand-in (feature hashing). Used by tests and
    when no model can be downloaded. Captures word overlap, not meaning."""

    dense_dim = 256

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dense_dim
        for t in _tokens(text):
            v[_bucket(t, self.dense_dim)] += 1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    def dense(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def dense_query(self, text: str) -> list[float]:
        return self._vec(text)

    def _sp(self, text: str) -> models.SparseVector:
        counts: dict[int, float] = {}
        for t in _tokens(text):
            i = _bucket(t, 2**20)
            counts[i] = counts.get(i, 0.0) + 1.0
        return models.SparseVector(indices=list(counts), values=list(counts.values()))

    def sparse(self, texts: list[str]) -> list[models.SparseVector]:
        return [self._sp(t) for t in texts]

    def sparse_query(self, text: str) -> models.SparseVector:
        return self._sp(text)


class OverlapReranker:
    """Test double: score = shared-word count."""

    def scores(self, query: str, texts: list[str]) -> list[float]:
        q = set(_tokens(query))
        return [float(len(q & set(_tokens(t)))) for t in texts]
