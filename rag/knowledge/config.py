"""All settings come from environment variables (set in .env, passed by compose)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field


def _list(name: str) -> list[str]:
    return [x.strip() for x in os.environ.get(name, "").split(",") if x.strip()]


@dataclass
class Settings:
    # LLM urls
    qdrant_url: str = field(
        default_factory=lambda: os.environ.get("QDRANT_URL", "http://localhost:6333")
    )
    collection: str = field(default_factory=lambda: os.environ.get("RAG_COLLECTION", "knowledge"))
    llm_base_url: str = field(
        default_factory=lambda: os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1")
    )
    llm_model: str = field(default_factory=lambda: os.environ.get("MODEL_ALIAS", "qwen"))

    # CPU models (fastembed / ONNX) so the 4090's VRAM stays with the LLM.
    dense_model: str = field(
        default_factory=lambda: os.environ.get("RAG_DENSE_MODEL", "BAAI/bge-small-en-v1.5")
    )
    sparse_model: str = field(
        default_factory=lambda: os.environ.get("RAG_SPARSE_MODEL", "Qdrant/bm25")
    )
    rerank_model: str = field(
        default_factory=lambda: os.environ.get("RAG_RERANK_MODEL", "Xenova/ms-marco-MiniLM-L-6-v2")
    )

    # disk / state dirs (for chunking, embeddings, Qdrant, etc). These are mounted in compose.
    model_cache: str = field(
        default_factory=lambda: os.environ.get("RAG_MODEL_CACHE", "/cache/fastembed")
    )
    state_dir: str = field(default_factory=lambda: os.environ.get("RAG_STATE_DIR", "./.rag-state"))

    # Chunking (approximate tokens; 1 token ~ 0.75 words)
    chunk_tokens: int = field(
        default_factory=lambda: int(os.environ.get("RAG_CHUNK_TOKENS", "350"))
    )
    chunk_overlap: int = field(
        default_factory=lambda: int(os.environ.get("RAG_CHUNK_OVERLAP", "50"))
    )

    # Retrieval
    candidates: int = field(default_factory=lambda: int(os.environ.get("RAG_CANDIDATES", "40")))
    top_k: int = field(default_factory=lambda: int(os.environ.get("RAG_TOP_K", "6")))
    per_doc_cap: int = field(default_factory=lambda: int(os.environ.get("RAG_PER_DOC_CAP", "2")))
    min_rerank_score: float = field(
        default_factory=lambda: float(os.environ.get("RAG_MIN_RERANK_SCORE", "-6"))
    )

    # Principals every request gets. "*" = ignore ACLs (single-user home setups).
    default_principals: list[str] = field(
        default_factory=lambda: _list("RAG_DEFAULT_PRINCIPALS") or ["public"]
    )
    sync_interval_s: int = field(
        default_factory=lambda: int(os.environ.get("RAG_SYNC_INTERVAL", "900"))
    )
