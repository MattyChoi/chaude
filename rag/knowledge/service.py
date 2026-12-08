"""RAG API (:8300).

    POST /search               {"query", "k"?, "sources"?}       -> ranked hits (agents, debugging)
    POST /ask                  {"question", "history"?, "k"?}    -> {"answer", "sources"}
    GET  /v1/models                                              -> one model: "<alias>-rag"
    POST /v1/chat/completions  OpenAI-compatible (stream or not) -> cited answer + sources list
    GET  /metrics, /health

The OpenAI-compatible endpoint is what makes this usable from Open WebUI: add
http://rag-api:8300/v1 as a second connection and a "…-rag" model appears.

Who is asking? Principals = RAG_DEFAULT_PRINCIPALS + identity headers:
    X-User-Email (or Open WebUI's X-OpenWebUI-User-Email when
    ENABLE_FORWARD_USER_INFO_HEADERS=true) -> "user:<email>", "domain:<domain>",
    plus any groups listed for that user in RAG_GROUPS_FILE (JSON {email: [groups]}).
"""

from __future__ import annotations

import json
import os
import time
import uuid
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

from rag.knowledge.config import Settings
from rag.knowledge.metrics import QUERIES
from rag.knowledge.retrieval import Retriever
from rag.knowledge.synthesis import Synthesizer, source_list

app = FastAPI(title="rag")
_components: dict = {}


def components() -> tuple[Settings, Retriever, Synthesizer]:
    """Built lazily (models download on first use); tests inject their own via configure()."""
    if not _components:
        from qdrant_client import QdrantClient

        from rag.knowledge.embedding import FastEmbedder, FastReranker
        from rag.knowledge.index import Index

        s = Settings()
        client = QdrantClient(url=s.qdrant_url)
        embedder = FastEmbedder(s.dense_model, s.sparse_model, s.model_cache)
        Index(client, s.collection, embedder).ensure()
        configure(
            s,
            Retriever(
                client,
                s.collection,
                embedder,
                FastReranker(s.rerank_model, s.model_cache),
                s.candidates,
                s.per_doc_cap,
                s.min_rerank_score,
            ),
            Synthesizer(s.llm_base_url, s.llm_model),
        )
    return _components["s"], _components["r"], _components["y"]


def configure(settings: Settings, retriever: Retriever, synth: Synthesizer) -> None:
    _components.update(s=settings, r=retriever, y=synth)


@lru_cache(maxsize=1)
def _groups(path: str) -> dict[str, list[str]]:
    return json.loads(Path(path).read_text()) if path and Path(path).exists() else {}


def principals(request: Request, s: Settings) -> list[str]:
    out = list(s.default_principals)
    email = (
        request.headers.get("x-user-email") or request.headers.get("x-openwebui-user-email") or ""
    ).lower()
    if email:
        out += [f"user:{email}", f"domain:{email.split('@')[-1]}"]
        out += _groups(os.environ.get("RAG_GROUPS_FILE", "")).get(email, [])
    return out


class SearchRequest(BaseModel):
    query: str
    k: int | None = None
    sources: list[str] | None = None


class AskRequest(BaseModel):
    question: str
    history: list[dict] | None = None
    k: int | None = None
    sources: list[str] | None = None


@app.post("/search")
def search(req: SearchRequest, request: Request) -> dict:
    s, r, _ = components()
    hits = r.search(req.query, principals(request, s), req.k or s.top_k, req.sources)
    return {"hits": [h.__dict__ for h in hits]}


@app.post("/ask")
def ask(req: AskRequest, request: Request) -> dict:
    s, r, y = components()
    query = y.rewrite_query(req.history or [], req.question)
    hits = r.search(query, principals(request, s), req.k or s.top_k, req.sources)
    QUERIES.labels("ask", str(bool(hits)).lower()).inc()
    return {
        "query": query,
        "answer": y.answer(req.question, hits, req.history),
        "sources": [h.__dict__ for h in hits],
    }


@app.get("/v1/models")
def models() -> dict:
    s, _, _ = components()
    return {
        "object": "list",
        "data": [{"id": f"{s.llm_model}-rag", "object": "model", "owned_by": "rag"}],
    }


@app.post("/v1/chat/completions", response_model=None)
async def chat(request: Request) -> dict | Response:
    s, r, y = components()
    body = await request.json()
    msgs = [m for m in body.get("messages", []) if m.get("role") in {"user", "assistant"}]
    if not msgs or msgs[-1]["role"] != "user":
        return JSONResponse({"error": "last message must be from the user"}, status_code=400)
    content = msgs[-1]["content"]
    question = content if isinstance(content, str) else " ".join(p.get("text", "") for p in content)
    history = [
        {"role": m["role"], "content": m["content"]}
        for m in msgs[:-1]
        if isinstance(m["content"], str)
    ]
    # retrieval + LLM calls are blocking I/O: keep them off the event loop
    query = await run_in_threadpool(y.rewrite_query, history, question)
    hits = await run_in_threadpool(r.search, query, principals(request, s), s.top_k)
    QUERIES.labels("chat", str(bool(hits)).lower()).inc()
    footer = ("\n\n---\n**Sources**\n" + source_list(hits)) if hits else ""
    model, cid, created = (
        body.get("model", f"{s.llm_model}-rag"),
        f"chatcmpl-{uuid.uuid4().hex[:12]}",
        int(time.time()),
    )

    if not body.get("stream"):
        answer = await run_in_threadpool(y.answer, question, hits, history) + footer
        return {
            "id": cid,
            "object": "chat.completion",
            "created": created,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": answer},
                    "finish_reason": "stop",
                }
            ],
        }

    def sse() -> Iterator[str]:
        def chunk(text: str | None, finish: str | None = None) -> str:
            delta = {"content": text} if text is not None else {}
            return (
                "data: "
                + json.dumps(
                    {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                    }
                )
                + "\n\n"
            )

        for piece in y.stream(question, hits, history):
            yield chunk(piece)
        if footer:
            yield chunk(footer)
        yield chunk(None, "stop")
        yield "data: [DONE]\n\n"

    return StreamingResponse(sse(), media_type="text/event-stream")


@app.get("/metrics")
def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/health")
def health() -> dict:
    return {"ok": True}
