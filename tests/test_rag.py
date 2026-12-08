"""
Offline tests for the knowledge retrieval layer (no GPU, no network, no model downloads):
in-memory Qdrant, hash embedder, word-overlap reranker, mocked SaaS APIs and LLM.

    uv run --all-packages tests/test_rag.py      (or: make test)
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import warnings
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "rag"))
# in-memory Qdrant ignores payload indexes and says so; the server uses them
warnings.filterwarnings("ignore", message="Payload indexes have no effect")

from qdrant_client import QdrantClient  # noqa: E402

from rag.knowledge.chunking import approx_tokens, chunk_document, html_to_text, sections  # noqa: E402
from rag.knowledge.connectors.atlassian import ConfluenceConnector, JiraConnector, adf_to_text  # noqa: E402
from rag.knowledge.connectors.gdrive import DriveConnector, acl_from_permissions  # noqa: E402
from rag.knowledge.connectors.local import LocalConnector  # noqa: E402
from rag.knowledge.connectors.slack import SlackConnector  # noqa: E402
from rag.knowledge.embedding import HashEmbedder, OverlapReranker  # noqa: E402
from rag.knowledge.evaluate import evaluate  # noqa: E402
from rag.knowledge.index import Index  # noqa: E402
from rag.knowledge.ingest import State, run_all  # noqa: E402
from rag.knowledge.models import Document  # noqa: E402
from rag.knowledge.retrieval import Retriever  # noqa: E402
from rag.knowledge.synthesis import SYSTEM, Synthesizer  # noqa: E402


def ok(msg):
    print(f"ok  {msg}")


# ------------------------------------------------------------------ chunking
def test_chunking():
    text = (
        "# Billing worker\n\nIntro para.\n\n## Restart\n\n"
        + ("Restart it with --force. " * 200)
        + "\n\n## Alerts\n\nPage #ops."
    )
    secs = sections(text)
    assert [s for s, _ in secs] == [
        "Billing worker",
        "Billing worker > Restart",
        "Billing worker > Alerts",
    ]
    doc = Document(id="t:1", source="t", title="Runbook", text=text)
    chunks = chunk_document(doc, max_tokens=120, overlap_tokens=20)
    assert all(approx_tokens(c.text) <= 160 for c in chunks), [
        approx_tokens(c.text) for c in chunks
    ]
    assert chunks[1].embed_text.startswith(
        "Runbook > Billing worker > Restart"
    )  # contextual header
    assert len({c.id for c in chunks}) == len(chunks)
    assert chunk_document(doc, 120, 20)[0].id == chunks[0].id  # deterministic ids
    assert "| a | b" in html_to_text("<table><tr><td>a</td><td>b</td></tr></table>").replace(
        "  ", " "
    )
    assert html_to_text("<h2>Setup</h2><p>Run &amp; go</p>").startswith("## Setup")
    ok("chunking: sections, size cap, contextual headers, deterministic ids, HTML")


# ---------------------------------------------------------------- connectors
def mock(routes):
    def handler(req: httpx.Request):
        for (method, path), fn in routes.items():
            if req.method == method and req.url.path.endswith(path):
                return httpx.Response(200, json=fn(req))
        return httpx.Response(404, json={"error": f"no route {req.url.path}"})

    return httpx.MockTransport(handler)


def test_slack():
    calls = {"history": 0}

    def history(req):
        calls["history"] += 1
        if calls["history"] == 1:  # first page
            return {
                "ok": True,
                "messages": [
                    {
                        "ts": "1700000000.000100",
                        "text": "How do I rotate the API key?",
                        "user": "U1",
                        "reply_count": 1,
                        "latest_reply": "1700000100.0",
                    }
                ],
                "response_metadata": {"next_cursor": "c2"},
            }
        return {
            "ok": True,
            "messages": [
                {"ts": "1700000200.000200", "text": "deploy done", "user": "U2"},
                {"ts": "1700000300.0", "subtype": "channel_join", "text": "joined"},
            ],
        }

    t = mock(
        {
            ("GET", "conversations.info"): lambda r: {
                "ok": True,
                "channel": {"name": "ops", "is_private": True},
            },
            ("GET", "conversations.history"): history,
            ("GET", "conversations.replies"): lambda r: {
                "ok": True,
                "messages": [
                    {
                        "ts": "1700000000.000100",
                        "text": "How do I rotate the API key?",
                        "user": "U1",
                    },
                    {"ts": "1700000100.0", "text": "Use vault rotate api-key", "user": "U2"},
                ],
            },
            ("GET", "users.info"): lambda r: {
                "ok": True,
                "user": {"real_name": {"U1": "Ana", "U2": "Bo"}[r.url.params["user"]]},
            },
        }
    )
    docs = list(SlackConnector("xoxb", ["C9"], "https://acme.slack.com", transport=t).fetch(None))
    assert [d.id for d in docs] == ["slack:C9:1700000000.000100", "slack:C9:1700000200.000200"]
    assert "Bo: Use vault rotate api-key" in docs[0].text and docs[0].acl == ["group:slack:C9"]
    assert docs[0].url == "https://acme.slack.com/archives/C9/p1700000000000100"
    ok("slack: pagination, threads as documents, private-channel ACL, permalinks, skips joins")


def test_confluence_and_jira():
    page = {
        "id": "42",
        "title": "On-call",
        "space": {"key": "ENG"},
        "ancestors": [{"title": "Runbooks"}],
        "body": {"storage": {"value": "<h1>Pager</h1><p>Escalate after 15 minutes.</p>"}},
        "version": {"when": "2026-11-01T10:00:00.000Z", "number": 3},
        "_links": {"webui": "/spaces/ENG/pages/42"},
    }
    pages = iter(
        [
            {"results": [page], "_links": {"next": "/rest/api/content/search?cursor=x"}},
            {"results": [], "_links": {}},
        ]
    )
    seen = {}

    def search(req):
        seen.setdefault("cql", req.url.params.get("cql"))
        return next(pages)

    t = mock({("GET", "content/search"): search})
    since = datetime(2026, 10, 1, tzinfo=UTC)
    docs = list(
        ConfluenceConnector("https://acme.atlassian.net", "e", "t", ["ENG"], transport=t).fetch(
            since
        )
    )
    assert (
        len(docs) == 1
        and docs[0].text.startswith("# Pager")
        and docs[0].acl == ["group:confluence:space:ENG"]
    )
    assert 'space in ("ENG")' in seen["cql"] and 'lastmodified >= "2026/10/01 00:00"' in seen["cql"]
    assert docs[0].url == "https://acme.atlassian.net/wiki/spaces/ENG/pages/42"

    adf = {
        "type": "doc",
        "content": [
            {"type": "paragraph", "content": [{"type": "text", "text": "Checkout 500s"}]},
            {
                "type": "bulletList",
                "content": [
                    {
                        "type": "listItem",
                        "content": [
                            {"type": "paragraph", "content": [{"type": "text", "text": "EU only"}]}
                        ],
                    }
                ],
            },
        ],
    }
    assert "Checkout 500s" in adf_to_text(adf) and "- EU only" in adf_to_text(adf)
    issue = {
        "key": "OPS-7",
        "fields": {
            "summary": "Checkout errors",
            "description": adf,
            "updated": "2026-11-02T09:00:00.000+0000",
            "project": {"key": "OPS"},
            "status": {"name": "Done"},
            "issuetype": {"name": "Bug"},
            "comment": {"comments": [{"author": {"displayName": "Cy"}, "body": adf}]},
        },
    }
    jt = mock({("GET", "search/jql"): lambda r: {"issues": [issue], "isLast": True}})
    jd = list(
        JiraConnector("https://acme.atlassian.net", "e", "t", ["OPS"], transport=jt).fetch(None)
    )
    assert (
        jd[0].id == "jira:OPS-7"
        and "## Comments" in jd[0].text
        and jd[0].acl == ["group:jira:project:OPS"]
    )
    assert jd[0].url == "https://acme.atlassian.net/browse/OPS-7"
    ok("confluence + jira: CQL/JQL incremental queries, pagination, ADF→text, space/project ACLs")


def test_gdrive():
    files = {
        "root": [{"id": "sub", "name": "Sub", "mimeType": "application/vnd.google-apps.folder"}],
        "root-files": [
            {
                "id": "d1",
                "name": "Handbook",
                "mimeType": "application/vnd.google-apps.document",
                "modifiedTime": "2026-11-03T00:00:00Z",
                "webViewLink": "https://docs.google.com/d1",
                "permissions": [
                    {"type": "domain", "domain": "acme.com"},
                    {"type": "user", "emailAddress": "Ana@acme.com"},
                ],
            }
        ],
        "sub-files": [
            {
                "id": "i1",
                "name": "logo.png",
                "mimeType": "image/png",
                "modifiedTime": "2026-11-03T00:00:00Z",
            }
        ],
    }

    def list_files(req):
        q = req.url.params["q"]
        folder = "root" if "'root'" in q else "sub"
        return {"files": files.get(folder if "mimeType = " in q else f"{folder}-files", [])}

    def handler(req):
        if req.url.path.endswith("/export"):
            return httpx.Response(200, text="Vacation policy: 25 days.")
        return httpx.Response(200, json=list_files(req))

    d = DriveConnector(["root"], token="tkn", transport=httpx.MockTransport(handler))
    docs = list(d.fetch(None))
    assert [x.id for x in docs] == ["gdrive:d1"] and docs[0].text == "Vacation policy: 25 days."
    assert docs[0].acl == ["domain:acme.com", "user:ana@acme.com"]
    assert acl_from_permissions(None) == ["group:gdrive:restricted"]  # fail closed
    assert acl_from_permissions([{"type": "anyone"}]) == ["public"]
    ok("gdrive: recursive folders, export Docs, skip binaries, permission ACLs, fail-closed")


# ----------------------------------------------- ingest + index + retrieval
def build(tmp: Path):
    client = QdrantClient(":memory:")
    emb = HashEmbedder()
    index = Index(client, "kb", emb)
    index.ensure()
    retr = Retriever(
        client, "kb", emb, OverlapReranker(), candidates=20, per_doc_cap=2, min_rerank_score=0.5
    )
    return client, index, retr


class ListConnector:
    """Fake SaaS source whose ACLs we control."""

    name = "jira"

    def __init__(self, docs):
        self.docs = docs

    def fetch(self, since):
        return iter(d for d in self.docs if not since or d.updated_at > since)

    def all_ids(self):
        return None


def ingest_and_retrieval():
    tmp = Path(tempfile.mkdtemp())
    kb = tmp / "knowledge"
    (kb / "runbooks").mkdir(parents=True)
    (kb / "runbooks" / "billing.md").write_text(
        "# Billing worker runbook\n\n## Restart\n\n"
        "Restart the billing worker with `systemctl restart billing`.\n\n"
        "## Alerts\n\nThe BILL-503 alert means the payment gateway timed out."
    )
    (kb / "vacation.txt").write_text(
        "Vacation policy\n\nEmployees get 25 days of paid vacation per year."
    )
    (kb / "image.png").write_bytes(b"\x89PNG")
    _, index, retr = build(tmp)
    state = State(tmp / "state" / "checkpoints.json")
    secret = Document(
        id="jira:SEC-1",
        source="jira",
        title="SEC-1: Rotate root credentials",
        text="Rotate the root database credentials quarterly.",
        acl=["group:jira:project:SEC"],
        updated_at=datetime.now(UTC),
    )
    conns = [LocalConnector(str(kb)), ListConnector([secret])]

    r1 = run_all(conns, index, state, chunk_tokens=120, overlap=20)
    assert r1["local"]["indexed"] == 2 and r1["jira"]["indexed"] == 1, r1
    assert json.loads((tmp / "state" / "checkpoints.json").read_text()).keys() == {"local", "jira"}

    r2 = run_all(conns, index, state, chunk_tokens=120, overlap=20, full=True)
    assert r2["local"]["unchanged"] == 2 and r2["local"]["indexed"] == 0, r2  # content hash skip
    ok("ingest: checkpoints written; unchanged docs skipped by content hash")

    hits = retr.search("how do I restart the billing worker", ["public"], k=3)
    assert hits and hits[0].doc_id == "local:runbooks/billing.md" and "systemctl" in hits[0].text
    assert hits[0].section.endswith("Restart")
    hits = retr.search("BILL-503", ["public"], k=3)
    assert hits[0].doc_id == "local:runbooks/billing.md" and "gateway" in hits[0].text
    ok("retrieval: hybrid (dense+BM25, RRF) finds paraphrase and exact error code; rerank orders")

    assert not retr.search("rotate root database credentials", ["public"], k=5)  # no access
    hits = retr.search(
        "rotate root database credentials", ["public", "group:jira:project:SEC"], k=5
    )
    assert hits and hits[0].doc_id == "jira:SEC-1"
    assert retr.search("rotate root database credentials", ["*"], k=5)[0].doc_id == "jira:SEC-1"
    assert all(
        h.source == "local"
        for h in retr.search("vacation days billing", ["*"], k=5, sources=["local"])
    )
    ok(
        "permissions: ACL filter hides restricted docs; group grants access; "
        "'*' admin; source filter"
    )

    time.sleep(0.01)
    (kb / "vacation.txt").write_text(
        "Vacation policy\n\nEmployees get 30 days of paid vacation per year."
    )
    os.utime(kb / "vacation.txt", (time.time() + 5, time.time() + 5))
    (kb / "runbooks" / "billing.md").unlink()
    r3 = run_all(conns, index, state, chunk_tokens=120, overlap=20)
    assert r3["local"]["indexed"] == 1 and r3["local"]["deleted"] == 1, r3
    assert "30 days" in retr.search("vacation days", ["public"], k=1)[0].text
    assert not [
        h
        for h in retr.search("billing worker restart", ["*"], k=5)
        if h.doc_id.endswith("billing.md")
    ]
    ok("incremental: changed file re-indexed (old chunks replaced), deleted file reconciled away")

    # per-document cap: a long doc can't fill all k slots
    long_doc = Document(
        id="local:long",
        source="local",
        title="Vacation FAQ",
        text="\n\n".join(f"Vacation question {i}: vacation days rules." for i in range(40)),
    )
    index.upsert(long_doc, chunk_document(long_doc, 30, 0))
    hits = retr.search("vacation days", ["public"], k=6)
    assert sum(h.doc_id == "local:long" for h in hits) <= 2
    ok("diversity: per-document cap")
    return retr


# ------------------------------------------------------- synthesis + service
def llm_transport(log):
    def handler(req):
        body = json.loads(req.content)
        log.append(body)
        system = body["messages"][0]["content"]
        if "standalone search query" in system:
            text = "vacation days policy"
        else:
            text = "Employees get 30 days of vacation [1]."
        if body.get("stream"):
            lines = [
                f"data: {json.dumps({'choices': [{'delta': {'content': w + ' '}}]})}\n\n"
                for w in text.split()
            ]
            return httpx.Response(
                200,
                text="".join(lines) + "data: [DONE]\n\n",
                headers={"content-type": "text/event-stream"},
            )
        return httpx.Response(200, json={"choices": [{"message": {"content": text}}]})

    return httpx.MockTransport(handler)


@pytest.fixture(scope="module", name="retr")
def retr_fixture():
    """Runs the ingest/retrieval checks once and shares the populated retriever."""
    return ingest_and_retrieval()


def test_ingest_and_retrieval(retr):
    assert retr is not None


def test_service(retr):
    from fastapi.testclient import TestClient

    from rag.knowledge import service
    from rag.knowledge.config import Settings

    log = []
    s = Settings()
    s.default_principals, s.llm_model = ["public"], "qwen4-35b-a3b"
    service.configure(
        s, retr, Synthesizer("http://llm/v1", s.llm_model, transport=llm_transport(log))
    )
    c = TestClient(service.app)

    r = c.post("/search", json={"query": "paid vacation days per year", "k": 3}).json()
    assert any("30 days" in h["text"] for h in r["hits"]), r

    r = c.post("/ask", json={"question": "how many vacation days?"}).json()
    assert r["answer"].endswith("[1].") and r["sources"]
    assert (
        log[-1]["messages"][0]["content"] == SYSTEM
        and "Sources:" in log[-1]["messages"][-1]["content"]
    )
    assert log[-1]["chat_template_kwargs"] == {"enable_thinking": False}

    assert c.get("/v1/models").json()["data"][0]["id"] == "qwen4-35b-a3b-rag"
    msgs = [
        {"role": "user", "content": "what's our time off policy?"},
        {"role": "assistant", "content": "..."},
        {"role": "user", "content": "and how many days?"},
    ]
    r = c.post("/v1/chat/completions", json={"model": "x", "messages": msgs}).json()
    content = r["choices"][0]["message"]["content"]
    assert "**Sources**" in content and "[1]" in content
    assert any(
        "standalone search query" in b["messages"][0]["content"] for b in log
    )  # multi-turn rewrite ran

    with c.stream(
        "POST", "/v1/chat/completions", json={"messages": msgs[-1:], "stream": True}
    ) as resp:
        body = "".join(resp.iter_text())
    assert "data: [DONE]" in body and "Sources" in body

    # identity headers -> principals (Open WebUI forwards X-OpenWebUI-User-Email)
    gf = Path(tempfile.mkdtemp()) / "groups.json"
    gf.write_text(json.dumps({"ana@acme.com": ["group:jira:project:SEC"]}))
    os.environ["RAG_GROUPS_FILE"] = str(gf)
    service._groups.cache_clear()
    anon = c.post("/search", json={"query": "rotate root database credentials"}).json()["hits"]
    ana = c.post(
        "/search",
        json={"query": "rotate root database credentials"},
        headers={"X-OpenWebUI-User-Email": "Ana@acme.com"},
    ).json()["hits"]
    assert not anon and ana and ana[0]["doc_id"] == "jira:SEC-1"
    assert "rag_queries_total" in c.get("/metrics").text
    ok(
        "service: /search, /ask (cited, thinking off), "
        "OpenAI /v1 (multi-turn rewrite, stream), identity→ACL"
    )


def test_eval(retr):
    qs = [
        {"question": "vacation days", "expected": ["local:vacation.txt"]},
        {"question": "rotate root credentials", "expected": ["jira:SEC-1"]},
    ]
    res = evaluate(qs, lambda q, k: [h.__dict__ for h in retr.search(q, ["public"], k)])
    assert res["n"] == 2 and res["recall_at_k"] == 0.5 and 0 < res["mrr"] <= 0.5
    ok(
        f"eval: recall@k={res['recall_at_k']:.0%}, MRR={res['mrr']:.2f} "
        "(ACL correctly hides SEC-1 from public)"
    )


if __name__ == "__main__":
    test_chunking()
    test_slack()
    test_confluence_and_jira()
    test_gdrive()
    retr = ingest_and_retrieval()
    test_service(retr)
    test_eval(retr)
    print("\nALL RAG TESTS PASSED")
