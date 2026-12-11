"""Offline checks for the chat router (agents/chat.py) and the swarm's review loop.

Run directly (`uv run python tests/chat_check.py`) or through pytest (tests/test_chat.py runs
this file in a subprocess so its environment never leaks into other tests).
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TMP = Path(tempfile.mkdtemp(prefix="chat-check-"))
os.environ.update(
    {
        "WORKSPACE_DIR": str(TMP / "workspace"),
        "AGENT_STATE_DIR": str(TMP / "state"),
        "MODEL_ALIAS": "qwen4",
        "RAG_URL": "http://rag.invalid:8300",
        "AGENT_MAX_ROUNDS": "2",
        "MCP_CONFIG": str(TMP / "none.json"),
    }
)
sys.path.insert(0, str(ROOT))

from fastapi import FastAPI  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from langchain_core.messages import AIMessage  # noqa: E402

import agents.swarm.graph as graph  # noqa: E402
from agents import chat, router  # noqa: E402
from agents.swarm import context  # noqa: E402
from agents.swarm.tasks import CRITIC, PLANNER, REVIEW, ROUTER, SYNTH  # noqa: E402


class Scripted:
    """Stands in for make_llm(): answers by which system prompt it was given."""

    def __init__(self, replies: dict[str, list[str]]):
        self.replies = replies
        self.calls: list[str] = []

    def __call__(self, **_kw):
        return self

    def invoke(self, messages):
        system = messages[0].content
        for name, prompt in (
            ("router", ROUTER),
            ("planner", PLANNER),
            ("review", REVIEW),
            ("synth", SYNTH),
            ("critic", CRITIC),
        ):
            if system == prompt:
                self.calls.append(name)
                queue = self.replies[name]
                return AIMessage(queue.pop(0) if len(queue) > 1 else queue[0])
        raise AssertionError(f"unexpected prompt {system[:60]!r}")


def sse_text(body: str) -> tuple[str, bool]:
    parts, done = [], False
    for line in body.splitlines():
        if line == "data: [DONE]":
            done = True
        elif line.startswith("data: "):
            delta = json.loads(line[6:])["choices"][0]["delta"]
            parts.append(delta.get("content", ""))
    return "".join(parts), done


def main() -> None:
    # ----------------------------------------------------------- review loop
    worked: list[tuple[str, str]] = []

    def fake_worker(role, instruction, task, run_id, depth=0, context=""):
        worked.append((instruction, context))
        return f"{role} result for: {instruction}"

    graph.run_worker = fake_worker
    plan = json.dumps({"subtasks": [{"id": 1, "role": "researcher", "instruction": "find X"}]})
    more = json.dumps(
        {
            "done": False,
            "gaps": "X is unverified",
            "subtasks": [{"id": 1, "role": "analyst", "instruction": "verify X"}],
        }
    )
    llm = Scripted(
        {
            "planner": [plan],
            "review": [more],
            "synth": ["final answer"],
            "critic": ['{"approved": true}'],
        }
    )
    graph.make_llm = llm
    run = context.new_run("t")
    out = graph.build_graph().invoke({"task": "t"}, context.run_config(run))
    assert [r["id"] for r in sorted(out["results"], key=lambda r: r["id"])] == [1, 2], out
    assert out["round"] == 2 and out["final"] == "final answer", out
    assert worked[1] == ("verify X", worked[1][1]) and "find X" in worked[1][1]  # context passed
    assert llm.calls.count("review") == 1  # round 2 hit AGENT_MAX_ROUNDS: no second review call
    kinds = [e["kind"] for e in run.events]
    assert kinds[0] == "plan" and "round" in kinds and kinds[-2:] == ["phase", "phase"], kinds
    print("ok  review loop: a second round fills gaps, capped by AGENT_MAX_ROUNDS")

    worked.clear()
    llm = Scripted(
        {
            "planner": [plan],
            "review": ['{"done": true}'],
            "synth": ["only one round"],
            "critic": ['{"approved": true}'],
        }
    )
    graph.make_llm = llm
    out = graph.build_graph().invoke({"task": "t"})
    assert len(worked) == 1 and out["final"] == "only one round", out
    llm = Scripted(
        {
            "planner": [plan],
            "review": ["not json at all"],
            "synth": ["safe"],
            "critic": ['{"approved": true}'],
        }
    )
    graph.make_llm = llm
    assert graph.build_graph().invoke({"task": "t"})["final"] == "safe"
    print("ok  review loop: stops when the review says done or can't be parsed")

    # --------------------------------------------------------------- routing
    def msgs(*texts):
        return [{"role": "user", "content": t} for t in texts]

    llm = Scripted({"router": ['{"route": "task", "reason": "needs code"}']})
    router.make_llm = llm
    r = chat.route_message(msgs("### Task: Generate a concise title for this chat"))
    assert (r.route, r.silent) == ("quick", True)
    r = chat.route_message(msgs("/swarm compare three vector databases"))
    assert (r.route, r.source, r.text) == ("task", "override", "compare three vector databases")
    r = chat.route_message(msgs("/kb who owns billing?"))
    assert (r.route, r.text) == ("knowledge", "who owns billing?")
    assert chat.route_message(msgs("thanks!")).source == "rule"
    long_ask = "Write a script that downloads our metrics, fits a trend and plots it"
    r = chat.route_message(msgs(long_ask))
    assert (r.route, r.source) == ("task", "classifier") and llm.calls == ["router"]
    router.make_llm = Scripted({"router": ["garbage"]})
    assert chat.route_message(msgs(long_ask)).route == "quick"
    print("ok  routing: Open WebUI tasks, overrides, short-message rule, classifier, fallback")

    # ------------------------------------------------- endpoints: quick, rag
    app = FastAPI()
    started: list[str] = []

    def start_run(task: str) -> context.RunContext:
        ctx = context.new_run(task, interactive=True)
        started.append(task)

        def work() -> None:  # a fake swarm run that needs one answer
            ctx.log("plan", subtasks=[{"role": "coder", "instruction": "write it"}])
            ctx.log("tool", node="worker:coder", tool="run_shell", status="ok")
            reply = ctx.ask("Which Python version?")
            ctx.result = {"final": f"Built for Python {reply}"}
            ctx.status, ctx.finished = "done", time.time()

        threading.Thread(target=work, daemon=True).start()
        return ctx

    chat.install(app, start_run)
    chat.POLL_SECONDS = 0.05
    tc = TestClient(app)
    ids = [m["id"] for m in tc.get("/v1/models").json()["data"]]
    assert ids == ["qwen4-auto", "qwen4-swarm"], ids

    upstream: list[tuple[str, dict, dict]] = []

    async def fake_upstream(url, payload, headers):
        upstream.append((url, payload, headers))
        for piece in ("Hello", " world"):
            yield piece

    chat.stream_upstream = fake_upstream
    router.make_llm = Scripted({"router": ['{"route": "knowledge"}']})
    body = {"model": "qwen4-auto", "stream": True, "messages": msgs("hi there")}
    text, done = sse_text(tc.post("/v1/chat/completions", json=body).text)
    assert done and text.endswith("Hello world") and "quick answer" in text, text
    assert upstream[-1][0].endswith(":11434/v1/chat/completions")
    assert upstream[-1][1]["model"] == "qwen4"

    body = {
        "model": "qwen4-auto",
        "stream": False,
        "messages": msgs("What is our policy for rotating production API keys?"),
    }
    headers = {"X-OpenWebUI-User-Email": "ana@example.com", "Authorization": "Bearer x"}
    r = tc.post("/v1/chat/completions", json=body, headers=headers).json()
    assert r["choices"][0]["message"]["content"].endswith("Hello world"), r
    url, payload, fwd = upstream[-1]
    assert url == "http://rag.invalid:8300/v1/chat/completions" and payload["model"] == "qwen4-rag"
    assert fwd == {"x-openwebui-user-email": "ana@example.com"}, fwd  # no auth header leaks
    print("ok  /v1: models listed; quick -> model, knowledge -> RAG with user identity only")

    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
    sent = [
        {"role": "user", "content": [image, {"type": "text", "text": "/kb what is this chart?"}]},
        {"role": "assistant", "content": "partial"},  # a client that ends on another role
    ]
    body = {"model": "qwen4-auto", "stream": False, "messages": sent}
    tc.post("/v1/chat/completions", json=body)
    out = upstream[-1][1]["messages"]
    assert out[0]["content"] == [image, {"type": "text", "text": "what is this chart?"}], out
    assert out[1] == {"role": "assistant", "content": "partial"}, out
    assert router.strip_override([image, {"type": "text", "text": "/quick"}]) == [image]
    assert router.strip_override([{"type": "text", "text": "no prefix"}]) == [
        {"type": "text", "text": "no prefix"}
    ]
    print("ok  overrides: prefix stripped from the last user message, images and other turns kept")

    # ------------------------------------- endpoints: swarm with a question
    first = {
        "model": "qwen4-swarm",
        "stream": True,
        "messages": msgs("Build me a CLI that converts CSV to Parquet"),
    }
    chat_id = {"X-OpenWebUI-Chat-Id": "chat-42"}
    text, done = sse_text(tc.post("/v1/chat/completions", json=first, headers=chat_id).text)
    assert done and "Planned 1 subtask" in text and "run_shell (done)" in text, text
    assert "Which Python version?" in text and "Reply in this chat" in text, text
    assert started == ["Build me a CLI that converts CSV to Parquet"]

    second = {
        "model": "qwen4-swarm",
        "stream": True,
        "messages": [
            *first["messages"],
            {"role": "assistant", "content": text},
            {"role": "user", "content": "3.12"},
        ],
    }
    text, done = sse_text(tc.post("/v1/chat/completions", json=second, headers=chat_id).text)
    assert done and "continuing" in text and text.endswith("Built for Python 3.12"), text
    assert len(started) == 1  # the answer went to the waiting run; no new run started
    assert "chat-42" not in chat._CHATS
    print("ok  swarm in chat: progress streamed, question asked, answer resumes the same run")

    task = chat.task_with_context(
        [
            {"role": "user", "content": "earlier question"},
            {"role": "assistant", "content": "> progress\n\n---\n\nearlier answer"},
            {"role": "user", "content": "now do more"},
        ],
        "now do more",
    )
    assert "earlier answer" in task and "progress" not in task, task
    print("ok  swarm tasks carry the conversation without our progress lines")

    print("\nALL CHAT ROUTER TESTS PASSED")


if __name__ == "__main__":
    main()
