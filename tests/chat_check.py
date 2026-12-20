"""Offline checks for the chat router (agents/chat.py) and the swarm's review loop.

Run directly (`uv run python tests/chat_check.py`) or through pytest (tests/test_chat.py runs
this file in a subprocess so its environment never leaks into other tests).
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import threading
import time
import traceback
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

import agents.toolkit.patterns.team as graph  # noqa: E402
from agents import chat, router  # noqa: E402
from agents.swarms.research.prompts import CRITIC, PLANNER, REVIEW, SYNTH  # noqa: E402
from agents.toolkit import context  # noqa: E402
from agents.toolkit.chat_prompts import ANSWER_CHECK, ROUTER  # noqa: E402
from agents.toolkit.factory import build_swarm, get_swarm  # noqa: E402
from agents.toolkit.runstore import r  # noqa: E402

if os.environ.get("REDIS_FLUSH_OK") == "1":
    r().flushdb()  # a throwaway test Redis (tests/conftest.py): fixed chat ids start clean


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
            ("answer_check", ANSWER_CHECK),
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

    def fake_worker(role, instruction, task, run_id, depth=0, context="", swarm=""):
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
    out = build_swarm(get_swarm("research")).invoke({"task": "t"}, context.run_config(run))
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
    out = build_swarm(get_swarm("research")).invoke({"task": "t"})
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
    assert build_swarm(get_swarm("research")).invoke({"task": "t"})["final"] == "safe"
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
            ctx.finish("done", {"final": f"Built for Python {reply}"})

        threading.Thread(target=work, daemon=True).start()
        return ctx

    chat.install(app, start_run)
    tc = TestClient(app)

    # Every Redis call the endpoints make must run off the event loop (asyncio.to_thread):
    # the client blocks, and one chat's call would stall every other chat's stream. Calls made
    # on the loop thread are recorded here and checked once the endpoint tests are done.
    on_loop: list[str] = []
    real_r = context.r

    def r_off_loop():
        try:
            asyncio.get_running_loop()
        except RuntimeError:  # a worker thread: fine
            return real_r()
        on_loop.append("".join(traceback.format_stack(limit=4)[:-1]))
        return real_r()

    context.r = chat.r = r_off_loop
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
    assert chat.load_chat("chat-42") is None
    print("ok  swarm in chat: progress streamed, question asked, answer resumes the same run")

    # ------------------------------------- endpoints: the user ignores the question
    def ask_in(chat_id: str) -> tuple[dict[str, str], list[dict[str, str]], context.RunContext]:
        hdr = {"X-OpenWebUI-Chat-Id": chat_id}
        messages = msgs("Build a CSV tool")
        body = {"model": "qwen4-swarm", "stream": True, "messages": messages}
        text, _ = sse_text(tc.post("/v1/chat/completions", json=body, headers=hdr).text)
        assert "Which Python version?" in text, text
        followed = chat.load_chat(chat_id)
        assert followed is not None, f"chat {chat_id} follows no run"
        ctx = context.get_run(followed.run_id)
        assert ctx is not None, f"no run registered for {chat_id}"
        history = [*messages, {"role": "assistant", "content": text}]
        return hdr, history, ctx

    def wait_done(ctx: context.RunContext) -> None:
        for _ in range(100):
            if ctx.status != "running":
                return
            time.sleep(0.05)
        raise AssertionError("run never finished")

    def say(hdr, history, text):
        body = {"model": "qwen4-auto", "stream": True, "messages": [*history, *msgs(text)]}
        return sse_text(tc.post("/v1/chat/completions", json=body, headers=hdr).text)[0]

    runs_before = len(started)
    context.ASK_TIMEOUT = 0.2
    hdr, history, ctx = ask_in("chat-43")
    wait_done(ctx)  # nobody answered: the team went ahead without one
    text = say(hdr, history, "thanks!")
    assert "timed out" in text and "Built for Python None" in text, text
    assert text.endswith("Hello world"), text  # the new message is answered, not swallowed
    assert chat.load_chat("chat-43") is None and len(started) == runs_before + 1
    print("ok  ignored question: timeout noted, earlier result shown, new message still answered")

    context.ASK_TIMEOUT = 600
    hdr, history, ctx = ask_in("chat-44")
    text = say(hdr, history, "### Task: Generate a concise title for this chat")
    assert text == "Hello world" and ctx.pending, text  # Open WebUI's title call isn't an answer
    text = say(hdr, history, "/quick what's 2+2")
    assert "Skipped" in text and text.endswith("Hello world"), text
    assert upstream[-1][1]["messages"][-1]["content"] == "what's 2+2"
    wait_done(ctx)
    assert ctx.result == {"final": "Built for Python None"}  # the run got no answer
    text = say(hdr, history, "thanks!")
    assert "Built for Python None" in text and text.endswith("Hello world"), text
    assert chat.load_chat("chat-44") is None
    print("ok  override skips the question; Open WebUI task calls never answer it")

    # ------------------------------------- endpoints: a restart while a question is open
    # The process died with the question open; another one claimed and resumed the run, which
    # dropped the question (resume_lost_runs), and the resumed worker asks it again under a new
    # id. The chat's reply goes to the new question, not through the router as a new message.
    def restart(ctx: context.RunContext) -> context.RunContext:
        """What resume_lost_runs does once the old process's heartbeat is gone."""
        context.r().delete(context.key(ctx.run_id, "alive"))  # main() shadows r
        resumed = context.get_run(ctx.run_id)
        assert resumed is not None and resumed.claim()
        resumed.drop_questions()
        return resumed

    def ask_again(ctx: context.RunContext) -> threading.Thread:
        def work() -> None:  # the resumed worker, from its checkpoint
            reply = ctx.ask("Which Python version?")
            ctx.finish("done", {"final": f"Built for Python {reply}"})

        t = threading.Thread(target=work, daemon=True)
        t.start()
        return t

    hdr, history, ctx = ask_in("chat-45")
    runs_before = len(started)  # ask_in started one; a reply must not start another
    resumed = restart(ctx)
    ask_again(resumed)
    for _ in range(100):  # until it has asked again
        if resumed.pending:
            break
        time.sleep(0.02)
    text = say(hdr, history, "3.12")
    assert "timed out" not in text and text.endswith("Built for Python 3.12"), text
    assert len(started) == runs_before and chat.load_chat("chat-45") is None
    print("ok  restart, question asked again: the reply answers the new question")

    # The reply comes before the resumed worker has asked again: the chat says so, follows the
    # run until the question is back, and the next reply answers it.
    hdr, history, ctx = ask_in("chat-46")
    runs_before = len(started)
    resumed = restart(ctx)
    threading.Timer(0.3, ask_again, args=(resumed,)).start()
    text = say(hdr, history, "3.12")
    assert "timed out" not in text and "restarted" in text, text
    assert "Which Python version?" in text and "Reply in this chat" in text, text
    assert len(started) == runs_before  # the reply didn't start a new run
    text = say(hdr, history, "3.12")
    assert text.endswith("Built for Python 3.12"), text
    print("ok  restart, not asked yet: the chat waits for the question and shows it")

    context.r = chat.r = real_r
    assert not on_loop, "Redis called on the event loop:\n" + "\n".join(on_loop[:3])
    print("ok  no Redis call blocks the event loop")

    # ------------------------------- is the reply an answer? rules, classifier, fallback
    q = "Which Python version should the CLI target?"
    long_reply = "Please target Python 3.12 since that is what our servers run"
    llm = Scripted({"answer_check": ['{"answers_question": false}']})
    router.make_llm = llm
    assert router.answers_question(q, "question", "3.12") == (True, "rule")
    assert router.answers_question(q, "question", "/kb who owns billing?") == (False, "override")
    assert router.answers_question("Allow run_shell?", "approval", long_reply) == (True, "rule")
    assert llm.calls == []  # short replies, overrides and approvals never call the model
    assert router.answers_question(q, "question", long_reply) == (False, "classifier")
    assert llm.calls == ["answer_check"]
    router.make_llm = Scripted({"answer_check": ['{"answers_question": true}']})
    assert router.answers_question(q, "question", long_reply) == (True, "classifier")
    router.make_llm = Scripted({"answer_check": ["garbage"]})
    assert router.answers_question(q, "question", long_reply) == (True, "fallback")
    print("ok  answer check: rules first, classifier for long replies, any failure = an answer")

    hdr, history, ctx = ask_in("chat-46")
    router.make_llm = Scripted(
        {"answer_check": ['{"answers_question": false}'], "router": ['{"route": "quick"}']}
    )
    text = say(hdr, history, "Separate question: what is the capital of Australia?")
    assert "didn't look like an answer" in text and text.endswith("Hello world"), text
    wait_done(ctx)
    assert ctx.result == {"final": "Built for Python None"}  # skipped, not answered

    hdr, history, ctx = ask_in("chat-47")
    router.make_llm = Scripted({"answer_check": ['{"answers_question": true}']})
    text = say(hdr, history, "Target Python 3.12, which is what production runs")
    assert "continuing" in text and text.endswith(
        "Built for Python Target Python 3.12, which is what production runs"
    ), text
    print("ok  in chat: a new request skips the question, a long real answer resumes the run")

    chat.save_chat("chat-45", chat.ChatRun("gone", question_id="q1"))
    text = say({"X-OpenWebUI-Chat-Id": "chat-45"}, [], "thanks!")
    assert "expired" in text and text.endswith("Hello world"), text
    assert chat.load_chat("chat-45") is None
    print("ok  expired run: noted once, then the message is routed normally")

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
