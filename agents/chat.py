"""OpenAI-compatible chat front that decides, per message, how to answer.

Open WebUI (or any OpenAI client) sees two extra models:

    <alias>-auto   a router picks one of three routes for every message
    <alias>-swarm  always the agent swarm

When a swarm worker asks a question (ask_user) or a tool needs approval, the question is sent
as the assistant's reply and the run keeps waiting. The user's next message in the same chat
is delivered to the run as the answer, and the reply streams the rest of the run. A message
that starts with /quick, /kb or /swarm skips the question instead, as does one the answer
check (router.answers_question) judges to be a new request. Once a question has
timed out (AGENT_ASK_TIMEOUT) the next message is routed as usual, after the earlier run's
result if it finished in the meantime.

If the agents service restarted while a question was open, the resumed run asks it again
under a new id. The next message answers that question; if the run hasn't asked again yet,
the reply follows the run until it does, and the message isn't routed as a new request.

Which run a chat follows is kept in Redis (chat:<key>), with the run's state, so any agents
process can serve the chat and the link survives a restart.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
import uuid
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from typing import Any

import httpx
from fastapi import APIRouter, FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from prometheus_client import Counter

from agents.router import (
    Route,
    _text,
    answers_question,
    is_openwebui_task,
    last_user_index,
    last_user_msg,
    route_message,
    strip_override,
)
from agents.toolkit.common import BASE_URL, MODEL
from agents.toolkit.context import Question, RunContext, get_run
from agents.toolkit.runstore import CHAT_TTL, chat_state_key, r

AUTO_MODEL = f"{MODEL}-auto"
SWARM_MODEL = f"{MODEL}-swarm"
RAG_URL = os.environ.get("RAG_URL", "").rstrip("/")
ROUTE_NOTES = os.environ.get("CHAT_ROUTE_NOTES", "true").lower() == "true"
KEEPALIVE_SECONDS = 15.0  # longest wait on the event stream before a keep-alive comment
CONTEXT_TURNS = 4  # earlier messages passed to the swarm as background
FINAL_MARK = "\n\n---\n\n"  # separates live progress from the final answer in a reply
LOST = "The agents service restarted and couldn't resume this run. Please send the task again."
RESTARTED = (
    "The agents service restarted while the team was waiting for your reply. It's picking up "
    "where it left off; if it asks its question again, please answer it again."
)
CHAT_ROUTES = Counter("agent_chat_routes_total", "Chat messages by route", ["route", "source"])
NOTE = {
    "quick": "quick answer",
    "knowledge": "knowledge base",
    "task": "agent team",
}
FORWARD = ("x-openwebui-user-email", "x-openwebui-user-id", "x-openwebui-user-name")

router = APIRouter()
_start_run: dict[str, Callable[[str], RunContext]] = {}


def install(app: FastAPI, start_run: Callable[[str], RunContext]) -> None:
    """Mount the /v1 endpoints. start_run(task) must start an interactive swarm run."""
    _start_run["fn"] = start_run
    app.include_router(router)


# ---------------------------------------------------------- chat <-> swarm
@dataclass
class ChatRun:
    run_id: str
    since: str = "0-0"  # last event stream id this chat has shown
    question_id: str | None = None


def load_chat(chat: str) -> ChatRun | None:
    h: dict[str, str] = r().hgetall(chat_state_key(chat))  # type: ignore[assignment]
    if not h:
        return None
    return ChatRun(h["run_id"], h.get("since", "0-0"), h.get("question_id") or None)


def save_chat(chat: str, run: ChatRun) -> None:
    p = r().pipeline()
    p.hset(
        chat_state_key(chat),
        mapping={"run_id": run.run_id, "since": run.since, "question_id": run.question_id or ""},
    )
    p.expire(chat_state_key(chat), CHAT_TTL)
    p.execute()


def forget_chat(chat: str) -> None:
    r().delete(chat_state_key(chat))


def chat_key(request: Request, messages: list[dict[str, Any]]) -> str:
    """Identify the conversation: Open WebUI's chat id if it forwards one, else a hash of
    the user and the conversation's first message."""
    if chat_id := request.headers.get("x-openwebui-chat-id"):
        return chat_id
    user = request.headers.get("x-openwebui-user-id", "")
    first = next((_text(m.get("content")) for m in messages if m.get("role") == "user"), "")
    return hashlib.sha256(f"{user}\n{first}".encode()).hexdigest()[:24]


def task_with_context(messages: list[dict[str, Any]], text: str) -> str:
    """The swarm gets the latest request plus a short view of the conversation before it."""
    earlier = []
    for m in messages[:-1][-CONTEXT_TURNS:]:
        body = _text(m.get("content"))
        if m.get("role") == "assistant" and FINAL_MARK in body:
            body = body.rsplit(FINAL_MARK, 1)[-1]  # skip our progress lines
        if m.get("role") in {"user", "assistant"} and body.strip():
            earlier.append(f"{m['role']}: {body.strip()[:600]}")
    if not earlier:
        return text
    return f"{text}\n\nConversation so far, for context:\n" + "\n".join(earlier)


def describe(ev: dict[str, Any]) -> str | None:
    """One progress line for the chat, or None for events not worth showing."""
    kind = ev.get("kind")
    if kind == "plan":
        subs = "; ".join(f"{s['role']}: {s['instruction'][:80]}" for s in ev.get("subtasks", []))
        return f"Planned {len(ev.get('subtasks', []))} subtask(s): {subs}"
    if kind == "round":
        return f"Round {ev.get('round')}: {len(ev.get('subtasks', []))} follow-up(s) for gaps"
    if kind == "tool":
        mark = {"ok": "done", "error": "failed", "unknown": "not enabled"}.get(ev["status"], "")
        return f"{ev['node']} used {ev['tool']} ({mark})"
    if kind == "delegate":
        return f"handed part of the work to a {ev['role']}"
    if kind == "phase":
        return str(ev.get("text", ""))
    return None


async def follow_run(key: str, run: ChatRun) -> AsyncIterator[str | None]:
    """Stream a run's progress; stop at a question (kept pending) or at the end.
    Waits on the run's Redis stream; yields None as a keep-alive when nothing happened.
    Redis calls go through asyncio.to_thread: the client blocks the event loop otherwise."""
    ctx = await asyncio.to_thread(get_run, run.run_id)
    if ctx is None:
        await asyncio.to_thread(forget_chat, key)
        yield "That agent run has expired. Please send the task again."
        return
    wait_ms = int(KEEPALIVE_SECONDS * 1000)
    while True:
        events, run.since = await asyncio.to_thread(ctx.events_since, run.since, wait_ms)
        for ev in events:
            if line := describe(ev):
                yield f"> {line}\n"
        if not events:
            yield None  # keep-alive: the SSE writer sends a comment line
        if (last := await asyncio.to_thread(run_check, key, run, ctx)) is not None:
            yield last
            return


def run_check(key: str, run: ChatRun, ctx: RunContext) -> str | None:
    """After a batch of events: the closing text if the run now waits on a question (kept
    pending; the next message answers it) or has ended, else None to keep following."""
    if pending := next(iter(ctx.pending.values()), None):
        run.question_id = pending.id
        save_chat(key, run)
        label = "Approval needed" if pending.kind == "approval" else "Question from the team"
        return (
            f"\n**{label}:** {pending.text}\n\n_Reply in this chat to continue the run, "
            "or start a message with /quick, /kb or /swarm to skip the question._"
        )
    status = ctx.status
    if status == "running":
        save_chat(key, run)  # remember how far this chat has read
        return None
    forget_chat(key)
    result = ctx.result or {}
    if status == "lost":
        return f"{FINAL_MARK}{LOST}"
    if "error" in result:
        return f"{FINAL_MARK}The agent run failed: {result['error']}"
    return FINAL_MARK + str(result.get("final") or "(no answer)")


def start_swarm(key: str, task: str) -> ChatRun:
    ctx = _start_run["fn"](task)
    run = ChatRun(ctx.run_id)
    save_chat(key, run)
    return run


async def swarm_reply(
    key: str, messages: list[dict[str, Any]], text: str
) -> AsyncIterator[str | None]:
    run = await asyncio.to_thread(start_swarm, key, task_with_context(messages, text))
    async for piece in follow_run(key, run):
        yield piece


def pass_answer(key: str, run: ChatRun, answer: str) -> bool:
    """Deliver the reply to the question this chat showed; False if it's no longer open."""
    ctx = get_run(run.run_id)
    if not (ctx and run.question_id and ctx.answer(run.question_id, answer)):
        return False
    run.question_id = None
    save_chat(key, run)
    return True


async def resume_reply(key: str, run: ChatRun, answer: str) -> AsyncIterator[str | None]:
    if await asyncio.to_thread(pass_answer, key, run, answer):
        yield "> Answer passed to the team; continuing.\n"
    async for piece in follow_run(key, run):
        yield piece


def open_question(run: ChatRun) -> tuple[Question | None, bool]:
    """The question this chat is waiting on, and whether a restart replaced the one it showed.

    A restart drops open questions and the resumed worker asks again under a new id
    (RunContext.drop_questions), so the run's current question stands in for the dropped one.
    (None, True): dropped, and the run hasn't asked again yet. (None, False): no question, or
    it timed out, which catch_up reports."""
    ctx = get_run(run.run_id)
    if ctx is None or run.question_id is None:
        return None, False
    pending = ctx.pending
    if q := pending.get(run.question_id):
        return q, False
    if not ctx.question_dropped(run.question_id):
        return None, False
    return next(iter(pending.values()), None), True


def skip_question(key: str, run: ChatRun, question_id: str) -> None:
    """Let the run go ahead without an answer and stop treating this chat as waiting on it."""
    if ctx := get_run(run.run_id):
        ctx.skip(question_id)
    run.question_id = None
    save_chat(key, run)


def catch_up(key: str, run: ChatRun) -> str:
    """What the user should know about an earlier run this chat stopped following: a timed-out
    question, an expired run, or a result that finished unseen. Clears what it reports."""
    timed_out = run.question_id is not None
    run.question_id = None
    ctx = get_run(run.run_id)
    note = "_The team's question timed out, so it went ahead without an answer._\n\n"
    if ctx is None:
        forget_chat(key)
        expired = "_The earlier agent run expired before its result was shown._\n\n"
        return expired if timed_out else ""
    status = ctx.status
    if status == "running":  # keep following it: its result is shown on a later message
        save_chat(key, run)
        return note if timed_out else ""
    forget_chat(key)
    result = ctx.result or {}
    if status == "lost":
        body = f"_{LOST}_"
    elif "error" in result:
        body = f"The earlier agent run failed: {result['error']}"
    else:
        body = f"**Result of the earlier agent run:**\n\n{result.get('final') or '(no answer)'}"
    return (note if timed_out else "") + body + "\n\n* * *\n\n"


# ------------------------------------------------------- upstream streaming
async def stream_upstream(
    url: str, payload: dict[str, Any], headers: dict[str, str]
) -> AsyncIterator[str]:
    """POST an OpenAI chat request with stream=true and yield the content deltas."""
    async with (
        httpx.AsyncClient(timeout=httpx.Timeout(600, connect=10)) as client,
        client.stream("POST", url, json={**payload, "stream": True}, headers=headers) as resp,
    ):
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not line.startswith("data:"):
                continue
            data = line.removeprefix("data:").strip()
            if data == "[DONE]":
                return
            try:
                delta = json.loads(data)["choices"][0].get("delta") or {}
            except (ValueError, KeyError, IndexError):
                continue
            if content := delta.get("content"):
                yield str(content)


def passthrough(body: dict[str, Any], model: str, messages: list[dict[str, Any]]) -> dict[str, Any]:
    keep = {k: v for k, v in body.items() if k in {"temperature", "top_p", "max_tokens", "stop"}}
    return {**keep, "model": model, "messages": messages}


async def answer(request: Request, body: dict[str, Any]) -> AsyncIterator[str | None]:
    messages: list[dict[str, Any]] = body.get("messages") or []
    key = chat_key(request, messages)
    text = last_user_msg(messages)
    run = await asyncio.to_thread(load_chat, key)
    if run and not is_openwebui_task(text):  # Open WebUI's title calls never touch the run
        q, restarted = await asyncio.to_thread(open_question, run)
        if restarted and q is None:  # the resumed run hasn't asked again: wait for it
            run.question_id = None
            yield f"_{RESTARTED}_\n\n"
            async for piece in follow_run(key, run):
                yield piece
            return
        if q:
            run.question_id = q.id  # after a restart: the question asked again
            is_answer, source = await asyncio.to_thread(answers_question, q.text, q.kind, text)
            if is_answer:
                CHAT_ROUTES.labels("task", "pending").inc()
                async for piece in resume_reply(key, run, text):
                    yield piece
                return
            await asyncio.to_thread(skip_question, key, run, q.id)
            why = (
                "Skipped the question"
                if source == "override"
                else "This didn't look like an answer to the question, so it was skipped"
            )
            yield f"_{why}; the run goes ahead without an answer._\n\n"
        elif note := await asyncio.to_thread(catch_up, key, run):
            yield note

    forced: Route | None = "task" if body.get("model") == SWARM_MODEL else None
    routed = await asyncio.to_thread(route_message, messages, forced)
    if routed.route == "knowledge" and not RAG_URL:
        routed.route, routed.source = "quick", "fallback"
    CHAT_ROUTES.labels(routed.route, routed.source).inc()
    if ROUTE_NOTES and not routed.silent:
        note = f"{NOTE[routed.route]} ({routed.source})"
        yield f"_Route: {note}. Override with /swarm, /quick or /kb._\n\n"

    if routed.route == "task":
        async for piece in swarm_reply(key, messages, routed.text or last_user_msg(messages)):
            yield piece
        return

    msgs = list(messages)
    i = last_user_index(msgs)
    if routed.source == "override" and i is not None:  # send the message without its /prefix
        msgs[i] = {**msgs[i], "content": strip_override(msgs[i].get("content"))}
    if routed.route == "knowledge":
        url, model = f"{RAG_URL}/v1/chat/completions", f"{MODEL}-rag"
    else:
        url, model = f"{BASE_URL}/v1/chat/completions", MODEL
    headers = {k: v for k, v in request.headers.items() if k.lower() in FORWARD}
    try:
        async for piece in stream_upstream(url, passthrough(body, model, msgs), headers):
            yield piece
    except httpx.HTTPError as e:
        yield f"\n\n(upstream error: {e})"


# ---------------------------------------------------------------- endpoints
def _chunk(cid: str, model: str, content: str | None, finish: str | None = None) -> str:
    delta = {"content": content} if content is not None else {}
    data = {
        "id": cid,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }
    return f"data: {json.dumps(data)}\n\n"


@router.get("/v1/models")
async def models() -> dict[str, Any]:
    now = int(time.time())
    return {
        "object": "list",
        "data": [
            {"id": m, "object": "model", "created": now, "owned_by": "qwen-swarm"}
            for m in (AUTO_MODEL, SWARM_MODEL)
        ],
    }


@router.post("/v1/chat/completions", response_model=None)
async def chat_completions(request: Request) -> Response:
    body: dict[str, Any] = await request.json()
    model = str(body.get("model") or AUTO_MODEL)
    cid = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    pieces = answer(request, body)

    if not body.get("stream"):
        parts = [p async for p in pieces if p]
        return JSONResponse(
            {
                "id": cid,
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "".join(parts)},
                        "finish_reason": "stop",
                    }
                ],
            }
        )

    async def sse() -> AsyncIterator[str]:
        async for piece in pieces:
            yield ": keepalive\n\n" if piece is None else _chunk(cid, model, piece)
        yield _chunk(cid, model, None, "stop")
        yield "data: [DONE]\n\n"

    return StreamingResponse(sse(), media_type="text/event-stream")
