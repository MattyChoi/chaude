from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx
from fastapi.responses import (
    JSONResponse,
    Response,
    StreamingResponse,
)
from prometheus_client import (
    Counter,
    Gauge,
    Histogram,
)

from serve.common import (
    MODEL_ALIAS,
    UPSTREAM,
    UpstreamError,
    client,
    now_iso,
)
from serve.ollama_types import (
    ChatRequest,
    GenerateRequest,
)
from serve.port import build_completion_body, build_openai_body

# --------------------------------------------------------------------- metrics
REQS = Counter("shim_requests_total", "Requests", ["endpoint", "status"])
DUR = Histogram(
    "shim_request_duration_seconds",
    "End-to-end latency",
    ["endpoint"],
    buckets=(0.1, 0.25, 0.5, 1, 2, 5, 10, 20, 40, 80, 160, 320),
)
TTFT = Histogram(
    "shim_ttft_seconds",
    "Time to first token",
    ["endpoint"],
    buckets=(0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1, 2, 4, 8, 16),
)
TPS = Histogram(
    "shim_generation_tokens_per_second",
    "Decode speed per request",
    buckets=(5, 10, 20, 30, 40, 50, 60, 80, 100, 120, 150, 200),
)
TOKENS = Counter("shim_tokens_total", "Tokens", ["type"])  # prompt | completion
DRAFT = Counter(
    "shim_draft_tokens_total", "Speculative draft tokens", ["result"]
)  # drafted | accepted
INFLIGHT = Gauge("shim_inflight_requests", "In-flight requests")


def record_timings(
    timings: dict[str, Any] | None, usage: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Pull llama-server `timings` (and/or OpenAI `usage`) into metrics.

    Returns normalized stats.
    """
    t = timings or {}
    u = usage or {}
    prompt_n = t.get("prompt_n", u.get("prompt_tokens", 0)) or 0
    pred_n = t.get("predicted_n", u.get("completion_tokens", 0)) or 0
    TOKENS.labels("prompt").inc(prompt_n)
    TOKENS.labels("completion").inc(pred_n)
    if t.get("predicted_per_second"):
        TPS.observe(t["predicted_per_second"])
    if t.get("draft_n"):
        DRAFT.labels("drafted").inc(t["draft_n"])
        DRAFT.labels("accepted").inc(t.get("draft_n_accepted", 0))
    return {
        "prompt_n": prompt_n,
        "predicted_n": pred_n,
        "prompt_ms": t.get("prompt_ms", 0.0),
        "predicted_ms": t.get("predicted_ms", 0.0),
    }


def tool_calls_to_ollama(tcs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for tc in tcs:
        fn = tc.get("function", {})
        args = fn.get("arguments") or "{}"
        try:
            parsed = json.loads(args) if isinstance(args, str) else args
        except json.JSONDecodeError:
            parsed = {"_raw": args}
        out.append({"function": {"name": fn.get("name", ""), "arguments": parsed}})
    return out


def final_stats(stats: dict[str, Any], t0: float, done_reason: str) -> dict[str, Any]:
    return {
        "done": True,
        "done_reason": done_reason,
        "total_duration": int((time.perf_counter() - t0) * 1e9),
        "load_duration": 0,
        "prompt_eval_count": stats["prompt_n"],
        "prompt_eval_duration": int(stats["prompt_ms"] * 1e6),
        "eval_count": stats["predicted_n"],
        "eval_duration": int(stats["predicted_ms"] * 1e6),
    }


# --------------------------------------------------------------------- response generation
CHAT_PATH = "/v1/chat/completions"
COMPLETION_PATH = "/v1/completions"


async def stream_upstream(
    req: dict[str, Any], path: str = CHAT_PATH
) -> AsyncIterator[dict[str, Any]]:
    """Yield parsed SSE chunks from a llama-server OpenAI-compatible endpoint."""
    async with client.stream("POST", f"{UPSTREAM}{path}", json=req) as r:
        if r.status_code != 200:
            text = (await r.aread()).decode(errors="replace")
            raise UpstreamError(r.status_code, text)
        async for line in r.aiter_lines():
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                yield json.loads(data)
            except json.JSONDecodeError:
                continue


def chunk(
    model_name: str = MODEL_ALIAS,
    shape: str = "chat",
    content: str = "",
    thinking: str = "",
    tool_calls: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    base = {"model": model_name, "created_at": now_iso(), "done": False}
    if shape == "chat":
        msg: dict[str, Any] = {"role": "assistant", "content": content}
        if thinking:
            msg["thinking"] = thinking
        if tool_calls:
            msg["tool_calls"] = tool_calls
        base["message"] = msg
    else:
        base["response"] = content
        if thinking:
            base["thinking"] = thinking
    return base


async def events(
    req: dict[str, Any],
    endpoint: str,
    t0: float,
    model_name: str = MODEL_ALIAS,
    shape: str = "chat",
    path: str = CHAT_PATH,
) -> AsyncIterator[dict[str, Any]]:
    INFLIGHT.inc()
    first = True
    timings, usage, reason = None, None, "stop"
    tc_acc: dict[int, dict[str, Any]] = {}
    status = "ok"
    try:
        async for ev in stream_upstream(req, path):
            timings = ev.get("timings", timings)
            usage = ev.get("usage") or usage
            for ch in ev.get("choices", []):
                delta = ch.get("delta", {})
                if ch.get("finish_reason"):
                    reason = ch["finish_reason"]
                for tc in delta.get("tool_calls", []) or []:
                    slot = tc_acc.setdefault(
                        tc.get("index", 0),
                        {"function": {"name": "", "arguments": ""}},
                    )
                    fn = tc.get("function", {})
                    slot["function"]["name"] += fn.get("name") or ""
                    slot["function"]["arguments"] += fn.get("arguments") or ""
                # chat chunks carry delta.content; /v1/completions chunks carry text
                text = delta.get("content") or ch.get("text") or ""
                think = delta.get("reasoning_content") or ""
                if text or think:
                    if first:
                        TTFT.labels(endpoint).observe(time.perf_counter() - t0)
                        first = False
                    yield chunk(model_name, shape, text, think)
        stats = record_timings(timings, usage)
        last = chunk(
            model_name,
            shape,
            tool_calls=tool_calls_to_ollama(list(tc_acc.values())) if tc_acc else None,
        )
        last.update(final_stats(stats, t0, "stop" if reason == "tool_calls" else reason))
        yield last
    except UpstreamError as e:
        status = f"upstream_{e.status}"
        yield {"error": e.text}
    except httpx.HTTPError as e:
        status = "upstream_unreachable"
        yield {"error": f"upstream unreachable: {e}"}
    finally:
        INFLIGHT.dec()
        REQS.labels(endpoint, status).inc()
        DUR.labels(endpoint).observe(time.perf_counter() - t0)


async def run_generation(
    endpoint: str, body: ChatRequest | GenerateRequest, messages: list[dict[str, Any]], shape: str
) -> Response:
    """shape = 'chat' (message objects) or 'generate' (response strings)."""
    stream = body.stream
    if isinstance(body, GenerateRequest) and body.raw:
        req, path = build_completion_body(body, stream=True), COMPLETION_PATH
    else:
        req, path = build_openai_body(body, messages, stream=True), CHAT_PATH
    t0 = time.perf_counter()
    model_name = body.model or MODEL_ALIAS

    if stream:

        async def ndjson() -> AsyncIterator[str]:
            async for e in events(req, endpoint, t0, model_name, shape, path):
                yield json.dumps(e) + "\n"

        return StreamingResponse(ndjson(), media_type="application/x-ndjson")

    # Non-streaming: aggregate the stream into one Ollama object.
    content, thinking, final = [], [], None
    async for e in events(req, endpoint, t0, model_name, shape, path):
        if "error" in e:
            return JSONResponse(e, status_code=502)
        if e.get("done"):
            final = e
        else:
            body_part = e.get("message", {}) if shape == "chat" else e
            content.append(
                body_part.get("content", "") if shape == "chat" else e.get("response", "")
            )
            thinking.append(body_part.get("thinking", ""))
    assert final is not None
    if shape == "chat":
        final["message"]["content"] = "".join(content)
        if any(thinking):
            final["message"]["thinking"] = "".join(thinking)
    else:
        final["response"] = "".join(content)
        if any(thinking):
            final["thinking"] = "".join(thinking)
    return JSONResponse(final)


async def passthrough(
    method: str,
    url: str,
    endpoint: str,
    raw: bytes,
    headers: dict[str, str],
    t0: float,
) -> Response:
    INFLIGHT.inc()
    try:
        r = await client.request(method, url, content=raw or None, headers=headers)
        if r.status_code == 200 and "completions" in endpoint:
            try:
                j = r.json()
                record_timings(j.get("timings"), j.get("usage"))
            except Exception:
                pass
        REQS.labels(endpoint, str(r.status_code)).inc()
        return Response(
            r.content,
            status_code=r.status_code,
            media_type=r.headers.get("content-type", "application/json"),
        )
    except httpx.HTTPError as e:
        REQS.labels(endpoint, "upstream_unreachable").inc()
        return JSONResponse({"error": str(e)}, status_code=502)
    finally:
        INFLIGHT.dec()
        DUR.labels(endpoint).observe(time.perf_counter() - t0)


async def stream_passthrough(
    url: str, endpoint: str, raw: bytes, headers: dict[str, str], t0: float
) -> AsyncIterator[str]:
    INFLIGHT.inc()
    first, timings, usage, status = True, None, None, "200"
    try:
        async with client.stream("POST", url, content=raw, headers=headers) as r:
            status = str(r.status_code)
            async for line in r.aiter_lines():
                if line.startswith("data:") and line[5:].strip() not in (
                    "",
                    "[DONE]",
                ):
                    try:
                        ev = json.loads(line[5:])
                        timings = ev.get("timings", timings)
                        usage = ev.get("usage") or usage
                        if first and any(
                            (c.get("delta") or {}).get("content")
                            or (c.get("delta") or {}).get("tool_calls")
                            for c in ev.get("choices", [])
                        ):
                            TTFT.labels(endpoint).observe(time.perf_counter() - t0)
                            first = False
                    except json.JSONDecodeError:
                        pass
                yield line + "\n"
        record_timings(timings, usage)
    except httpx.HTTPError as e:
        status = "upstream_unreachable"
        yield f"data: {json.dumps({'error': str(e)})}\n\n"
    finally:
        INFLIGHT.dec()
        REQS.labels(endpoint, status).inc()
        DUR.labels(endpoint).observe(time.perf_counter() - t0)
