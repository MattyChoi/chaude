"""Minimal stand-in for llama-server (OpenAI API + timings with draft stats). Test-only.

Started by tests/test_stack.py inside the workspace venv (uv run --all-packages).
"""

import json
import time

from fastapi import FastAPI, Request
from fastapi.responses import PlainTextResponse, StreamingResponse

app = FastAPI()


def decide(body: dict) -> dict:
    msgs = body.get("messages", [])
    system = next((m["content"] for m in msgs if m["role"] == "system"), "")
    if "planner" in system:
        return {
            "content": json.dumps(
                {
                    "subtasks": [
                        {"id": 1, "role": "researcher", "instruction": "Explain the idea"},
                        {"id": 2, "role": "analyst", "instruction": "Compute the speedup"},
                        {"id": 3, "role": "coder", "instruction": "Write a snippet"},
                    ]
                }
            )
        }
    if "strict reviewer" in system:
        # reject once, then approve -> exercises revision loop
        approved = "Reviewer feedback" in json.dumps(msgs) or "REVISED" in json.dumps(msgs)
        return {"content": json.dumps({"approved": approved, "feedback": "add more numbers"})}
    if body.get("tools") and not any(m["role"] == "tool" for m in msgs):
        names = [t["function"]["name"] for t in body["tools"]]
        if "calculator" in names:
            return {
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {
                            "name": "calculator",
                            "arguments": json.dumps({"expression": "(1-0.7**4)/(1-0.7)"}),
                        },
                    }
                ]
            }
        if "write_file" in names:
            return {
                "tool_calls": [
                    {
                        "id": "c2",
                        "type": "function",
                        "function": {
                            "name": "write_file",
                            "arguments": json.dumps(
                                {"path": "demo/hello.py", "content": "print('hi')\n"}
                            ),
                        },
                    }
                ]
            }
    if any(m["role"] == "tool" for m in msgs):
        return {"content": f"Tool said: {msgs[-1]['content']}"}
    if "lead" in system:
        return {
            "content": "REVISED final answer"
            if "Reviewer feedback" in json.dumps(msgs)
            else "first draft"
        }
    return {"content": "Hello from the mock Qwen."}


TIMINGS = {
    "prompt_n": 42,
    "prompt_ms": 30.0,
    "predicted_n": 8,
    "predicted_ms": 80.0,
    "predicted_per_second": 100.0,
    "draft_n": 9,
    "draft_n_accepted": 6,
}


@app.post("/v1/chat/completions")
async def chat(request: Request):
    body = await request.json()
    d = decide(body)
    if not body.get("stream"):
        msg = {"role": "assistant", "content": d.get("content")}
        if "tool_calls" in d:
            msg["tool_calls"] = d["tool_calls"]
        return {
            "id": "x",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": body["model"],
            "choices": [
                {
                    "index": 0,
                    "message": msg,
                    "finish_reason": "tool_calls" if "tool_calls" in d else "stop",
                }
            ],
            "usage": {"prompt_tokens": 42, "completion_tokens": 8, "total_tokens": 50},
            "timings": TIMINGS,
        }

    def gen():
        base = {
            "id": "x",
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": body["model"],
        }
        if "tool_calls" in d:
            tc = d["tool_calls"][0]
            yield (
                "data: "
                + json.dumps(
                    {
                        **base,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "id": tc["id"],
                                            "type": "function",
                                            "function": {
                                                "name": tc["function"]["name"],
                                                "arguments": "",
                                            },
                                        }
                                    ]
                                },
                            }
                        ],
                    }
                )
                + "\n\n"
            )
            yield (
                "data: "
                + json.dumps(
                    {
                        **base,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "function": {"arguments": tc["function"]["arguments"]},
                                        }
                                    ]
                                },
                            }
                        ],
                    }
                )
                + "\n\n"
            )
            fr = "tool_calls"
        else:
            yield (
                "data: "
                + json.dumps(
                    {**base, "choices": [{"index": 0, "delta": {"reasoning_content": "hmm"}}]}
                )
                + "\n\n"
            )
            for w in d["content"].split(" "):
                yield (
                    "data: "
                    + json.dumps({**base, "choices": [{"index": 0, "delta": {"content": w + " "}}]})
                    + "\n\n"
                )
            fr = "stop"
        yield (
            "data: "
            + json.dumps(
                {
                    **base,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": fr}],
                    "timings": TIMINGS,
                }
            )
            + "\n\n"
        )
        yield (
            "data: "
            + json.dumps(
                {**base, "choices": [], "usage": {"prompt_tokens": 42, "completion_tokens": 8}}
            )
            + "\n\n"
        )
        yield "data: [DONE]\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")


@app.get("/v1/models")
async def models():
    return {"object": "list", "data": [{"id": "qwen4-35b-a3b", "object": "model"}]}


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/props")
async def props():
    return {"chat_template": "{{ messages }}", "default_generation_settings": {"n_ctx": 32768}}


@app.get("/metrics")
async def metrics():
    return PlainTextResponse("llamacpp:tokens_predicted_total 8\n")
