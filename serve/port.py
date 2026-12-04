import itertools
import json
from typing import Any

from serve.common import MODEL_ALIAS
from serve.ollama_types import (
    ChatRequest,
    GenerateRequest,
    Message,
    Options,
)


def options_to_openai(options: Options | None) -> dict[str, Any]:
    opts: dict[str, Any] = dict(options or {})

    if not opts:
        return {}

    mapping = {
        "temperature": "temperature",
        "top_p": "top_p",
        "top_k": "top_k",
        "min_p": "min_p",
        "seed": "seed",
        "stop": "stop",
        "presence_penalty": "presence_penalty",
        "frequency_penalty": "frequency_penalty",
        "repeat_penalty": "repeat_penalty",
    }
    out = {v: opts[k] for k, v in mapping.items() if k in opts}
    if opts.get("num_predict") not in (None, -1, -2):  # -1/-2 mean "unlimited" in Ollama
        out["max_tokens"] = opts["num_predict"]
    return out


def format_to_openai(fmt: str | dict[str, Any] | None) -> dict[str, Any]:
    if fmt == "json":
        return {"type": "json_object"}
    if isinstance(fmt, dict):
        return {"type": "json_schema", "json_schema": {"name": "schema", "schema": fmt}}
    return {}


def build_openai_body(
    body: ChatRequest | GenerateRequest, messages: list[dict[str, Any]], stream: bool
) -> dict[str, Any]:
    req: dict[str, Any] = {"model": MODEL_ALIAS, "messages": messages, "stream": stream}
    req.update(options_to_openai(body.options))
    if rf := format_to_openai(body.format):
        req["response_format"] = rf
    if isinstance(body, ChatRequest) and body.tools:
        req["tools"] = body.tools
    if body.think is not None:
        req["chat_template_kwargs"] = {"enable_thinking": bool(body.think)}
    if stream:
        req["stream_options"] = {"include_usage": True}
    return req


def build_completion_body(body: GenerateRequest, stream: bool) -> dict[str, Any]:
    """Raw mode: /v1/completions with the prompt verbatim (no chat template)."""
    req: dict[str, Any] = {"model": MODEL_ALIAS, "prompt": body.prompt, "stream": stream}
    req.update(options_to_openai(body.options))
    if rf := format_to_openai(body.format):
        req["response_format"] = rf
    if stream:
        req["stream_options"] = {"include_usage": True}
    return req


def messages_to_openai(msgs: list[Message]) -> list[dict[str, Any]]:
    """Ollama has no tool-call IDs; OpenAI requires them. Invent IDs for each
    assistant tool call, then hand them out in order to the following tool results."""
    ids, pending, out = itertools.count(), [], []
    for m in msgs:
        role = m.get("role", "user")
        content: str | list[dict[str, Any]] = m.get("content", "") or ""
        if images := m.get("images"):
            content = [{"type": "text", "text": content}] + [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img}"}}
                for img in images
            ]
        msg: dict[str, Any] = {"role": role, "content": content}
        if role == "assistant" and (tool_calls := m.get("tool_calls")):
            msg["tool_calls"] = []
            for tc in tool_calls:
                tid = f"call_{next(ids)}"
                pending.append(tid)
                args = tc["function"].get("arguments", {})
                msg["tool_calls"].append(
                    {
                        "id": tid,
                        "type": "function",
                        "function": {
                            "name": tc["function"]["name"],
                            "arguments": args if isinstance(args, str) else json.dumps(args),
                        },
                    }
                )
        if role == "tool":
            msg["tool_call_id"] = m.get("tool_call_id") or (
                pending.pop(0) if pending else f"call_{next(ids)}"
            )
            if tool_name := m.get("tool_name"):
                msg["name"] = tool_name
        out.append(msg)
    return out
