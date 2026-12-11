"""Route the chatbot and give it the necessary tools

The router picks one of three routes for every message:
    quick      -> straight to the model (normal chat)
    knowledge  -> the RAG pipeline (company documents, with citations)
    task       -> the agent swarm, with live progress in the chat

Routing is deliberately not left to the chat model mid-answer: a 3B-active model decides
"should I delegate?" unreliably. Instead: overrides (/swarm, /quick, /kb) -> cheap rules ->
one small JSON classifier call. The decision is shown at the top of the reply.

When a swarm worker asks a question (ask_user) or a tool needs approval, the question is sent
as the assistant's reply and the run keeps waiting. The user's next message in the same chat
is delivered to the run as the answer, and the reply streams the rest of the run.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Literal

import httpx
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ValidationError

from agents.swarm.llm import make_llm
from agents.swarm.tasks import ROUTER

Route = Literal["quick", "knowledge", "task"]

OVERRIDES: dict[str, Route] = {"/swarm": "task", "/quick": "quick", "/kb": "knowledge"}


class Decision(BaseModel):
    route: Route
    reason: str = ""


@dataclass
class Routed:
    route: Route
    source: str  # override | rule | classifier | fallback | pending | model
    text: str  # the user's message, with any override prefix removed
    silent: bool = False  # Open WebUI background tasks: no route note


def _text(content: Any) -> str:
    """OpenAI message content is a string or a list of parts; keep the text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(p.get("text", "") for p in content if isinstance(p, dict))
    return ""


def last_user_index(messages: list[dict[str, Any]]) -> int | None:
    return next(
        (i for i in reversed(range(len(messages))) if messages[i].get("role") == "user"), None
    )


def last_user_msg(messages: list[dict[str, Any]]) -> str:
    i = last_user_index(messages)
    return "" if i is None else _text(messages[i].get("content"))


def _split_override(text: str) -> tuple[Route, str] | None:
    """(route, rest) if text starts with an override like /kb, else None."""
    text = text.strip()
    for prefix, route in OVERRIDES.items():
        if text == prefix or text.startswith(prefix + " "):
            return route, text[len(prefix) :].strip()
    return None


def strip_override(content: Any) -> Any:
    """The message content without its override prefix. List content keeps its other parts
    (images, files): only the first non-empty text part loses the prefix."""
    if isinstance(content, str):
        split = _split_override(content)
        return split[1] if split else content
    if not isinstance(content, list):
        return content
    for i, part in enumerate(content):
        if isinstance(part, dict) and part.get("text", "").strip():
            split = _split_override(part["text"])
            if not split:
                return content
            kept = [{**part, "text": split[1]}] if split[1] else []  # "/kb" + image: drop it
            return [*content[:i], *kept, *content[i + 1 :]]
    return content


def classify(text: str) -> tuple[Route, str]:
    """One small JSON call to the model. Any failure means a normal chat answer."""
    try:
        llm = make_llm(temperature=0.0, max_tokens=120, json_mode=True)
        reply = llm.invoke([SystemMessage(ROUTER), HumanMessage(text[:4000])])
        raw = re.sub(r"<think>.*?</think>", "", str(reply.content), flags=re.S)
        m = re.search(r"\{.*\}", raw, flags=re.S)
        d = Decision.model_validate(json.loads(m.group(0) if m else raw))
        return d.route, "classifier"
    except (ValidationError, ValueError, httpx.HTTPError):
        return "quick", "fallback"


def route_message(messages: list[dict[str, Any]], forced: Route | None = None) -> Routed:
    text = last_user_msg(messages).strip()
    if text.startswith("### Task:"):  # Open WebUI's own title/tag/follow-up requests
        return Routed("quick", "rule", text, silent=True)
    if split := _split_override(text):
        return Routed(split[0], "override", split[1])
    if forced:
        return Routed(forced, "model", text)
    if len(text) < 25 or len(text.split()) <= 4:  # "hi", "thanks!", "what's 2+2"
        return Routed("quick", "rule", text)
    route, source = classify(text)
    return Routed(route, source, text)
