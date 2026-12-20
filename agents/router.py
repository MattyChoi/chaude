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
is delivered to the run as the answer, unless answers_question() decides it ignores the
question (an override, or a classifier call for longer replies), and the reply streams the
rest of the run.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Literal

import httpx
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, ValidationError

from agents.toolkit.chat_prompts import ANSWER_CHECK, ROUTER
from agents.toolkit.llm import make_llm

Route = Literal["quick", "knowledge", "task"]

OVERRIDES: dict[str, Route] = {"/swarm": "task", "/quick": "quick", "/kb": "knowledge"}


class Decision(BaseModel):
    route: Route
    reason: str = ""


class AnswerCheck(BaseModel):
    answers_question: bool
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


def is_override(text: str) -> bool:
    return _split_override(text) is not None


def is_openwebui_task(text: str) -> bool:
    """Open WebUI's own title/tag/follow-up requests, sent in the chat's name."""
    return text.strip().startswith("### Task:")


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


def _is_short(text: str) -> bool:
    return len(text) < 20 or len(text.split()) <= 4  # "hi", "thanks!", "3.12", "use pandas"


def _ask_json[T: BaseModel](system: str, text: str, schema: type[T]) -> T:
    """One small JSON call to the model. Raises ValidationError, ValueError or HTTPError."""
    llm = make_llm(temperature=0.0, max_tokens=120, json_mode=True)
    reply = llm.invoke([SystemMessage(system), HumanMessage(text[:4000])])
    raw = re.sub(r"<think>.*?</think>", "", str(reply.content), flags=re.S)
    m = re.search(r"\{.*\}", raw, flags=re.S)
    return schema.model_validate(json.loads(m.group(0) if m else raw))


def classify(text: str) -> tuple[Route, str]:
    """Any failure means a normal chat answer."""
    try:
        return _ask_json(ROUTER, text, Decision).route, "classifier"
    except (ValidationError, ValueError, httpx.HTTPError):
        return "quick", "fallback"


def answers_question(question: str, kind: str, reply: str) -> tuple[bool, str]:
    """(is the reply an answer to the open question?, source). Overrides -> cheap rules ->
    one small classifier call. Any failure counts as an answer, as before the classifier:
    a real answer misread as a new request would leave the team without it."""
    reply = reply.strip()
    if is_override(reply):
        return False, "override"
    if kind == "approval":  # yes approves, anything else declines; a model never decides that
        return True, "rule"
    if _is_short(reply):
        return True, "rule"
    try:
        text = f"Question from the team:\n{question[:1500]}\n\nUser's message:\n{reply}"
        return _ask_json(ANSWER_CHECK, text, AnswerCheck).answers_question, "classifier"
    except (ValidationError, ValueError, httpx.HTTPError):
        return True, "fallback"


def route_message(messages: list[dict[str, Any]], forced: Route | None = None) -> Routed:
    text = last_user_msg(messages).strip()
    if is_openwebui_task(text):
        return Routed("quick", "rule", text, silent=True)
    if split := _split_override(text):
        return Routed(split[0], "override", split[1])
    if forced:
        return Routed(forced, "model", text)
    if _is_short(text):
        return Routed("quick", "rule", text)
    route, source = classify(text)
    return Routed(route, source, text)
