"""LLM factory: ChatOpenAI against the shim's /v1, or ChatOllama against its Ollama API."""

from __future__ import annotations

from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import SecretStr

from agents.toolkit.common import BACKEND, BASE_URL, MODEL, THINKING


def make_llm(
    temperature: float = 0.6, max_tokens: int = 2048, json_mode: bool = False
) -> BaseChatModel:
    if BACKEND == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            base_url=BASE_URL,
            model=MODEL,
            temperature=temperature,
            num_predict=max_tokens,
            reasoning=THINKING,
            format="json" if json_mode else None,
        )
    from langchain_openai import ChatOpenAI

    extra: dict[str, Any] = {"chat_template_kwargs": {"enable_thinking": THINKING}}
    kwargs: dict[str, Any] = {"response_format": {"type": "json_object"}} if json_mode else {}

    return ChatOpenAI(
        base_url=f"{BASE_URL}/v1",
        api_key=SecretStr("sk-local"),
        model=MODEL,
        temperature=temperature,
        max_completion_tokens=max_tokens,
        timeout=600,
        extra_body=extra,
        model_kwargs=kwargs,
    )
