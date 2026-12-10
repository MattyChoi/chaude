"""Keep a worker's conversation inside the model's context window.

Every tool result is appended to the conversation, so a long tool loop grows until
llama-server rejects the request. Two stages, like Claude's own compaction:

1. Trim: old tool results (the bulkiest part) shrink to their first few hundred characters.
2. Summarize: if that isn't enough, the middle of the conversation is replaced with a short
   LLM-written summary. The system prompt, the task and the recent turns stay as they are.
"""

from __future__ import annotations

import os
from collections.abc import Callable

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)

BUDGET = int(os.environ.get("AGENT_CONTEXT_BUDGET", "24000"))  # tokens for the conversation
KEEP_RECENT = 6  # messages always kept verbatim at the end
TRIM_TO = 600
Summarizer = Callable[[list[BaseMessage]], str]


def estimate_tokens(msgs: list[BaseMessage]) -> int:
    chars = sum(len(m.content) if isinstance(m.content, str) else 1500 for m in msgs)
    chars += sum(len(str(getattr(m, "tool_calls", ""))) for m in msgs)
    return int(chars / 3.5)


def _tail_start(msgs: list[BaseMessage]) -> int:
    """Index where the verbatim tail begins, moved back so it never starts with a ToolMessage
    (a tool result without the assistant message that requested it is an API error)."""
    i = max(2, len(msgs) - KEEP_RECENT)
    while i > 2 and isinstance(msgs[i], ToolMessage):
        i -= 1
    return i


def compact(msgs: list[BaseMessage], summarize: Summarizer | None = None) -> list[BaseMessage]:
    if estimate_tokens(msgs) <= BUDGET:
        return msgs
    tail = _tail_start(msgs)
    out = list(msgs)
    for i in range(2, tail):  # stage 1: trim old tool results
        m = out[i]
        if isinstance(m, ToolMessage) and isinstance(m.content, str) and len(m.content) > TRIM_TO:
            cut = len(m.content) - TRIM_TO
            out[i] = ToolMessage(
                content=m.content[:TRIM_TO]
                + f"\n[trimmed {cut} chars; call the tool again if you need the rest]",
                tool_call_id=m.tool_call_id,
            )
    if estimate_tokens(out) <= BUDGET or summarize is None or tail <= 2:
        return out
    middle = out[2:tail]  # stage 2: summarize everything between the task and the recent tail
    transcript = "\n".join(f"{type(m).__name__}: {str(m.content)[:2000]}" for m in middle)
    summary = summarize(
        [
            SystemMessage(
                "Summarize this agent work log for the agent itself: facts found, files "
                "changed, commands run and their results, decisions, and what is still left "
                "to do. Be concise."
            ),
            HumanMessage(transcript[:60000]),
        ]
    )
    note = HumanMessage(f"(Summary of your earlier steps, compacted to save context)\n{summary}")
    rest = out[tail:]
    if rest and not isinstance(rest[0], (AIMessage, HumanMessage)):
        rest = rest[1:]

    # The task, LLM summary of middle messages, recebt nessages
    return [*out[:2], note, *rest]
