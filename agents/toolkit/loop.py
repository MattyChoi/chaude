"""The tool loop every agent runs: call the model, run the tools it asks for, repeat.

Shared by every pattern (team workers, the assistant).
"""

from __future__ import annotations

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig

from agents.toolkit.common import MAX_TOOL_STEPS
from agents.toolkit.compaction import compact
from agents.toolkit.context import ctx_from, worker_state
from agents.toolkit.llm import make_llm
from agents.toolkit.metrics import TOOL_CALLS, record_llm
from agents.toolkit.tools.base import IMAGE_MARKER
from agents.toolkit.tools.registry import REGISTRY


def _summarize(msgs: list[BaseMessage]) -> str:
    reply = make_llm(temperature=0.2, max_tokens=800).invoke(msgs)
    return str(reply.content)


def run_tool_loop(
    base_llm: BaseChatModel,
    messages: list[BaseMessage],
    node: str,
    cfg: RunnableConfig,
    max_steps: int = MAX_TOOL_STEPS,
) -> str:
    """Call the model, run the tools it asks for, repeat. cfg carries the run id and this
    worker's scratch dict; load_tools adds names to its active list and we re-bind the model."""
    ws = worker_state(cfg)
    ctx = ctx_from(cfg)
    bound: list[str] | None = None
    llm = None
    for _ in range(max_steps):
        # attach necessary tools to llm
        if llm is None or bound != ws["active"]:  # first step, or load_tools enabled more
            bound = list(ws["active"])
            llm = base_llm.bind_tools([REGISTRY[n] for n in bound if n in REGISTRY])

        # compact the messages if too long
        messages[:] = compact(messages, _summarize)

        # get reply
        reply = llm.invoke(messages)
        assert isinstance(reply, AIMessage)
        record_llm(node, reply)
        messages.append(reply)
        if not reply.tool_calls:
            return str(reply.content)

        # If reply.tool_calls, run each tool and add the results to the messages
        images: list[tuple[str, str]] = []
        for tc in reply.tool_calls:
            tool_name = tc["name"]
            tool = REGISTRY.get(tool_name) if tool_name in ws["active"] else None
            try:
                if tool is None:
                    out, status = (
                        f"tool {tool_name} is not enabled; use search_tools and load_tools",
                        "unknown",
                    )
                else:
                    out, status = str(tool.invoke(tc["args"], config=cfg)), "ok"
            except Exception as e:  # tool errors go back to the model so it can fix its call
                out, status = f"ERROR: {e}", "error"
            TOOL_CALLS.labels(tool_name, status).inc()
            ctx.log("tool", node=node, tool=tool_name, status=status)
            if out.startswith(IMAGE_MARKER):
                label = f"Image {len(images) + 1} ({tool_name} {tc['args'].get('path', '')})"
                images.append((label, out.removeprefix(IMAGE_MARKER)))
                out = f"{label} loaded; it is attached after this turn's tool results."
            messages.append(ToolMessage(content=out, tool_call_id=tc["id"] or tool_name))
        for label, url in images:  # OpenAI-style image input; needs a vision model + mmproj
            messages.append(
                HumanMessage(
                    content=[
                        {"type": "text", "text": f"{label}:"},
                        {"type": "image_url", "image_url": {"url": url}},
                    ]
                )
            )
    return str(messages[-1].content) + "\n\n(stopped: tool step limit reached)"
