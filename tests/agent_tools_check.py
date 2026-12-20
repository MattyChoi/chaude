"""Offline checks for the agent tools. No GPU, no internet.

Run directly (`uv run python tests/agent_tools_check.py`) or through pytest
(tests/test_agent_tools.py runs this file in a subprocess, so its environment variables
never leak into other tests).

Starts the real sandbox service, a fake SearXNG + web server, and a real MCP
server (stdio) as local processes; drives the tool loop with a scripted model.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

ROOT = Path(__file__).resolve().parent.parent
TMP = Path(tempfile.mkdtemp(prefix="agent-tools-"))
WS, STATE = TMP / "workspace", TMP / "state"
WS.mkdir()


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port: int = s.getsockname()[1]
        return port


SANDBOX_PORT, WEB_PORT = free_port(), free_port()
os.environ.update(
    {
        "WORKSPACE_DIR": str(WS),
        "AGENT_STATE_DIR": str(STATE),
        "SANDBOX_URL": f"http://127.0.0.1:{SANDBOX_PORT}",
        "SEARXNG_URL": f"http://127.0.0.1:{WEB_PORT}",
        "FETCH_ALLOW_HOSTS": "127.0.0.1",  # let fetch_url reach the fake web server
        "SKILLS_DIR": str(ROOT / "agents" / "skills"),
        "MCP_CONFIG": str(TMP / "mcp.json"),
        "SANDBOX_WORKDIR": str(WS),
        "AGENT_APPROVAL_MODE": "ask",
        "AGENT_APPROVE_TOOLS": "schedule_task,browser_type",
        "AGENT_CONTEXT_BUDGET": "2000",
    }
)

FAKE_WEB = """
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, RedirectResponse
app = FastAPI()
@app.get("/search")
def search(q: str, format: str):
    hit = {"title": "Result for " + q, "url": "http://127.0.0.1/page", "content": "snippet"}
    return {"results": [hit]}
@app.get("/page", response_class=HTMLResponse)
def page():
    sentence = "Speculative decoding drafts several tokens and verifies them in one pass. "
    body = "<p>" + sentence * 5 + "</p>"
    head = "<html><head><title>T</title></head><body><nav>menu</nav>"
    return head + "<article><h1>MTP explained</h1>" + body + "</article></body></html>"
@app.get("/to-private")
def to_private():
    return RedirectResponse("http://10.0.0.1/secret")
"""

MCP_SERVER = '''
from mcp.server.fastmcp import FastMCP
mcp = FastMCP("demo")
@mcp.tool()
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b
mcp.run()
'''


def wait_http(url: str, timeout: float = 30) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            urllib.request.urlopen(url, timeout=1)
            return
        except Exception:
            time.sleep(0.2)
    raise RuntimeError(f"{url} did not come up")


def make_pdf(path: Path, text: str) -> None:
    """A minimal one-page PDF with a text layer, built by hand."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out, offsets = b"%PDF-1.4\n", []
    for i, o in enumerate(objs, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + o + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    out += b"".join(b"%010d 00000 n \n" % off for off in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    path.write_bytes(out)


def main() -> None:
    procs = []
    try:
        # ---------------------------------------------------------------- services
        procs.append(
            subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "uvicorn",
                    "server:app",
                    "--port",
                    str(SANDBOX_PORT),
                    "--log-level",
                    "warning",
                ],
                cwd=ROOT / "sandbox",
                env={**os.environ, "SANDBOX_WORKDIR": str(WS)},
            )
        )
        (TMP / "fake_web.py").write_text(FAKE_WEB)
        procs.append(
            subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "uvicorn",
                    "fake_web:app",
                    "--port",
                    str(WEB_PORT),
                    "--log-level",
                    "warning",
                ],
                cwd=TMP,
            )
        )
        (TMP / "mcp_server.py").write_text(MCP_SERVER)
        (TMP / "mcp.json").write_text(
            json.dumps(
                {
                    "mcpServers": {
                        "demo": {
                            "command": sys.executable,
                            "args": [str(TMP / "mcp_server.py")],
                            "transport": "stdio",
                            "approve": True,
                        }
                    }
                }
            )
        )
        wait_http(f"http://127.0.0.1:{SANDBOX_PORT}/health")
        wait_http(f"http://127.0.0.1:{WEB_PORT}/search?q=x&format=json")

        sys.path.insert(0, str(ROOT))
        from langchain_core.language_models import BaseChatModel
        from langchain_core.messages import (
            AIMessage,
            BaseMessage,
            HumanMessage,
            SystemMessage,
            ToolMessage,
        )
        from langchain_core.runnables import RunnableConfig
        from langchain_core.tools import BaseTool

        from agents.toolkit import compaction, context
        from agents.toolkit.context import RunContext, new_run, worker_state
        from agents.toolkit.tools import base as tools
        from agents.toolkit.tools import scheduler, web
        from agents.toolkit.tools.registry import REGISTRY, starting_tools

        def cfg_for(ctx: RunContext, **worker: Any) -> RunnableConfig:
            return {
                "configurable": {
                    "run_id": ctx.run_id,
                    "worker": {"active": [], "depth": 0, **worker},
                }
            }

        ctx = new_run("t")
        cfg = cfg_for(ctx)

        # ------------------------------------------------------------ edit / search
        (WS / "src").mkdir()
        (WS / "src/app.py").write_text("def f():\n    return 1\n\ndef g():\n    return 1\n")
        try:
            REGISTRY["edit_file"].invoke(
                {"path": "src/app.py", "old_text": "return 1", "new_text": "return 2"}
            )
            raise AssertionError("ambiguous edit should fail")
        except ValueError as e:
            assert "2 times" in str(e)
        REGISTRY["edit_file"].invoke(
            {
                "path": "src/app.py",
                "old_text": "def g():\n    return 1",
                "new_text": "def g():\n    return 3",
            }
        )
        assert (
            "return 3" in (WS / "src/app.py").read_text()
            and "return 1" in (WS / "src/app.py").read_text()
        )
        REGISTRY["edit_file"].invoke(
            {"path": "src/app.py", "old_text": "return", "new_text": "yield", "replace_all": True}
        )
        assert (WS / "src/app.py").read_text().count("yield") == 2
        try:
            REGISTRY["edit_file"].invoke({"path": "../escape.py", "old_text": "a", "new_text": "b"})
            raise AssertionError("path escape should fail")
        except ValueError:
            pass
        assert REGISTRY["find_files"].invoke({"pattern": "**/*.py"}) == "src/app.py"
        assert "src/app.py:2:" in REGISTRY["grep"].invoke({"pattern": r"yield \d", "glob": "*.py"})
        print("ok  edit_file (unique / ambiguous / replace_all / sandboxed), find_files, grep")

        # ----------------------------------------------------------- pdf / image
        make_pdf(WS / "doc.pdf", "Quarterly GPU budget is 42 units")
        out = REGISTRY["read_pdf"].invoke({"path": "doc.pdf", "pages": "1"})
        assert "1 pages total" in out and "42 units" in out, out
        (WS / "chart.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 32)
        assert "vision is off" in REGISTRY["view_image"].invoke({"path": "chart.png"})
        tools.VISION = True
        assert (
            REGISTRY["view_image"]
            .invoke({"path": "chart.png"})
            .startswith(tools.IMAGE_MARKER + "data:image/png")
        )
        print("ok  read_pdf, view_image (off by default, data URL when on)")

        # ------------------------------------------------------------ todo / ask
        out = REGISTRY["todo_write"].invoke(
            {"todos": [{"content": "read code", "status": "done"}, {"content": "write tests"}]},
            config=cfg,
        )
        assert out.splitlines() == ["[x] read code", "[ ] write tests"]
        assert (
            REGISTRY["todo_read"].invoke({}, config=cfg).endswith("write tests")
            and len(ctx.todos) == 2
        )
        assert "most reasonable assumption" in REGISTRY["ask_user"].invoke(
            {"question": "Which DB?"}, config=cfg
        )
        ictx = new_run("t", interactive=True)
        result: dict[str, str] = {}
        th = threading.Thread(
            target=lambda: result.update(
                a=REGISTRY["ask_user"].invoke({"question": "Which DB?"}, config=cfg_for(ictx))
            )
        )
        th.start()
        for _ in range(50):
            if ictx.pending:
                break
            time.sleep(0.05)
        qid = next(iter(ictx.pending))
        assert ictx.answer(qid, "Postgres")
        th.join(5)
        assert result["a"] == "User answered: Postgres"
        print(
            "ok  todo_write/todo_read share run state; ask_user (unattended + answered by a person)"
        )

        # --------------------------------------------------------- memory / skills
        assert REGISTRY["remember"].invoke({"fact": "The user prefers  uv over pip."}) == "saved"
        try:
            REGISTRY["remember"].invoke({"fact": "api_key: sk-123"})
            raise AssertionError("secret should be refused")
        except ValueError:
            pass
        assert "uv over pip" in REGISTRY["recall"].invoke({"query": "pip or uv?"})
        assert "uv over pip" in tools.memory_snippet() and (STATE / "MEMORY.md").exists()
        assert not (WS / ".memory").exists()  # memory is outside the shared workspace
        assert "python-testing" in tools.skills_snippet()
        assert "pytest" in REGISTRY["load_skill"].invoke({"name": "python-testing"})
        assert "unknown skill" in REGISTRY["load_skill"].invoke({"name": "nope"})
        print("ok  remember/recall (secrets refused, stored outside the workspace), skills")

        # ------------------------------------------------------------- sandbox
        r = REGISTRY["run_python"].invoke(
            {"code": "open('out.txt','w').write('hi')\nprint(sum(range(10)))"}, config=cfg
        )
        assert "exit code 0" in r and "45" in r and (WS / "out.txt").read_text() == "hi", r
        r = REGISTRY["run_shell"].invoke({"command": "echo oops >&2; exit 3"}, config=cfg)
        assert "exit code 3" in r and "oops" in r, r
        r = REGISTRY["run_shell"].invoke(
            {"command": "sleep 30 & sleep 30", "timeout": 1}, config=cfg
        )
        assert "TIMED OUT" in r, r
        r = REGISTRY["run_python"].invoke(
            {"code": "import os; print(sorted(os.environ))"}, config=cfg
        )
        assert "SANDBOX_URL" not in r and "AGENT_STATE_DIR" not in r, (
            r
        )  # no env leaks into the sandbox
        print("ok  run_python / run_shell in the sandbox (output, exit codes, timeout, clean env)")

        # ----------------------------------------------------------------- web
        for bad in (
            "http://localhost:6333/collections",
            "http://10.1.2.3/",
            "file:///etc/passwd",
            "http://169.254.169.254/latest/meta-data",
        ):
            try:
                web.check_public(bad)
                raise AssertionError(f"{bad} should be blocked")
            except ValueError:
                pass
        assert "Result for mtp" in REGISTRY["web_search"].invoke({"query": "mtp"})
        page = REGISTRY["fetch_url"].invoke({"url": f"http://127.0.0.1:{WEB_PORT}/page"})
        assert "MTP explained" in page and "<untrusted_content>" in page and "menu" not in page, (
            page
        )
        try:
            REGISTRY["fetch_url"].invoke({"url": f"http://127.0.0.1:{WEB_PORT}/to-private"})
            raise AssertionError("redirect to a private IP should be blocked")
        except ValueError as e:
            assert "non-public" in str(e)
        print("ok  web_search (SearXNG API), fetch_url (Markdown, SSRF guard incl. redirects)")

        # ----------------------------------------------------------- approvals
        assert ctx.approve("read_file", "x") == (True, "not required")
        assert ctx.approve("schedule_task", "x")[0] is False  # unattended run: nobody to approve
        context.APPROVAL_MODE = "auto"
        assert ctx.approve("schedule_task", "x") == (True, "auto-approved")
        context.APPROVAL_MODE = "ask"
        print("ok  approvals: only listed tools need one; refused when nobody can answer")

        # ---------------------------------------------------------- scheduling
        fired: list[tuple[str, str]] = []
        scheduler.start(lambda task, swarm: fired.append((task, swarm)))
        out = REGISTRY["schedule_task"].invoke(
            {"name": "daily", "cron": "0 8 * * 1-5", "task": "Summarize Jira"}, config=cfg
        )
        assert out.startswith("Not scheduled"), out
        context.APPROVAL_MODE = "auto"
        try:
            REGISTRY["schedule_task"].invoke(
                {"name": "bad", "cron": "every day", "task": "x"}, config=cfg
            )
            raise AssertionError("bad cron should fail")
        except ValueError:
            pass
        assert "scheduled 'daily'" in REGISTRY["schedule_task"].invoke(
            {"name": "daily", "cron": "0 8 * * 1-5", "task": "Summarize Jira"}, config=cfg
        )
        context.APPROVAL_MODE = "ask"
        assert "daily: 0 8 * * 1-5" in REGISTRY["list_schedules"].invoke({})
        assert scheduler.jobs() == ["daily"]
        assert (STATE / "schedules.json").exists()
        scheduler.fire_now("daily")  # what a firing does
        assert fired == [("Summarize Jira", "")]  # created outside a swarm run: default
        REGISTRY["cancel_schedule"].invoke({"name": "daily"})
        assert scheduler.jobs() == []
        assert "no schedules" in REGISTRY["list_schedules"].invoke({})
        print("ok  schedule_task (approval, cron validation, persisted, fires a run), list/cancel")

        # ------------------------------------------------------------------ MCP
        assert "mcp__demo__add" in REGISTRY, sorted(REGISTRY)
        assert REGISTRY["mcp__demo__add"].invoke({"a": 2, "b": 3}, config=cfg).startswith("Not run")
        context.APPROVAL_MODE = "auto"
        assert REGISTRY["mcp__demo__add"].invoke({"a": 2, "b": 3}, config=cfg) == "5"
        context.APPROVAL_MODE = "ask"
        print("ok  MCP server tools loaded from mcp.json and callable (approval honoured)")

        # -------------------------------------------- tool search, load, delegate
        assert "browser_open" in REGISTRY["search_tools"].invoke(
            {"query": "browser javascript page"}
        )
        assert "mcp__demo__add" in REGISTRY["search_tools"].invoke({"query": "add integers"})
        wcfg = cfg_for(ctx, active=["load_tools"])
        assert "enabled: browser_open" in REGISTRY["load_tools"].invoke(
            {"names": ["browser_open", "nope"]}, config=wcfg
        )
        assert "browser_open" in worker_state(wcfg)["active"]
        assert "delegate" not in starting_tools(
            "coder", depth=1
        ) and "run_python" in starting_tools("coder")
        import agents.toolkit.patterns.team as graph
        from agents.toolkit.loop import run_tool_loop

        calls: list[tuple[str, int]] = []

        def fake_run_worker(
            role: str,
            instruction: str,
            task: str,
            run_id: str,
            depth: int = 0,
            context: str = "",
            swarm: str = "",
        ) -> str:
            calls.append((role, depth))
            return "helper done"

        graph.run_worker = fake_run_worker
        dctx = new_run("t")
        assert REGISTRY["delegate"].invoke(
            {"role": "analyst", "instruction": "x"}, config=cfg_for(dctx)
        ) == "helper done" and calls == [("analyst", 1)]
        assert "can't delegate" in REGISTRY["delegate"].invoke(
            {"role": "analyst", "instruction": "x"}, config=cfg_for(dctx, depth=1)
        )
        dctx.delegations = 99
        assert "budget" in REGISTRY["delegate"].invoke(
            {"role": "analyst", "instruction": "x"}, config=cfg_for(dctx)
        )
        print("ok  search_tools / load_tools (incl. MCP), delegate (depth and budget limits)")

        # ---------------------------------------------------------- compaction
        big = "x" * 4000
        msgs = [SystemMessage("s"), HumanMessage("task")]
        for i in range(6):
            msgs += [
                AIMessage("", tool_calls=[{"id": f"c{i}", "name": "read_file", "args": {}}]),
                ToolMessage(big, tool_call_id=f"c{i}"),
            ]
        trimmed = compaction.compact(list(msgs))
        assert (
            "[trimmed" in trimmed[3].content and trimmed[-1].content == big
        )  # recent result kept whole
        compaction.BUDGET = 300
        summed = compaction.compact(list(msgs), summarize=lambda m: "did stuff")
        assert "did stuff" in summed[2].content and not isinstance(summed[3], ToolMessage)
        compaction.BUDGET = 2000
        print("ok  compaction: old tool results trimmed, then summarized; tail starts cleanly")

        # ----------------------------------------- tool loop with a scripted model
        class Scripted:
            def __init__(self, replies: list[AIMessage]) -> None:
                self.replies = replies
                self.bound: list[list[str]] = []
                self.seen: list[BaseMessage] = []

            def bind_tools(self, ts: list[BaseTool]) -> Scripted:
                self.bound.append(sorted(t.name for t in ts))
                return self

            def invoke(self, messages: list[BaseMessage]) -> AIMessage:
                self.seen = list(messages)
                return self.replies.pop(0)

        def call(name: str, args: dict[str, Any], i: int) -> AIMessage:
            return AIMessage("", tool_calls=[{"id": f"t{i}", "name": name, "args": args}])

        model = Scripted(
            [
                call("browser_open", {"url": "x"}, 0),
                call("load_tools", {"names": ["view_image"]}, 1),
                call("view_image", {"path": "chart.png"}, 2),
                AIMessage("It is a chart."),
            ]
        )
        lctx = new_run("t")
        lcfg = cfg_for(lctx, active=starting_tools("analyst"))
        loop_msgs: list[BaseMessage] = [SystemMessage("s"), HumanMessage("look at chart.png")]
        out = run_tool_loop(cast(BaseChatModel, model), loop_msgs, "worker:analyst", lcfg)
        assert out == "It is a chart."
        assert "not enabled" in loop_msgs[3].content  # browser_open wasn't loaded
        assert len(model.bound) == 2 and "view_image" in model.bound[1]  # re-bound after load_tools
        img = next(
            m for m in loop_msgs if isinstance(m, HumanMessage) and isinstance(m.content, list)
        )
        part = img.content[1]
        assert isinstance(part, dict)
        assert part["image_url"]["url"].startswith("data:image/png;base64,")
        assert [e["tool"] for e in lctx.events if e["kind"] == "tool"] == [
            "browser_open",
            "load_tools",
            "view_image",
        ]
        print("ok  tool loop: unknown tools refused, load_tools re-binds, images, events logged")

        # --------------------------------------------------- interactive runs API
        from fastapi.testclient import TestClient

        import agents.server as server

        class AskingGraph:
            def invoke(self, inp: dict[str, Any], config: RunnableConfig | None = None) -> Any:
                ans = REGISTRY["ask_user"].invoke({"question": "Which region?"}, config=config)
                return {"final": ans, "subtasks": [], "results": []}

            def stream(
                self,
                inp: dict[str, Any],
                config: RunnableConfig | None = None,
                stream_mode: str | None = None,
            ) -> Iterator[dict[str, Any]]:
                out = self.invoke(inp, config)  # "values" from _execute, "updates" from /run
                yield out if stream_mode == "values" else {"critic": {"final": out["final"]}}

        server.GRAPHS["research"] = cast(Any, AskingGraph())
        tc = TestClient(server.app)

        # The async endpoints must make their Redis calls off the event loop (to_thread).
        import asyncio as aio
        import traceback

        on_loop: list[str] = []
        real_r = cast(Any, context).r

        def r_off_loop() -> Any:
            try:
                aio.get_running_loop()
            except RuntimeError:  # a worker thread: fine
                return real_r()
            on_loop.append("".join(traceback.format_stack(limit=4)[:-1]))
            return real_r()

        cast(Any, context).r = cast(Any, server).r = r_off_loop
        rid = tc.post("/runs", json={"task": "deploy"}).json()["run_id"]
        for _ in range(100):
            s = tc.get(f"/runs/{rid}").json()
            if s["questions"]:
                break
            time.sleep(0.05)
        assert s["questions"], s
        q = s["questions"][0]
        assert q["text"] == "Which region?"
        assert tc.post(
            f"/runs/{rid}/answer", json={"question_id": q["id"], "answer": "eu-west"}
        ).json()["ok"]
        for _ in range(100):
            s = tc.get(f"/runs/{rid}").json()
            if s["status"] != "running":
                break
            time.sleep(0.05)
        assert s["status"] == "done" and s["result"]["final"] == "User answered: eu-west", s
        assert (
            tc.post(f"/runs/{rid}/answer", json={"question_id": "zz", "answer": "x"}).status_code
            == 404
        )
        print("ok  /runs API: background run, question surfaced, answered, result returned")

        # /run and /run?stream: non-interactive runs never wait for an answer
        r = tc.post("/run", json={"task": "deploy"}).json()
        assert r["final"].startswith("No answer available"), r  # ask_user did not block
        assert {"final", "subtasks", "results", "revisions", "seconds"} <= r.keys(), r
        lines = [
            json.loads(x) for x in tc.post("/run?stream=true", json={"task": "x"}).iter_lines()
        ]
        assert lines == [{"critic": {"final": r["final"]}}], lines

        class FailingGraph:
            def invoke(self, inp: dict[str, Any], config: RunnableConfig | None = None) -> Any:
                raise RuntimeError("boom")

            def stream(
                self,
                inp: dict[str, Any],
                config: RunnableConfig | None = None,
                stream_mode: str | None = None,
            ) -> Iterator[dict[str, Any]]:
                raise RuntimeError("boom")

        server.GRAPHS["research"] = cast(Any, FailingGraph())
        failed = tc.post("/run", json={"task": "x"})
        assert failed.status_code == 500 and failed.json() == {"error": "boom"}, failed.text
        lines = [
            json.loads(x) for x in tc.post("/run?stream=true", json={"task": "x"}).iter_lines()
        ]
        assert lines == [{"error": "boom"}], lines
        rid = tc.post("/runs", json={"task": "x"}).json()["run_id"]
        for _ in range(100):
            s = tc.get(f"/runs/{rid}").json()
            if s["status"] != "running":
                break
            time.sleep(0.05)
        assert s["status"] == "error" and s["result"] == {"error": "boom"}, s
        print("ok  /run + /run?stream: non-interactive, node updates streamed, errors reported")
        cast(Any, context).r = cast(Any, server).r = real_r
        assert not on_loop, "Redis called on the event loop:\n" + "\n".join(on_loop[:3])
        print("ok  /run, /runs: no Redis call blocks the event loop")

        # ------------------------------------------------------------- browser
        assert "not configured" in REGISTRY["browser_open"].invoke(
            {"url": "https://example.com"}, config=cfg
        )
        import asyncio
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "browser_server", ROOT / "browser" / "server.py"
        )
        assert spec is not None and spec.loader is not None
        bs = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bs)
        assert asyncio.run(bs.is_public("http://127.0.0.1:6333")) is False
        assert asyncio.run(bs.is_public("file:///etc/passwd")) is False
        assert asyncio.run(bs.is_public("data:text/html,hi")) is True
        print(
            "ok  browser tools report when unconfigured; browser service blocks private addresses"
        )

        print("\nALL AGENT TOOL TESTS PASSED")
    finally:
        for p in procs:
            p.terminate()


if __name__ == "__main__":
    main()
