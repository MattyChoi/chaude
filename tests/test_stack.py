"""
End-to-end test with no GPU: mock llama-server -> ollama-shim -> agent swarm.

    uv sync --all-packages                      # once: every service's deps + dev group
    uv run --all-packages tests/test_stack.py   # or: make test
"""

import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WS = tempfile.mkdtemp()


def wait(url, timeout=30):
    for _ in range(timeout * 10):
        try:
            urllib.request.urlopen(url, timeout=1)
            return
        except Exception:
            time.sleep(0.1)
    raise RuntimeError(f"{url} never came up")


def post(url, body):
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"content-type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read().decode()


def main():
    env = {
        **os.environ,
        "UPSTREAM_URL": "http://127.0.0.1:18080",
        "MODEL_ALIAS": "qwen4-35b-a3b",
        "HF_MODEL": "unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS",
    }
    procs = [
        subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "mock_llama_server:app",
                "--port",
                "18080",
                "--log-level",
                "warning",
            ],
            cwd=ROOT / "tests",
            env=env,
        ),
        subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "app:app",
                "--port",
                "11435",
                "--log-level",
                "warning",
            ],
            cwd=ROOT / "serve",
            env=env,
        ),
    ]
    try:
        wait("http://127.0.0.1:18080/health")
        wait("http://127.0.0.1:11435/")

        # ---- Ollama API
        assert urllib.request.urlopen("http://127.0.0.1:11435/").read() == b"Ollama is running"
        tags = json.loads(urllib.request.urlopen("http://127.0.0.1:11435/api/tags").read())
        assert tags["models"][0]["name"] == "qwen4-35b-a3b:latest"
        assert tags["models"][0]["details"]["quantization_level"] == "UD-IQ4_XS"

        lines = [
            json.loads(line)
            for line in post(
                "http://127.0.0.1:11435/api/chat",
                {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": "hi"}]},
            ).splitlines()
        ]
        text = "".join(ln["message"]["content"] for ln in lines)
        assert "mock Qwen" in text and lines[-1]["done"] and lines[-1]["eval_count"] == 8, lines[-1]
        assert any(ln["message"].get("thinking") for ln in lines)
        print("ok  /api/chat streaming")

        r = json.loads(
            post(
                "http://127.0.0.1:11435/api/chat",
                {
                    "model": "q",
                    "stream": False,
                    "think": True,
                    "messages": [{"role": "user", "content": "hi"}],
                },
            )
        )
        assert (
            r["done"]
            and "mock Qwen" in r["message"]["content"]
            and r["message"]["thinking"] == "hmm"
        )
        print("ok  /api/chat non-stream + thinking")

        r = json.loads(
            post(
                "http://127.0.0.1:11435/api/chat",
                {
                    "model": "q",
                    "stream": False,
                    "tools": [
                        {"type": "function", "function": {"name": "calculator", "parameters": {}}}
                    ],
                    "messages": [{"role": "user", "content": "calc"}],
                },
            )
        )
        assert r["message"]["tool_calls"][0]["function"]["arguments"]["expression"], r
        print("ok  /api/chat tool calls (args parsed to dict)")

        r = json.loads(
            post(
                "http://127.0.0.1:11435/api/generate",
                {"model": "q", "prompt": "hi", "stream": False},
            )
        )
        assert "mock Qwen" in r["response"] and r["prompt_eval_count"] == 42
        print("ok  /api/generate")

        import ollama  # official client

        c = ollama.Client(host="http://127.0.0.1:11435")
        resp = c.chat(model="qwen4-35b-a3b", messages=[{"role": "user", "content": "hi"}])
        assert resp.message.content is not None and "mock Qwen" in resp.message.content
        print("ok  official `ollama` Python client")

        # ---- OpenAI passthrough
        r = json.loads(
            post(
                "http://127.0.0.1:11435/v1/chat/completions",
                {"model": "q", "messages": [{"role": "user", "content": "hi"}]},
            )
        )
        assert "mock Qwen" in r["choices"][0]["message"]["content"]
        s = post(
            "http://127.0.0.1:11435/v1/chat/completions",
            {"model": "q", "stream": True, "messages": [{"role": "user", "content": "hi"}]},
        )
        assert "[DONE]" in s
        print("ok  /v1 passthrough (stream + non-stream)")

        m = urllib.request.urlopen("http://127.0.0.1:11435/metrics").read().decode()
        assert 'shim_draft_tokens_total{result="accepted"}' in m and "shim_ttft_seconds_bucket" in m
        print("ok  shim metrics")

        # ---- Agent swarm, both backends
        sys.path.insert(0, str(ROOT / "agents"))
        os.environ.update(
            {
                "LLM_BASE_URL": "http://127.0.0.1:11435",
                "MODEL_ALIAS": "qwen4-35b-a3b",
                "WORKSPACE_DIR": WS,
                "MAX_REVISIONS": "2",
            }
        )
        from agents.toolkit.factory import build_swarm, get_swarm

        for backend in ("openai", "ollama"):
            os.environ["LLM_BACKEND"] = backend
            (Path(WS) / "demo/hello.py").unlink(missing_ok=True)
            graph = build_swarm(get_swarm("research"))
            out = graph.invoke({"task": "Explain speculative decoding"})
            roles = sorted(r["role"] for r in out["results"])
            assert roles == ["analyst", "coder", "researcher"], roles
            analyst = next(r for r in out["results"] if r["role"] == "analyst")
            assert "2.53" in analyst["output"], analyst  # calculator ran: (1-0.7^4)/(1-0.7)
            assert (Path(WS) / "demo/hello.py").exists()
            assert out["final"].startswith("REVISED") and out["revisions"] == 1, out
            print(f"ok  swarm via {backend}: 3 parallel workers, tools, critic revision loop")

        from fastapi.testclient import TestClient

        import agents.server

        tc = TestClient(agents.server.app)
        r = tc.post("/run?stream=true", json={"task": "x"})
        lines = [json.loads(line) for line in r.text.splitlines()]
        assert "run_id" in lines[0] and lines[-1]["result"]["final"], lines[-1]
        nodes = [next(iter(x["update"])) for x in lines if "update" in x]
        assert nodes[0] == "planner" and nodes.count("worker") == 3 and nodes[-1] == "critic", nodes
        assert any(x.get("event", {}).get("kind") == "tool" for x in lines)
        assert tc.get(f"/runs/{lines[0]['run_id']}").json()["status"] == "done"
        mt = tc.get("/metrics").text
        assert 'agent_node_runs_total{node="worker:analyst",status="ok"}' in mt
        assert 'agent_tool_calls_total{status="ok",tool="calculator"}' in mt
        print("ok  agents HTTP service + metrics")
        print("\nALL TESTS PASSED")
    finally:
        for p in procs:
            p.terminate()


if __name__ == "__main__":
    main()
