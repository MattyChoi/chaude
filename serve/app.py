"""
UPSTREAM_URL=http://localhost:8080 uv run uvicorn app:app --port 11434
"""

import json
import time
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import (
    JSONResponse,
    PlainTextResponse,
    Response,
    StreamingResponse,
)
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from starlette.types import ASGIApp, Receive, Scope, Send

from serve.common import COMPAT_VERSION, HF_MODEL, UPSTREAM, client, model_entry, now_iso
from serve.generate import passthrough, run_generation, stream_passthrough
from serve.ollama_types import (
    ChatRequest,
    GenerateRequest,
    Message,
    PullRequest,
    ShowRequest,
)
from serve.port import messages_to_openai


class ForceJSONBody:
    """Ollama parses /api/* bodies as JSON whatever the Content-Type says.

    `curl -d` sends application/x-www-form-urlencoded, which FastAPI would hand to the
    handler as a plain string (422). Rewrite the header so those clients work too.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope["path"].startswith("/api/"):
            headers = [(k, v) for k, v in scope["headers"] if k != b"content-type"]
            headers.append((b"content-type", b"application/json"))
            scope = {**scope, "headers": headers}
        await self.app(scope, receive, send)


app = FastAPI(title="Ollama API")
app.add_middleware(ForceJSONBody)


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError) -> JSONResponse:
    """Report bad request bodies the way Ollama does: 400 with {"error": "..."}."""
    problems = "; ".join(
        f"{'.'.join(str(p) for p in e['loc'][1:]) or 'body'}: {e['msg']}" for e in exc.errors()
    )
    return JSONResponse({"error": problems or "invalid request"}, status_code=400)


@app.get("/")
@app.head("/")
async def root() -> PlainTextResponse:
    return PlainTextResponse("Ollama is running")


@app.get("/health")
async def health() -> JSONResponse:
    try:
        r = await client.get(f"{UPSTREAM}/health", timeout=5)
        return JSONResponse({"shim": "ok", "upstream": r.json()}, status_code=r.status_code)
    except Exception as e:
        return JSONResponse({"shim": "ok", "upstream": f"down: {e}"}, status_code=503)


@app.get("/metrics")
async def metrics() -> Response:
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/api/version")
async def version() -> dict[str, Any]:
    return {"version": COMPAT_VERSION}


@app.get("/api/tags")
async def tags() -> dict[str, Any]:
    return {"models": [model_entry()]}


@app.get("/api/ps")
async def ps() -> dict[str, Any]:
    e = model_entry()
    e.update({"expires_at": "2099-01-01T00:00:00Z", "size_vram": 0})
    return {"models": [e]}


@app.post("/api/show")
async def show(body: ShowRequest) -> dict[str, Any]:
    props = {}
    try:
        r = await client.get(f"{UPSTREAM}/props", timeout=5)
        props = r.json()
    except Exception:
        pass
    e = model_entry()
    return {
        "modelfile": f"# served by llama-server\nFROM {HF_MODEL}",
        "parameters": "",
        "template": props.get("chat_template", ""),
        "details": e["details"],
        "model_info": {
            "general.architecture": "qwen",
            "llama.context_length": props.get("default_generation_settings", {}).get("n_ctx", 0),
        },
        "capabilities": ["completion", "tools", "thinking"],
        "modified_at": e["modified_at"],
    }


@app.post("/api/pull", response_model=None)
async def pull(body: PullRequest) -> Response | dict[str, Any]:
    # Model is fixed by llama-server config; report success so clients proceed.
    lines = [{"status": "pulling manifest"}, {"status": "success"}]
    if body.stream:
        return StreamingResponse(
            (json.dumps(x) + "\n" for x in lines), media_type="application/x-ndjson"
        )
    return {"status": "success"}


@app.post("/api/chat")
async def api_chat(body: ChatRequest) -> Response:
    return await run_generation("chat", body, messages_to_openai(body.messages), "chat")


@app.post("/api/generate", response_model=None)
async def api_generate(body: GenerateRequest) -> Response | dict[str, Any]:
    if not body.prompt:
        # Ollama uses an empty generate call to "load" a model.
        return {
            "model": body.model,
            "created_at": now_iso(),
            "response": "",
            "done": True,
            "done_reason": "load",
        }
    if body.raw:
        if body.images:
            return JSONResponse(
                {"error": "images are not supported with raw=true"}, status_code=400
            )
        return await run_generation("generate_raw", body, [], "generate")
    msgs: list[Message] = []
    if body.system:
        msgs.append({"role": "system", "content": body.system})
    msgs.append({"role": "user", "content": body.prompt, "images": body.images})
    return await run_generation("generate", body, messages_to_openai(msgs), "generate")


@app.api_route("/api/{rest:path}", methods=["GET", "POST", "DELETE", "PUT"])
async def unsupported(rest: str) -> JSONResponse:
    return JSONResponse(
        {"error": f"/api/{rest} is not supported by this llama-server shim"},
        status_code=501,
    )


@app.api_route("/v1/{rest:path}", methods=["GET", "POST"])
async def proxy(rest: str, request: Request) -> Response:
    endpoint = f"v1/{rest}"
    url = f"{UPSTREAM}/{endpoint}"
    raw = await request.body()
    headers = {"content-type": request.headers.get("content-type", "application/json")}
    t0 = time.perf_counter()

    wants_stream = False
    if raw and request.method == "POST":
        try:
            parsed = json.loads(raw)
            wants_stream = bool(parsed.get("stream"))
            if wants_stream and rest.endswith("chat/completions"):
                parsed.setdefault("stream_options", {"include_usage": True})
                raw = json.dumps(parsed).encode()
        except json.JSONDecodeError:
            pass

    if not wants_stream:
        return await passthrough(request.method, url, endpoint, raw, headers, t0)

    return StreamingResponse(
        stream_passthrough(url, endpoint, raw, headers, t0), media_type="text/event-stream"
    )

    # req = client.build_request(
    #     request.method,
    #     url,
    #     content=raw,
    #     headers=headers,
    # )

    # r = await client.send(req, stream=True)
    # return StreamingResponse(
    #     r.aiter_raw(),
    #     status_code=r.status_code,
    #     media_type=r.headers.get("content-type"),
    #     background=BackgroundTask(r.aclose),
    # )
