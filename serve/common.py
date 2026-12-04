import os
from datetime import UTC, datetime
from typing import Any

import httpx

UPSTREAM = os.environ.get("UPSTREAM_URL", "http://localhost:8080").rstrip("/")
HF_MODEL = os.environ.get("HF_MODEL", "")
COMPAT_VERSION = os.environ.get("OLLAMA_COMPAT_VERSION", "0.40.0")
MODEL_ALIAS = os.environ.get("MODEL_ALIAS", "qwen")

# No read/pool timeout: generations can take minutes. Fail fast if llama-server is down.
client = httpx.AsyncClient(timeout=httpx.Timeout(connect=10, read=None, write=60, pool=None))


class UpstreamError(Exception):
    def __init__(self, status: int, text: str) -> None:
        super().__init__(text)
        self.status = status
        self.text = text


def now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def model_entry() -> dict[str, Any]:
    quant = HF_MODEL.split(":")[-1] if ":" in HF_MODEL else "unknown"
    return {
        "name": f"{MODEL_ALIAS}:latest",
        "model": f"{MODEL_ALIAS}:latest",
        "modified_at": now_iso(),
        "size": 0,
        "digest": "llama-server",
        "details": {
            "format": "gguf",
            "family": "qwen",
            "families": ["qwen"],
            "parameter_size": "",
            "quantization_level": quant,
            "parent_model": "",
        },
    }
