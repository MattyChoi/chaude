FROM python:3.12-slim

# uv is one static binary: copy it from the official image
COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_DOWNLOADS=never \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

WORKDIR /src
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    --mount=type=bind,source=serve/pyproject.toml,target=serve/pyproject.toml \
    --mount=type=bind,source=agents/pyproject.toml,target=agents/pyproject.toml \
    --mount=type=bind,source=rag/pyproject.toml,target=rag/pyproject.toml \
    --mount=type=bind,source=sandbox/pyproject.toml,target=sandbox/pyproject.toml \
    --mount=type=bind,source=browser/pyproject.toml,target=browser/pyproject.toml \
    uv sync --frozen --no-dev --package rag --no-install-workspace

WORKDIR /app
COPY rag/knowledge ./rag/knowledge

# Embedding/rerank models (fastembed, ONNX, CPU) download here on first use;
# compose mounts a named volume so they download once.
ENV RAG_MODEL_CACHE=/cache/fastembed
EXPOSE 8300
CMD ["uvicorn", "rag.knowledge.service:app", "--host", "0.0.0.0", "--port", "8300", "--no-access-log"]
