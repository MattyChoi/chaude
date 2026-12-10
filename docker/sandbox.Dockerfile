# docker/sandbox.Dockerfile. Built from the PROJECT ROOT (docker-compose.yml: context: .).
# Runs model-written code. Compose adds the real isolation: no internet, read-only root
# filesystem, non-root user, no capabilities, memory/CPU/process limits.
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_DOWNLOADS=never \
    PATH="/opt/venv/bin:$PATH"

WORKDIR /src
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    --mount=type=bind,source=serve/pyproject.toml,target=serve/pyproject.toml \
    --mount=type=bind,source=agents/pyproject.toml,target=agents/pyproject.toml \
    --mount=type=bind,source=rag/pyproject.toml,target=rag/pyproject.toml \
    --mount=type=bind,source=sandbox/pyproject.toml,target=sandbox/pyproject.toml \
    --mount=type=bind,source=browser/pyproject.toml,target=browser/pyproject.toml \
    uv sync --frozen --no-dev --package sandbox --no-install-workspace

# Same UID as a typical WSL user, so files the sandbox writes in ./workspace stay editable by you.
RUN useradd --uid 1000 --create-home sandbox
WORKDIR /app
COPY sandbox/server.py ./
USER sandbox

EXPOSE 8400
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8400", "--no-access-log"]
