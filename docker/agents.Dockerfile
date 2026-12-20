# docker/agents.Dockerfile. Built from the PROJECT ROOT (docker-compose.yml: context: .) to use the workspace uv.lock.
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
    uv sync --frozen --no-dev --package agents --no-install-workspace

WORKDIR /app
COPY agents/toolkit agents/toolkit
COPY agents/swarms agents/swarms
COPY agents/skills agents/skills
COPY agents/server.py agents/chat.py agents/router.py agents/run_task.py agents/

EXPOSE 8200
CMD ["uvicorn", "agents.server:app", "--host", "0.0.0.0", "--port", "8200", "--no-access-log"]
