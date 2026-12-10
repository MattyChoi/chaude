FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_DOWNLOADS=never \
    PATH="/opt/venv/bin:$PATH"

WORKDIR /src

# 1) Dependencies only. Bind-mount just the lock + manifests, so this layer is
#    rebuilt only when dependencies change, and uv's download cache persists
#    between builds via a BuildKit cache mount.
RUN --mount=type=cache,target=/root/.cache/uv \
    --mount=type=bind,source=uv.lock,target=uv.lock \
    --mount=type=bind,source=pyproject.toml,target=pyproject.toml \
    --mount=type=bind,source=serve/pyproject.toml,target=serve/pyproject.toml \
    --mount=type=bind,source=agents/pyproject.toml,target=agents/pyproject.toml \
    --mount=type=bind,source=rag/pyproject.toml,target=rag/pyproject.toml \
    --mount=type=bind,source=sandbox/pyproject.toml,target=sandbox/pyproject.toml \
    --mount=type=bind,source=browser/pyproject.toml,target=browser/pyproject.toml \
    uv sync --frozen --no-dev --package serve --no-install-workspace

# 2) The code (changes often, cheap layer).
WORKDIR /app
COPY serve/*.py serve/

EXPOSE 11434
HEALTHCHECK --interval=15s --start-period=10s --timeout=5s CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:11434/')"
CMD ["uvicorn", "serve.app:app", "--host", "0.0.0.0", "--port", "11434", "--no-access-log"]
