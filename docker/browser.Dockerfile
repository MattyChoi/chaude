# docker/browser.Dockerfile. Built from the PROJECT ROOT (docker-compose.yml: context: .).
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.13 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_DOWNLOADS=never \
    PLAYWRIGHT_BROWSERS_PATH=/ms-playwright \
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
    uv sync --frozen --no-dev --package browser --no-install-workspace

# Playwright's bundled Node driver needs libatomic1 just to start (slim images lack it),
# then --with-deps installs Chromium plus its system libraries for the locked version.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libatomic1 \
    && playwright install --with-deps chromium \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --uid 1000 --create-home browser
WORKDIR /app
COPY browser/server.py ./
USER browser

EXPOSE 8500
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8500", "--no-access-log"]
