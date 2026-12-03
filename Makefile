.PHONY: setup lock up down lint fmt types test server-image serve

setup:         ## one-time: create .venv with every service's deps + dev tools (from uv.lock)
	uv sync --all-packages

lock:          ## refresh pinned versions after editing any pyproject.toml (or to upgrade)
	uv lock --upgrade

up:            ## start the stack
	@test -f .env || cp .env.example .env
	docker compose up -d --build
	@echo "Waiting for llama-server (watch: make logs)…"

down:
	docker compose down

### Python lints, fmts, types, tests
lint:  ## ruff check + format check
	uv run ruff check .
	uv run ruff format --check .

fmt:  ## Apply ruff formatting and autofixes
	uv run ruff check --fix --exit-zero .
	uv run ruff format .

types:  ## mypy
	uv run mypy .

test:  ## pytest
	uv run pytest

image:
	docker build -f docker/server.Dockerfile -t ollama-shim .

serve:  ## uvicorn server
	cd serve && UPSTREAM_URL=http://localhost:8080 uv run uvicorn app:app --port 11434