.PHONY: lint fmt types test up down server-image serve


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

up:  ## Start the local stack
	docker compose up -d --wait

down:  ## Stop and remove containers, keeping data
	docker compose down

server-image:
	docker build -f docker/server.Dockerfile -t ollama-shim .

serve:  ## uvicorn server
	cd serve && UPSTREAM_URL=http://localhost:8080 uv run uvicorn app:app --port 11434