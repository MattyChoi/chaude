.PHONY: setup lock up down logs models use-model lint fmt types test image serve swarm clean-wsp dashboard smoke bench nospec spec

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

logs:
	docker compose logs -f llama-server

models:        ## list model presets (presets/*.env); * marks the active one
	uv run scripts/use_model.py

use-model:     ## switch model:  make use-model MODEL=qwen3.6-27b   (then restart llama-server)
	@test -n "$(MODEL)" || (echo "usage: make use-model MODEL=<preset>"; uv run scripts/use_model.py; exit 1)
	uv run scripts/use_model.py $(MODEL)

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
	docker build -f docker/agents.Dockerfile -t agents .

serve:  ## uvicorn server
	cd serve && UPSTREAM_URL=http://localhost:8080 uv run uvicorn app:app --port 11434

PROMPT := "Explain how MTP speculative decoding works, estimate the expected tokens per verify step at 75% acceptance with 3 drafts, and write a Python function that computes it."
swarm:         ## run a demo task through the agent swarm
	uv run agents/run_task.py $(PROMPT)

clean-wsp:  ## delete everything in workspace/ except .gitkeep
	find workspace -mindepth 1 ! -path workspace/.gitkeep -delete

dashboard:     ## regenerate Grafana dashboard JSON
	uv run monitoring/grafana/build_dashboard.py

smoke:         ## check every component
	bash scripts/smoke-test.sh

bench:         ## decode tok/s + draft acceptance
	uv run scripts/bench.py --runs 2

nospec:        ## restart llama-server with speculative decoding off (baseline)
	SPEC_TYPE=none docker compose up -d llama-server

spec:          ## restart llama-server with MTP speculative decoding
	SPEC_TYPE=draft-mtp docker compose up -d llama-server