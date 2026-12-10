#!/usr/bin/env bash
# Quick health check of every component after `docker compose up -d`.
set -euo pipefail
OLLAMA=${OLLAMA:-http://localhost:11434}
pass() { printf '  \033[32m✓\033[0m %s\n' "$1"; }
fail() { printf '  \033[31m✗\033[0m %s\n' "$1"; exit 1; }

echo "Ollama-compatible endpoint ($OLLAMA)"
curl -fsS "$OLLAMA/" | grep -q "Ollama is running" && pass "root" || fail "root"
curl -fsS "$OLLAMA/health" >/dev/null && pass "llama-server healthy" || fail "llama-server not ready (still downloading?)"
curl -fsS "$OLLAMA/api/tags" | grep -q '"name"' && pass "/api/tags" || fail "/api/tags"
curl -fsS "$OLLAMA/api/chat" -d '{"model":"qwen","stream":false,"think":false,"messages":[{"role":"user","content":"Reply with just: pong"}]}' \
  | grep -qi pong && pass "/api/chat" || fail "/api/chat"
curl -fsS "$OLLAMA/v1/chat/completions" -H 'content-type: application/json' \
  -d '{"model":"qwen","max_tokens":16,"messages":[{"role":"user","content":"Reply with just: pong"}],"chat_template_kwargs":{"enable_thinking":false}}' \
  | grep -qi pong && pass "/v1/chat/completions" || fail "/v1"

echo "Monitoring"
curl -fsS localhost:9090/-/ready >/dev/null && pass "prometheus" || fail "prometheus"
UP=$(curl -fsS 'localhost:9090/api/v1/query?query=up' | uv run --no-project python -c 'import json,sys;r=json.load(sys.stdin)["data"]["result"];print(" ".join(x["metric"]["job"] + "=" + x["value"][1] for x in r))')
echo "     targets: $UP"
echo "$UP" | grep -q "=0" && fail "a scrape target is down" || pass "all scrape targets up"
curl -fsS localhost:3000/api/health >/dev/null && pass "grafana → http://localhost:3000" || fail "grafana"

echo "Knowledge (RAG)"
curl -fsS localhost:6333/readyz >/dev/null && pass "qdrant → http://localhost:6333/dashboard" || fail "qdrant"
curl -fsS localhost:8300/health >/dev/null && pass "rag-api → POST http://localhost:8300/ask" || fail "rag-api (first start downloads embedding models)"

echo "Chat UI"
curl -fsS "localhost:${WEBUI_PORT:-3001}/health" >/dev/null && pass "open-webui → http://localhost:${WEBUI_PORT:-3001}" || fail "open-webui (first start can take ~1 min)"

echo "Agents"
curl -fsS localhost:8200/health >/dev/null && pass "swarm service → POST http://localhost:8200/run" || fail "agents"
# The tool services have no published ports; check them from inside the agents container.
probe() { docker compose exec -T agents python -c "import urllib.request,sys; urllib.request.urlopen(sys.argv[1], timeout=5)" "$1" 2>/dev/null; }
probe http://sandbox:8400/health && pass "code sandbox" || fail "sandbox"
probe "http://searxng:8080/search?q=test&format=json" && pass "web search (SearXNG)" || fail "searxng (check searxng/settings.yml enables json)"
probe http://browser:8500/health && pass "headless browser" || fail "browser"
docker compose exec -T sandbox python -c "import urllib.request; urllib.request.urlopen('https://pypi.org', timeout=5)" 2>/dev/null \
  && fail "sandbox can reach the internet (it must not)" || pass "sandbox is offline, as intended"
echo "All good."
