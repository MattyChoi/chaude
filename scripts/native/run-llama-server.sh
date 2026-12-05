#!/usr/bin/env bash
# Run a natively built llama-server with the same settings as docker-compose.
# Then in docker-compose.yml point the shim at it:  UPSTREAM_URL: http://host.docker.internal:8080
# (and add  extra_hosts: ["host.docker.internal:host-gateway"]  to ollama-shim + prometheus).
set -euo pipefail
cd "$(dirname "$0")/../.."
set -a; [ -f .env ] && . ./.env; set +a
BIN=${LLAMA_BIN:-$HOME/llama.cpp/build/bin/llama-server}
export LLAMA_CACHE=${LLAMA_CACHE:-$PWD/models}

# shellcheck disable=SC2086
exec "$BIN" \
  --host 0.0.0.0 --port 8080 \
  -hf "$HF_MODEL" --alias "$MODEL_ALIAS" --no-mmproj \
  -ngl 999 -fa on -c "$CTX_SIZE" --parallel "$PARALLEL" \
  -b "$BATCH_SIZE" -ub "$UBATCH_SIZE" \
  --cache-type-k "$KV_CACHE_TYPE" --cache-type-v "$KV_CACHE_TYPE" \
  --spec-type "$SPEC_TYPE" --spec-draft-n-max "$SPEC_DRAFT_N_MAX" \
  --jinja --metrics \
  --temp 0.6 --top-k 20 --top-p 0.95 --min-p 0.0 \
  $SPEC_EXTRA_ARGS
