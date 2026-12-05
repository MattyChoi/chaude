#!/usr/bin/env bash
# Build llama.cpp from source with CUDA for the RTX 4090 (Ada, sm_89).
# Use this instead of the Docker image if you want bleeding-edge spec-decoding flags.
set -euo pipefail
DIR=${LLAMA_DIR:-$HOME/llama.cpp}
command -v nvcc >/dev/null || { echo "nvcc not found: install the CUDA toolkit (12.4+)"; exit 1; }

if [ -d "$DIR/.git" ]; then git -C "$DIR" pull --ff-only; else git clone https://github.com/ggml-org/llama.cpp "$DIR"; fi
cd "$DIR"
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DLLAMA_CURL=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j "$(nproc)" --target llama-server llama-bench llama-cli
echo "Built: $DIR/build/bin/llama-server  (commit $(git rev-parse --short HEAD))"
"$DIR/build/bin/llama-server" --help | grep -E -- '--spec-type|draft' | head -20
