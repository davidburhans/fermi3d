#!/usr/bin/env bash
# One-time setup: uv-managed virtualenv, torch, model code, and weights. Needs no GPU.
#
# Usage: ./setup.sh
set -euo pipefail

cd "$(dirname "$0")"

echo "[1/4] virtualenv + locked dependencies (uv, Python 3.11 — the model repos target 3.10/3.11)"
# uv.lock pins everything, including torch==2.11.0+cu128 from the PyTorch index (the RTX 5090
# is sm_120, which cu126 does not cover). --extra dev pulls pytest; --extra legacy pulls torch.
uv sync --extra dev --extra legacy

echo "[2/4] model code and tooling"
mkdir -p vendor
for repo in PramaLLC/BEN3 apple-aiml-research/ml-depth-pro-2 speridlabs/idol-sdk; do
  name="$(basename "$repo")"
  [[ -d "vendor/$name" ]] || git clone --depth 1 -q "https://github.com/$repo.git" "vendor/$name"
done
# These live in gitignored vendor/ checkouts, so they are installed outside the lock.
uv pip install --python .venv/bin/python \
  opencv-python-headless trimesh pyyaml safetensors tqdm \
  scikit-image open3d \
  ./vendor/BEN3 ./vendor/ml-depth-pro-2 ./vendor/idol-sdk

echo "[3/4] weights"
hf download PramaLLC/BEN3 ben3.safetensors --local-dir weights/BEN3
hf download apple/DepthPro2-L --local-dir weights/DepthPro2-L
hf download apple/DepthPro2-focal --local-dir weights/DepthPro2-focal
# Idol's own weights are public; its two *encoders* are gated and fetched at runtime.
hf download speridlabs/idol --local-dir weights/idol || echo "  (idol weights skipped)"

echo
echo "Setup complete. Verify with:"
echo "  uv run pytest -q"
echo "Then, once the GPU is free:"
echo "  ./run_all.sh"