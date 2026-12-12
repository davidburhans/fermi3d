#!/usr/bin/env bash
# SUPERSEDED STACK: BEN3 segmentation + Depth Pro 2 depth + idol surfaces.
# Depth Pro 2 is Apple-AMLR (no commercial use) and idol needs FLUX.2-dev's VAE
# (BFL non-commercial), so this is NOT the stack to use for anything commercial.
#
# The current stack is Pixal3D: run ./setup_pixal3d.sh instead. This file used to
# be named setup.sh, which made it the most obvious thing to run on a fresh clone
# and installed the licence-disqualified pipeline. Renamed so the name matches.
#
# One-time setup for the legacy env: uv venv, torch, model code, weights. No GPU.
#
# Usage: ./setup_legacy.sh
set -euo pipefail

cd "$(dirname "$0")"

echo "[1/4] virtualenv + locked dependencies (uv, Python 3.11 — the model repos target 3.10/3.11)"
# uv.lock pins everything, including torch==2.11.0+cu128 from the PyTorch index (the RTX 5090
# is sm_120, which cu126 does not cover). --extra dev pulls pytest; --extra legacy pulls torch.
uv sync --extra dev --extra legacy

echo "[2/4] model code and tooling"
# Pinned to the commits this stack was verified against; unpinned clones drift
# and the installed versions below were chosen against these HEADs.
mkdir -p vendor
clone_pinned () {
  local name="$1" repo="$2" sha="$3" dir="vendor/$name"
  if [[ -d "$dir/.git" ]]; then
    local head; head="$(git -C "$dir" rev-parse HEAD)"
    if [[ "$head" == "$sha" ]]; then
      echo "  ok: vendor/$name at pinned ${sha:0:10}"
      return 0
    fi
    echo "  !! vendor/$name is at ${head:0:10}, expected ${sha:0:10}; re-cloning." >&2
    rm -rf "$dir"
  fi
  git clone -q "https://github.com/$repo.git" "$dir"
  git -C "$dir" checkout -q "$sha"
  echo "  cloned vendor/$name at ${sha:0:10}"
}
clone_pinned BEN3 PramaLLC/BEN3 4187bdda0c63b1d294a1d695f226b1ef683c4c8f
clone_pinned ml-depth-pro-2 apple-aiml-research/ml-depth-pro-2 aa389cbb0b74341664ed663a0966c859905cd6c0
clone_pinned idol-sdk speridlabs/idol-sdk 568a9621df49ef470eff92a4d971ed350fdc8d83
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
# NOT `uv run pytest`: uv run syncs to uv.lock, and step 2 installed open3d,
# scikit-image, opencv, trimesh and the three vendor packages OUTSIDE that lock.
# A sync here would uninstall them (132 packages with --extra dev).
echo "  .venv/bin/python -m pytest -q"
echo "Then, once the GPU is free:"
echo "  ./run_all.sh"