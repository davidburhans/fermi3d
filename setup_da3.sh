#!/usr/bin/env bash
# Build the Depth Anything 3 metric-depth environment.
#
# Why a separate venv: DA3 pins numpy<2, while the main fermi3d venv runs numpy 2.4.6 under
# torch 2.11. Those cannot coexist, so DA3 gets its own environment and is invoked as a
# subprocess — the same isolation the idol adapter uses.
#
# Why cu128 here when Pixal3D needed cu132: depth-anything-3 has no setup.py and builds no CUDA
# extensions of its own (the lone .cpp under da3_streaming/fastloop is not part of the package
# build), so the nvcc-major-mismatch problem that forced cu132 does not apply. cu128 keeps this
# venv independent of the system toolkit.
#
# Usage: ./setup_da3.sh
set -euo pipefail
cd "$(dirname "$0")"

VENV=.venv-da3
PY="$VENV/bin/python"
SRC=vendor/depth-anything-3

echo "=============================================================="
echo " Depth Anything 3 (DA3METRIC-LARGE) environment"
echo "=============================================================="

echo
echo "[1/4] virtualenv + torch cu128"
[[ -d "$VENV" ]] || uv venv --python 3.11 "$VENV"
uv pip install --python "$PY" torch torchvision --index-url https://download.pytorch.org/whl/cu128

echo
echo "[2/4] DA3 itself (pins numpy<2, which drags numpy down with it)"
# Pinned to the commit this stack was verified against (unpinned clones drift).
DA3_SHA=3d835ec1a5802d64a8b8b15f817a1ab54809bfe4
if [[ -d "$SRC/.git" ]]; then
  head="$(git -C "$SRC" rev-parse HEAD)"
  if [[ "$head" != "$DA3_SHA" ]]; then
    echo "  !! $SRC is at ${head:0:10}, expected ${DA3_SHA:0:10}; re-cloning." >&2
    rm -rf "$SRC"
  fi
fi
[[ -d "$SRC" ]] || { git clone -q https://github.com/ByteDance-Seed/depth-anything-3.git "$SRC" && git -C "$SRC" checkout -q "$DA3_SHA"; }
uv pip install --python "$PY" "$SRC" || echo "  !! DA3 install reported an error; continuing"

echo
echo "[3/4] runtime bits the basic inference path needs"
# xformers/open3d/e3nn/pycolmap are DA3's declared deps but only some are used by
# DepthAnything3.inference(); installing the light set keeps this venv small and avoids
# xformers-to-torch version coupling. Add them only if an import actually fails.
uv pip install --python "$PY" "numpy<2" einops omegaconf pillow_heif safetensors typer 2>/dev/null || true

echo
echo "[4/4] verify"
"$PY" - <<'PYEOF' || echo "  !! import check FAILED"
import torch
print("  torch", torch.__version__, "| numpy", end=" ")
import numpy; print(numpy.__version__)
try:
    from depth_anything_3.api import DepthAnything3
    from depth_anything_3.specs import Prediction
    print("  OK   depth_anything_3 (DepthAnything3, Prediction)")
    print("  Prediction fields:", [f for f in Prediction.__dataclass_fields__][:8])
except Exception as exc:
    print(f"  FAIL depth_anything_3: {type(exc).__name__}: {str(exc)[:120]}")
PYEOF

echo
echo "Weights expected at: weights/DA3METRIC-LARGE"
echo "  hf download depth-anything/DA3METRIC-LARGE --local-dir weights/DA3METRIC-LARGE"