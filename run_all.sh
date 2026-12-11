#!/usr/bin/env bash
# Fermi photos -> 3D. Run this once the GPU is free (basalt stopped).
#
# Why this exists: basalt serves the coding session and holds ~29 GB of the 32 GB GPU, so the
# agent cannot run GPU work itself. Everything it needs is prepared here, so this script is
# self-contained and needs no agent to babysit it.
#
# Usage:
#   ./run_all.sh                     # both arms, Depth Pro 2 L, 1536px
#   ./run_all.sh --backend unproject # skip idol
#   ./run_all.sh --preset depthpro2-h
#
# Safe to re-run: each photo writes into its own subdirectory and the manifest is rewritten.
set -euo pipefail

cd "$(dirname "$0")"

PY=.venv/bin/python
SOURCE="${FERMI3D_SOURCE:-../fermi}"
OUT="${FERMI3D_OUT:-out}"
PRESET="${FERMI3D_PRESET:-da3}"
MAX_SIDE="${FERMI3D_MAX_SIDE:-1536}"

if [[ ! -x "$PY" ]]; then
  echo "run_all.sh: no virtualenv at .venv — run setup.sh first" >&2
  exit 1
fi
echo "=============================================================="
echo " Fermi photo -> 3D"
echo "   source : $SOURCE"
echo "   output : $OUT"
echo "   depth  : $PRESET   (longest edge ${MAX_SIDE}px)"
echo "=============================================================="

# DA3 is Apache-2.0; every depthpro2-* preset is Apple research-only and must not be used in a
# commercial game. Say so loudly if one is selected.
if [[ "$PRESET" == depthpro2-* ]]; then
  echo
  echo "  *** WARNING: $PRESET is Apple AMLR research-only. ***"
  echo "  *** Its licence excludes commercial product use. Use --preset da3 for the game. ***"
fi

# 1. Fail fast on the parts that need no GPU. If the geometry core is broken, the GPU run
#    would produce quietly wrong models, so check it before spending minutes on inference.
#
# PYTEST_DISABLE_PLUGIN_AUTOLOAD keeps pytest from importing every installed package that
# registers a pytest11 entry point. `dash` does, and it drags in plotly and narwhals, which made
# startup crawl before a single test ran. These tests need no third-party plugins.
echo
echo "[1/3] unit tests (CPU, ~2s)"
# The package is installed editable by uv sync, so PYTHONPATH is no longer needed; only the
# plugin-autoload disable remains (see above).
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 "$PY" -m pytest tests -q

# 2. Confirm the weights the run needs are actually present, rather than failing mid-batch.
echo
echo "[2/3] weight check"
# The preset suffix is lowercase (depthpro2-l) but the downloaded directory is uppercase.
size="${PRESET#depthpro2-}"
size="${size^^}"
if [[ "$PRESET" == "da3" ]]; then
  required=(weights/BEN3/ben3.safetensors weights/DA3METRIC-LARGE)
else
  required=(weights/BEN3/ben3.safetensors "weights/DepthPro2-${size}" weights/DepthPro2-focal/model.safetensors)
fi
for path in "${required[@]}"; do
  if [[ ! -e "$path" ]]; then
    echo "  MISSING: $path" >&2
    echo "  -> ./setup.sh will fetch it" >&2
    exit 1
  fi
  echo "  ok: $path"
done

# 3. The real run. idol is invoked per photo and reports "skipped" with a reason if its gated
#    encoders have not been accepted yet, so it can never abort the unproject arm.
echo
echo "[3/3] inference"
"$PY" -m fermi3d.cli \
  --source "$SOURCE" \
  --out "$OUT" \
  --weights weights \
  --preset "$PRESET" \
  --max-side "$MAX_SIDE" \
  --device cuda \
  --da3-python .venv-da3/bin/python \
  --backend "${FERMI3D_BACKEND:-both}" \
  "$@"

echo
echo "=============================================================="
echo " Done. Open $OUT/report.md"
echo " Per photo: <name>_foreground.png, <name>_depth.png,"
echo "            <name>_points.ply, <name>_mesh.ply"
echo "=============================================================="