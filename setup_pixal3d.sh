#!/usr/bin/env bash
# Build the Pixal3D environment for an RTX 5090 (sm_120).
#
# Why this exists instead of upstream's setup.sh: TRELLIS.2's --new-env pins torch 2.6.0 +
# CUDA 12.4, which has no sm_120 kernels, so it cannot run on a Blackwell card. This script
# installs torch cu132 instead and builds the CUDA extensions against the system nvcc.
#
# Why cu132 and not cu128: torch/utils/cpp_extension.py::_check_cuda_version raises a HARD
# error when nvcc's major version differs from torch's CUDA major, and only WARNS on a minor
# difference. The system nvcc is 13.5, so cu128 (major 12) fails every extension build with
# "detected CUDA version (13.5) mismatches ... (12.8)". cu132 (major 13) matches, leaving only
# a 13.5-vs-13.2 minor warning, and still ships sm_120 kernels.
#
# Also skipped, deliberately:
#   - `sudo apt install libjpeg-dev` — /usr/include/jpeglib.h is already present.
#   - natten — referenced only in TRELLIS.2's README and the HF-Spaces demo requirements; no
#     file under trellis2/ or pixal3d/ imports it, so building it would add an sm_120 risk for
#     nothing.
#   - flexgemm — zero references in either codebase.
#
# Usage: ./setup_pixal3d.sh
set -euo pipefail
cd "$(dirname "$0")"

VENV=.venv-pixal3d
PY="$VENV/bin/python"
export CUDA_HOME="${CUDA_HOME:-/opt/cuda}"
# Blackwell. Without this the extensions build for the wrong arch or every arch at once.
export TORCH_CUDA_ARCH_LIST="12.0"
export MAX_JOBS="${MAX_JOBS:-8}"

echo "=============================================================="
echo " Pixal3D environment (RTX 5090 / sm_120)"
echo "   CUDA_HOME : $CUDA_HOME ($($CUDA_HOME/bin/nvcc --version 2>/dev/null | tail -1 | awk '{print $5}')')"
echo "   arch list : $TORCH_CUDA_ARCH_LIST"
echo "=============================================================="

echo
echo "[1/8] virtualenv + torch cu132 (major 13 matches the system nvcc 13.5)"
[[ -d "$VENV" ]] || uv venv --python 3.11 "$VENV"
uv pip install --python "$PY" torch torchvision --index-url https://download.pytorch.org/whl/cu132
"$PY" -c "import torch; a=' '.join(torch.cuda.get_arch_list()); print('  torch', torch.__version__, '| cuda', torch.version.cuda, '| sm_120:', 'sm_120' in a)"

echo
echo "[2/8] TRELLIS.2 basic dependencies (sudo apt step skipped — jpeglib.h present)"
# gradio is deliberately NOT installed. Upstream's setup.sh lists it, but only app.py (the web
# demo) uses it, and gradio requires huggingface-hub>=1.16 while transformers 4.57.3 requires
# <1.0. Installing both makes the resolver pick hub 2.x, which then breaks every transformers
# import with "huggingface-hub>=0.34.0,<1.0 is required ... but found 2.7.0".
uv pip install --python "$PY" \
  imageio imageio-ffmpeg tqdm easydict opencv-python-headless ninja trimesh \
  tensorboard pandas lpips zstandard kornia timm plyfile

echo
echo "[3/8] Pixal3D pinned dependencies"
# Pinned by upstream; transformers 4.57.x is what this codebase was written against.
uv pip install --python "$PY" \
  "pillow==12.0.0" "transformers==4.57.3" "timm==1.0.22" "diffusers==0.37.1" \
  "accelerate==1.13.0" "trimesh==4.10.1" "opencv-python-headless==4.12.0.88" \
  "imageio==2.37.2" "imageio-ffmpeg==0.6.0" "tqdm==4.67.1" "easydict==1.13" \
  "zstandard==0.25.0" "kornia==0.8.2" "plyfile==1.1.3"

echo
echo "[4/8] utils3d and MoGe"
uv pip install --python "$PY" \
  "git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8" || \
  echo "  utils3d upstream failed; Pixal3D ships its own wheel URL — see README step 4"
uv pip install --python "$PY" "git+https://github.com/microsoft/MoGe.git" || \
  echo "  MoGe install failed; retry manually"

echo
echo "[5/8] CUDA extensions (this is the slow part)"

# torch 2.15 raised its own header requirement to C++20 (torch/csrc/api/include/torch/all.h
# #errors out under c++17) and its cpp_extension now defaults to -std=c++20. o-voxel, CuMesh and
# FlexGEMM each pin -std=c++17 in their own setup.py, which overrides torch's default and makes
# every translation unit fail with "C++20 or later compatible compiler is required to use
# PyTorch". Bumping the pin to c++20 is the minimal fix; the alternative is dropping back to
# torch 2.11, whose headers still accept c++17.
patch_cxx_standard () {
  local file="$1"
  [[ -f "$file" ]] || return 0
  if grep -q 'std=c++17' "$file"; then
    sed -i 's/std=c++17/std=c++20/g' "$file"
    echo "      patched c++17 -> c++20 in ${file#vendor/}"
  fi
}

for repo in "NVlabs/nvdiffrast:v0.4.0" "JeffreyXiang/CuMesh:main" "JeffreyXiang/FlexGEMM:main"; do
  name="${repo%%:*}"; ref="${repo##*:}"
  dir="vendor/$(basename "$name")"
  # --recursive matters: CuMesh vendors cubvh and xatlas as submodules, and a plain shallow
  # clone leaves third_party/ empty, failing with "api_gpu.cu ... missing and no known rule".
  [[ -d "$dir" ]] || git clone -q --recursive -b "$ref" --depth 1 "https://github.com/$name.git" "$dir" || true
done
# TRELLIS.2 vendors Eigen as a submodule under o-voxel/third_party/eigen. A plain clone leaves
# it empty and o-voxel's C++ sources die with "fatal error: Eigen/Dense: No such file".
git -C vendor/TRELLIS.2 submodule update --init --recursive -q || echo "  !! eigen submodule FAILED"

patch_cxx_standard "vendor/TRELLIS.2/o-voxel/setup.py"
patch_cxx_standard "vendor/CuMesh/setup.py"
patch_cxx_standard "vendor/FlexGEMM/setup.py"

# Build in dependency order from local checkouts. o-voxel's pyproject pins cumesh and flex_gemm
# to git URLs, so installing it normally would re-fetch the unpatched originals and fail again;
# --no-deps after the fact keeps the patched local builds in place.
build_ext () {
  local name="$1" src="$2"; shift 2
  echo "  --- $name"
  [[ -d "$src" ]] || { echo "      MISSING SOURCE: $src"; return 1; }
  uv pip install --python "$PY" "$src" --no-build-isolation "$@" \
    || { echo "      !! $name FAILED"; return 1; }
}

build_ext "FlexGEMM" "vendor/FlexGEMM" || true
build_ext "CuMesh"   "vendor/CuMesh"   || true
build_ext "o-voxel"  "vendor/TRELLIS.2/o-voxel" --no-deps || true
build_ext "nvdiffrast" "vendor/nvdiffrast" || true

echo
echo "[6/8] make the model codebases importable"
# Neither repo is pip-installable (no pyproject.toml/setup.py); upstream runs them from their
# checkout, so put them on PYTHONPATH rather than trying to install them.
export PYTHONPATH="$PWD/vendor/TRELLIS.2:$PWD/vendor/Pixal3D${PYTHONPATH:+:$PYTHONPATH}"
cat > "$VENV/bin/fermi3d-pixal3d-env" <<EOF
export PYTHONPATH="$PWD/vendor/TRELLIS.2:$PWD/vendor/Pixal3D\${PYTHONPATH:+:\$PYTHONPATH}"
export CUDA_HOME="${CUDA_HOME}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST}"
EOF
echo "  wrote $VENV/bin/fermi3d-pixal3d-env"

echo
echo "[7/8] weights"
# Download EVERYTHING under ckpts/, not just the large files. pipeline.json references seven
# models and each needs BOTH a .json config and a .safetensors; filtering to big files silently
# omits the configs, and Pixal3D then treats the weights dir as a repo id and 404s on
# pipeline.json. The 512 variant is required too — from_pretrained() builds all seven eagerly.
hf download TencentARC/Pixal3D --local-dir weights/Pixal3D || echo "  !! Pixal3D weights FAILED"

# Swap Pixal3D's background remover to a licence we can actually use.
#
# pipeline.json ships with briaai/RMBG-2.0, which is BOTH gated (403 on config.json) and under
# BRIA's non-commercial licence — unusable for a commercial game twice over. BiRefNet.py's own
# default is ZhengPeng7/BiRefNet: MIT, ungated, and the same architecture Pixal3D expects.
"$PY" - <<'PYEOF' || echo "  !! rembg patch FAILED"
import json, pathlib

base = pathlib.Path("weights/Pixal3D")
patched = 0
for name in ("pipeline.json", "pipeline_mv.json"):
    path = base / name
    if not path.exists():
        continue
    config = json.loads(path.read_text())
    rembg = config.get("args", {}).get("rembg_model") or {}
    if rembg.get("args", {}).get("model_name") == "briaai/RMBG-2.0":
        rembg["args"]["model_name"] = "ZhengPeng7/BiRefNet"
        path.write_text(json.dumps(config, indent=4))
        patched += 1
print(f"  rembg model now: ZhengPeng7/BiRefNet (MIT, ungated) in {patched} config(s)")
PYEOF

# Pre-fetch it so the GPU run needs no network.
hf download ZhengPeng7/BiRefNet >/dev/null 2>&1 && echo "  BiRefNet cached" || echo "  !! BiRefNet pre-fetch failed"

echo
echo "[8/8] verify imports"
"$PY" - <<'PYEOF' || echo "  !! import check FAILED"
import importlib, torch
print("  torch", torch.__version__, "| arch list", torch.cuda.get_arch_list())
for mod in ("trellis2", "pixal3d", "pixal3d.pipelines", "pixal3d.pipelines.rembg",
            "o_voxel", "nvdiffrast", "cumesh", "utils3d", "moge", "flex_gemm"):
    try:
        importlib.import_module(mod)
        print(f"  OK   {mod}")
    except Exception as exc:
        print(f"  FAIL {mod}: {type(exc).__name__}: {str(exc)[:90]}")
PYEOF

echo
echo "Done. Run one photo with:"
echo "  $VENV/bin/python vendor/Pixal3D/inference.py --image ../fermi/PHOTO.jpg --output out.glb"