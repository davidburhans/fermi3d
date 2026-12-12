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
# CUDA_HOME is resolved, not assumed: /opt/cuda is this machine's layout and is
# wrong on most boxes (Debian/Ubuntu use /usr/local/cuda-13.x). See cuda_env.sh.
source "$(dirname "$0")/cuda_env.sh"
export CUDA_HOME="$(resolve_cuda_home)"

# Build the CUDA extensions for THIS machine's GPU. The old hardcoded "12.0"
# only worked on Blackwell (RTX 5090); on any other card the extensions would
# carry no kernels for it and every run would die at first launch. Override
# with FERMI3D_CUDA_ARCH (e.g. FERMI3D_CUDA_ARCH=8.9) when nvidia-smi is absent.
if [[ -z "${FERMI3D_CUDA_ARCH:-}" ]]; then
  FERMI3D_CUDA_ARCH="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d ' ')"
fi
if [[ -z "$FERMI3D_CUDA_ARCH" ]]; then
  echo "setup_pixal3d.sh: cannot detect GPU compute capability (nvidia-smi missing?)." >&2
  echo "  Set it explicitly: FERMI3D_CUDA_ARCH=8.9 ./setup_pixal3d.sh" >&2
  exit 1
fi
export TORCH_CUDA_ARCH_LIST="$FERMI3D_CUDA_ARCH"
export MAX_JOBS="${MAX_JOBS:-8}"

# Verify the toolkit before spending fifteen minutes on extension builds.
# torch's cpp_extension HARD-FAILS when nvcc's major differs from torch's CUDA
# major, and fails outright when there is no nvcc at all.
NVCC_VERSION="$("$CUDA_HOME/bin/nvcc" --version 2>/dev/null | tail -1 | awk '{print $5}')"
NVCC_MAJOR="${NVCC_VERSION%%.*}"
if [[ -z "$NVCC_VERSION" ]]; then
  # A missing toolkit used to pass silently into eight builds that each failed
  # with a different error. Say it once, here, with the fix.
  echo "WARNING: no nvcc at $CUDA_HOME/bin/nvcc." >&2
  echo "         The extension builds below need a CUDA 13.x toolkit. Install one," >&2
  echo "         or point CUDA_HOME at it: CUDA_HOME=/usr/local/cuda-13.0 ./setup_pixal3d.sh" >&2
elif [[ "$NVCC_MAJOR" != "13" ]]; then
  # torch's cpp_extension HARD-FAILS when nvcc's major differs from torch's CUDA
  # major; the cu132 index below is chosen for a CUDA 13.x toolkit. Warn loudly
  # instead of letting eight build steps fail one by one.
  echo "WARNING: $CUDA_HOME/bin/nvcc is CUDA $NVCC_VERSION but the torch cu132 build" >&2
  echo "         expects major 13. The extension builds below will fail on a major" >&2
  echo "         mismatch. Install a CUDA 13.x toolkit or point CUDA_HOME at one." >&2
fi

echo "=============================================================="
echo " Pixal3D environment"
echo "   GPU       : $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || echo 'unknown')"
echo "   CUDA_HOME : $CUDA_HOME (${NVCC_VERSION:-no nvcc})"
echo "   arch list : $TORCH_CUDA_ARCH_LIST"
echo "=============================================================="

echo
echo "[1/8] virtualenv + torch cu132 (major 13 matches a CUDA 13.x system nvcc)"
[[ -d "$VENV" ]] || uv venv --python 3.11 "$VENV"
uv pip install --python "$PY" torch torchvision --index-url https://download.pytorch.org/whl/cu132
"$PY" - "$TORCH_CUDA_ARCH_LIST" <<'PYEOF'
import sys, torch
arch = "sm_" + sys.argv[1].replace(".", "")
available = " ".join(torch.cuda.get_arch_list())
print(f"  torch {torch.__version__} | cuda {torch.version.cuda} | {arch} kernels: {arch in available}")
if arch not in available:
    print(f"  !! this torch build has no {arch} kernels; pick a matching --index-url wheel", file=sys.stderr)
PYEOF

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

# Vendor repos are cloned at the EXACT commits this setup was verified against.
# Unpinned branch clones drift, and the pinned dependency versions later in this
# script were chosen against these HEADs. Pixal3D and TRELLIS.2 were previously
# MISSING from this script entirely (cloned by hand during development), so a
# fresh machine could not build at all.
declare -A VENDOR_PINS=(
  [Pixal3D]="TencentARC/Pixal3D f7cf38429b0bd264f1995f0f8743a88b1c728b94"
  [TRELLIS.2]="microsoft/TRELLIS.2 75fbf0183001ed9876c8dbb35de6b68552ee08bd"
  [nvdiffrast]="NVlabs/nvdiffrast 253ac4fcea7de5f396371124af597e6cc957bfae"
  [CuMesh]="JeffreyXiang/CuMesh 12289e1062f0603f2f0d0771b02e1395d247f26f"
  [FlexGEMM]="JeffreyXiang/FlexGEMM 6dd94a859c26ee8246888502eada3dd8ad85532e"
)

clone_pinned () {
  local name="$1" repo="$2" sha="$3" dir="vendor/$1"
  if [[ -d "$dir/.git" ]]; then
    local head; head="$(git -C "$dir" rev-parse HEAD)"
    if [[ "$head" == "$sha" ]]; then
      echo "  ok: vendor/$name at pinned ${sha:0:10}"
      return 0
    fi
    echo "  !! vendor/$name is at ${head:0:10}, expected ${sha:0:10} (drift or manual edit)." >&2
    echo "     Re-cloning at the pinned commit; local changes in it are lost." >&2
    rm -rf "$dir"
  fi
  # --recursive: CuMesh vendors cubvh/xatlas and TRELLIS.2 vendors Eigen as
  # submodules; a plain clone leaves them empty and the C++ builds die on
  # missing headers.
  git clone -q --recursive "https://github.com/$repo.git" "$dir"
  git -C "$dir" checkout -q "$sha"
  git -C "$dir" submodule update --init --recursive -q || echo "  !! $name submodule init FAILED" >&2
  echo "  cloned vendor/$name at ${sha:0:10}"
}

mkdir -p vendor
for name in Pixal3D TRELLIS.2 nvdiffrast CuMesh FlexGEMM; do
  read -r repo sha <<< "${VENDOR_PINS[$name]}"
  clone_pinned "$name" "$repo" "$sha"
done

# Apply the fermi3d source fixes to Pixal3D, idempotently. Without these three
# patches: NAF-off dies on a feature-width mismatch (proj_linear expects 2048
# channels, the extractor emits 1024) and mesh extraction OOMs even on 32 GB
# cards. See the comments inside patches/pixal3d.patch for the full reasons.
apply_vendor_patch () {
  local patch="$1" dir="$2"
  if git -C "$dir" apply --reverse --check "$patch" 2>/dev/null; then
    echo "  ok: $(basename "$patch") already applied in $dir"
    return 0
  fi
  if git -C "$dir" apply --check "$patch" 2>/dev/null; then
    git -C "$dir" apply "$patch"
    echo "  applied $(basename "$patch") to $dir"
    return 0
  fi
  echo "  !! $patch does not apply cleanly to $dir (upstream drift?)." >&2
  echo "     Inspect with: git -C $dir apply --check -v $patch" >&2
  return 1
}
apply_vendor_patch "$PWD/patches/pixal3d.patch" vendor/Pixal3D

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
echo "  $VENV/bin/python vendor/Pixal3D/inference.py --image in/PHOTO.jpg --output out.glb"