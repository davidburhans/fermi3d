#!/usr/bin/env bash
# Photos -> 3D models with Pixal3D, run SERIALLY so only one model occupies the GPU.
#
# Why serial and why one process per photo:
#   Measured peak VRAM on this box (RTX 5090, one photo, 1536 cascade):
#     standard mode  24,730 MiB   (87 s)
#     --low_vram      8,602 MiB  (114 s)
#   Both figures are for the 1536 cascade. The low-VRAM number used to read 6,844 MiB,
#   measured when the flag also dropped the cascade to 1024; that configuration is gone, so the
#   figure was replaced by measurement rather than scaled by guesswork.
#   Upstream documents "~18 GB", which the standard measurement contradicts by nearly 7 GB — the
#   gate below uses the measured figures, not the doc figure. Both modes need the card to
#   themselves, so this runs with basalt stopped, and each photo gets its own process so the CUDA
#   context is torn down between them rather than accumulating.
#
# Usage:
#   ./run_pixal3d.sh                      # all photos, standard mode, 1536 res, needs ~30 GB free
#   ./run_pixal3d.sh --low_vram           # ~9 GB peak, fits a 16 GB card, ~31% slower
#   ./run_pixal3d.sh --resolution 1024    # cheaper cascade: 7,299 MiB peak, fewer triangles
#   ./run_pixal3d.sh --fov 0.35           # override the default manual FOV (0.2 rad)
#   FERMI3D_SOURCE=in FERMI3D_OUT=out ./run_pixal3d.sh
#
# Flags after this script are forwarded verbatim to vendor/Pixal3D/inference.py.
set -uo pipefail
cd "$(dirname "$0")"

VENV=.venv-pixal3d
PY="$VENV/bin/python"
INFER=vendor/Pixal3D/inference.py
SOURCE="${FERMI3D_SOURCE:-in}"
OUT="${FERMI3D_OUT:-out/pixal3d}"
# Absolute on purpose: Pixal3D decides local-vs-repo with os.path.exists(f"{path}/pipeline.json"),
# and a relative path that misses the CWD silently becomes a Hugging Face repo id.
MODEL="$PWD/weights/Pixal3D"

export PYTHONPATH="$PWD/vendor/TRELLIS.2:$PWD/vendor/Pixal3D${PYTHONPATH:+:$PYTHONPATH}"
# Resolved, not assumed — /opt/cuda is this machine's layout. See cuda_env.sh.
source cuda_env.sh
export CUDA_HOME="$(resolve_cuda_home)"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

if [[ ! -x "$PY" ]]; then
  echo "run_pixal3d.sh: no $VENV — run ./setup_pixal3d.sh first" >&2; exit 1
fi
if [[ ! -d "$MODEL/ckpts" ]]; then
  echo "run_pixal3d.sh: missing $MODEL/ckpts" >&2; exit 1
fi
if [[ ! -f "$MODEL/pipeline.json" ]]; then
  echo "run_pixal3d.sh: missing $MODEL/pipeline.json" >&2
  echo "  Without it Pixal3D treats the weights dir as a repo id and 404s." >&2
  exit 1
fi

# Every model pipeline.json references needs BOTH a .json and a .safetensors, or the eager
# from_pretrained() fails partway through loading. Check before spending GPU time.
missing=$("$PY" - "$MODEL" <<'PYEOF'
import json, os, sys
base = sys.argv[1]
models = json.load(open(os.path.join(base, "pipeline.json")))["args"]["models"]
bad = [f"{role} ({rel})" for role, rel in models.items()
       if not (os.path.exists(f"{base}/{rel}.json") and os.path.exists(f"{base}/{rel}.safetensors"))]
print("\n".join(bad))
PYEOF
)
if [[ -n "$missing" ]]; then
  echo "run_pixal3d.sh: incomplete weights — these models are missing a .json or .safetensors:" >&2
  echo "$missing" >&2
  echo "  hf download TencentARC/Pixal3D --include 'ckpts/*' --local-dir weights/Pixal3D" >&2
  exit 1
fi

mkdir -p "$OUT"
LOG="$OUT/run.log"
: > "$LOG"

echo "=============================================================="
echo " Pixal3D serial run"
echo "   source : $SOURCE"
echo "   output : $OUT"
echo "   log    : $LOG"
echo "=============================================================="

# Report what the GPU looks like before committing to a run, rather than OOMing three photos in.
echo
echo "--- GPU before start ---" | tee -a "$LOG"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader | tee -a "$LOG"

# nullglob so unmatched patterns expand to nothing rather than staying literal strings that
# would then be passed to inference.py as fake filenames and fail as bogus photos.
shopt -s nullglob
photos=( "$SOURCE"/*.jpg "$SOURCE"/*.jpeg "$SOURCE"/*.png "$SOURCE"/*.JPG "$SOURCE"/*.PNG )
shopt -u nullglob
if [[ ${#photos[@]} -eq 0 ]]; then
  echo "run_pixal3d.sh: no images in $SOURCE" >&2
  echo "  Put photos there (mkdir -p $SOURCE && cp your-photos $SOURCE/)," >&2
  echo "  or point somewhere else: FERMI3D_SOURCE=/path/to/photos ./run_pixal3d.sh" >&2
  exit 1
fi
echo "found ${#photos[@]} image(s)"

# Preflight the import chain once, before spending minutes per photo. A broken environment fails
# identically every time, so without this a bad venv burns the whole batch producing the same
# traceback seven times over.
echo
echo "--- preflight: import chain ---" | tee -a "$LOG"
if ! "$PY" -c "import pixal3d.pipelines, pixal3d.pipelines.rembg, o_voxel, cumesh, nvdiffrast" 2>>"$LOG"; then
  echo "" | tee -a "$LOG"
  echo "PREFLIGHT FAILED — the environment cannot import Pixal3D. Nothing was attempted." | tee -a "$LOG"
  echo "Last lines of the error:" | tee -a "$LOG"
  tail -5 "$LOG"
  echo "" | tee -a "$LOG"
  echo "Rebuild with: ./setup_pixal3d.sh" | tee -a "$LOG"
  exit 1
fi
echo "  imports OK" | tee -a "$LOG"

# Guard against a background remover that is gated or non-commercial. pipeline.json ships with
# briaai/RMBG-2.0, which 403s for everyone without a BRIA agreement AND is not commercially
# usable; setup_pixal3d.sh swaps it for ZhengPeng7/BiRefNet (MIT). Detect a regression here
# rather than failing 31 seconds into the first photo.
rembg_model=$("$PY" - "$MODEL" <<'PYEOF'
import json, sys
try:
    print(json.load(open(f"{sys.argv[1]}/pipeline.json"))["args"]["rembg_model"]["args"]["model_name"])
except Exception:
    print("unknown")
PYEOF
)
echo "  rembg model: $rembg_model" | tee -a "$LOG"
case "$rembg_model" in
  briaai/*)
    echo "  ERROR: $rembg_model is gated and non-commercial." | tee -a "$LOG"
    echo "  Re-run ./setup_pixal3d.sh to swap it for ZhengPeng7/BiRefNet (MIT)." | tee -a "$LOG"
    exit 1 ;;
esac

# NAF upsampling needs the `natten` CUDA extension, which ships no wheels and documents Blackwell
# support for SM100/SM103 rather than the 5090's SM120. Detect it instead of assuming: if natten
# is absent, turn NAF off so the run proceeds with softer high-res detail instead of dying.
if [[ "${FERMI3D_NO_NAF:-}" != "1" ]] && ! "$PY" -c "import natten" 2>/dev/null; then
  export FERMI3D_NO_NAF=1
  echo "  natten unavailable -> NAF upsampling OFF (set FERMI3D_NO_NAF=0 to force it on)" | tee -a "$LOG"
else
  echo "  natten available   -> NAF upsampling ON" | tee -a "$LOG"
fi

# Pixal3D defaults its attention backend to flash_attn, which is NOT installed here and cannot be
# built for sm_120 (sdist only). Its config.py accepts sdpa, which is torch's own
# scaled_dot_product_attention — same maths, no extension, no arch support question. Only prefer
# flash_attn when it is genuinely importable.
if "$PY" -c "import flash_attn" 2>/dev/null; then
  export ATTN_BACKEND="${ATTN_BACKEND:-flash_attn}"
else
  export ATTN_BACKEND="${ATTN_BACKEND:-sdpa}"
fi
echo "  attention backend: $ATTN_BACKEND" | tee -a "$LOG"

# Refuse to start rather than OOM seven times. These thresholds are the measured peaks plus
# headroom for the CUDA context and fragmentation: standard measured 24,730 MiB. The old 20,000
# MiB figure came from upstream's "~18 GB" claim and would have let a 24 GB card start a run that
# then died partway through mesh extraction.
#
# The low-VRAM figure is measured, not scaled: 8,602 MiB peak for a 12.5 Mpx photo at the 1536
# cascade on 2026-12-11, against 7,299 MiB at 1024 for the same photo. The gate sits above the
# peak because the token-budget loop can hold at 1536 on a scene denser than the probe photo.
# Keep these in step with VramGate in src/fermi3d/webapp/gpu.py — they drifted once already.
free_mib=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
needed=29500
[[ "$*" == *--low_vram* ]] && needed=11000
if [[ "${free_mib:-0}" -lt "$needed" ]]; then
  echo "" | tee -a "$LOG"
  echo "NOT ENOUGH FREE VRAM: ${free_mib} MiB free, ~$((needed/1000)) GB needed." | tee -a "$LOG"
  echo "Something else is holding the GPU. Check with:" | tee -a "$LOG"
  echo "  nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv" | tee -a "$LOG"
  echo "Nothing was attempted. Re-run once the card is free." | tee -a "$LOG"
  exit 1
fi
echo "  free VRAM: ${free_mib} MiB (need ~$((needed/1000)) GB)" | tee -a "$LOG"

# FOV default: MoGe estimation is not a viable option — Ruicheng/moge-2-vitl is an
# EMPTY repo (model.pt 404s, verified 2026-11-11) and CC-BY-NC-SA besides, so this
# project never uses it. Default to the same manual 0.2 rad the webapp uses. An
# explicit --fov on the command line wins; FERMI3D_FOV (positive) overrides the
# default; a non-positive or malformed value is an error, not a 404.
FOV_ARGS=()
if [[ " $* " != *" --fov "* ]]; then
  fov="${FERMI3D_FOV:-0.2}"
  if ! awk "BEGIN{exit !($fov > 0)}" 2>/dev/null; then
    echo "run_pixal3d.sh: FERMI3D_FOV='$fov' is not a positive number." >&2
    echo "  MoGe FOV estimation is not an option (empty upstream repo, NC licence);" >&2
    echo "  set FERMI3D_FOV to a positive radian value (default 0.2) or pass --fov." >&2
    exit 1
  fi
  FOV_ARGS=(--fov "$fov")
fi
echo "  FOV: ${FOV_ARGS[*]}" | tee -a "$LOG"

# Pin the cascade. Upstream defaults it to `1024 if --low_vram else 1536`, which quietly halves
# output resolution whenever low-VRAM mode is on. That coupling is not necessary — low_vram is
# purely model residency (every self.low_vram branch in the pipeline is a to(device)/cpu() pair)
# — and upstream documents `--low_vram --resolution 1536` as supported. Passing it here makes
# quality a constant and the memory toggle only about where the weights live. An explicit
# --resolution on the command line still wins.
RESOLUTION_ARGS=()
if [[ " $* " != *" --resolution "* ]]; then
  RESOLUTION_ARGS=(--resolution "${FERMI3D_RESOLUTION:-1536}")
fi
echo "  cascade resolution: ${RESOLUTION_ARGS[*]:-<upstream default>}" | tee -a "$LOG"

ok=0; failed=0
for photo in "${photos[@]}"; do
  name="$(basename "${photo%.*}")"
  target="$OUT/${name}.glb"

  echo
  echo "=== $name ===" | tee -a "$LOG"
  start=$SECONDS

  "$PY" "$INFER" \
    --image "$photo" \
    --output "$target" \
    --model_path "$MODEL" \
    "${FOV_ARGS[@]}" "${RESOLUTION_ARGS[@]}" "$@" 2>&1 | tee -a "$LOG"

  status=${PIPESTATUS[0]}
  elapsed=$((SECONDS - start))

  if [[ $status -eq 0 && -s "$target" ]]; then
    size=$(du -h "$target" | cut -f1)
    echo "--- $name OK in ${elapsed}s ($size) ---" | tee -a "$LOG"
    ok=$((ok + 1))
  else
    echo "--- $name FAILED after ${elapsed}s (exit $status) ---" | tee -a "$LOG"
    failed=$((failed + 1))
  fi
done

echo
echo "=============================================================="
echo " $ok succeeded, $failed failed"
[[ $ok -gt 0 ]] && ls -lh "$OUT"/*.glb 2>/dev/null
echo " Full log: $LOG"
echo "=============================================================="

if grep -qiE "moge|Ruicheng" "$LOG"; then
  cat <<'EOF'

The log mentions MoGe. Pixal3D's FOV estimator defaults to "Ruicheng/moge-2-vitl",
which is an empty repository (model.pt 404s). Retry with a manual FOV to bypass it:

    ./run_pixal3d.sh --fov 0.2

0.2 rad is Pixal3D's own suggested value; raise it if geometry looks pinched.
EOF
fi