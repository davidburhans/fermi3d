#!/usr/bin/env bash
# Resolve CUDA_HOME for the scripts that build CUDA extensions.
#
# Sourced, not executed:
#   source "$(dirname "$0")/cuda_env.sh"
#   export CUDA_HOME="$(resolve_cuda_home)"
#
# Why this exists: every caller used to hardcode `CUDA_HOME=${CUDA_HOME:-/opt/cuda}`.
# /opt/cuda is this machine's layout; Debian/Ubuntu put the toolkit at
# /usr/local/cuda-13.x and most people never create /opt/cuda at all. With the
# wrong CUDA_HOME, torch's cpp_extension fails all eight extension builds one by
# one instead of failing once, loudly, at the top.

# Echo the CUDA toolkit root to use. An explicit CUDA_HOME always wins; otherwise
# probe the conventional locations, then fall back to whatever nvcc is on PATH.
# Never fails: when nothing is found it echoes the historical default so the
# caller's own "no nvcc" warning fires with a path worth naming.
resolve_cuda_home() {
  if [[ -n "${CUDA_HOME:-}" ]]; then
    printf '%s' "$CUDA_HOME"
    return 0
  fi
  local candidate
  for candidate in /usr/local/cuda /usr/local/cuda-13 /opt/cuda; do
    if [[ -x "$candidate/bin/nvcc" ]]; then
      printf '%s' "$candidate"
      return 0
    fi
  done
  if command -v nvcc >/dev/null 2>&1; then
    # .../bin/nvcc -> .../bin -> toolkit root
    dirname "$(dirname "$(command -v nvcc)")"
    return 0
  fi
  printf '%s' /opt/cuda
}

# True when a usable nvcc was actually located, so callers can warn instead of
# letting eight builds fail. Uses the same resolution as resolve_cuda_home.
cuda_nvcc_found() {
  [[ -x "$(resolve_cuda_home)/bin/nvcc" ]]
}