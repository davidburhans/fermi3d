"""Pixal3D subprocess adapter: photo(s) in, GLB out.

One process per job, invoked serially by the service, because both Pixal3D modes
need the card to themselves (measured peaks: 24,730 MiB standard / 6,844 MiB
low-VRAM). The adapter owns everything the shell script owned: PYTHONPATH for the
non-installable vendor repos, the attention backend choice, absolute model path
(a relative one silently becomes a Hugging Face repo id), and the log capture.

The port (:class:`InferenceRunner`) exists so the service is testable without a
GPU; :class:`Pixal3DRunner` is the real adapter.

Example:
    >>> runner = Pixal3DRunner(repo_root=Path("."))          # doctest: +SKIP
    >>> result = runner.run_single(photo=Path("a.jpg"), output=Path("a.glb"), low_vram=True)
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class RunResult:
    """Outcome of one inference invocation.

    ``oom`` is decided from the FULL captured log in :meth:`Pixal3DRunner._execute`,
    not from ``log_tail``: the tail is a window, so an OOM line pushed out of it by
    trailing progress output would otherwise be missed and the retry skipped.
    """

    ok: bool
    output: Path | None
    log_tail: str
    elapsed_seconds: float
    exit_code: int
    oom: bool = False
    #: The resolution actually sampled at, after the token-budget loop stepped the
    #: cascade down. None when the run never reached sampling. This is a fact about
    #: the output, not about the request: the cascade asked for is CASCADE_RESOLUTION,
    #: and the two can differ on a voxel-heavy scene.
    cascade_resolution: int | None = None


class InferenceRunner(Protocol):
    """Driven port: turn staged photos into one GLB."""

    def run_single(self, *, photo: Path, output: Path, low_vram: bool) -> RunResult: ...

    def run_fusion(self, *, views_dir: Path, output: Path, low_vram: bool) -> RunResult: ...


#: Manual FOV (radians) for single-photo runs. Pixal3D's default FOV path uses
#: MoGe-2 (Ruicheng/moge-2-vitl), whose repo is EMPTY — model.pt 404s, observed
#: live via the webapp on 2026-11-11 — and whose licence is CC-BY-NC-SA, which
#: this project excludes anyway. run_pixal3d.sh bypasses both with --fov 0.2;
#: the runner must do the same or every single-photo job dies ~35 s in.
#: Override the value with FERMI3D_FOV (radians, must be positive). There is no
#: "use MoGe instead" option: the pinned repo is empty (hard 404) and its licence
#: is CC-BY-NC-SA, which this project excludes — a non-positive or malformed
#: FERMI3D_FOV falls back to the default rather than walking into that 404.
DEFAULT_FOV_RADIANS = 0.2

#: Stage banners Pixal3D prints: "[Pipeline] ...", "[Inference] ...", "[NAF] ...",
#: "[ImageCond] ...", "[MoGe-2] ...", "[Done] ...".
_STAGE_LINE = re.compile(r"^\[[A-Za-z][\w-]*\]")

#: The one line that reports the resolution a run ACTUALLY used, which is not
#: necessarily the one that was asked for. sample_shape_slat_cascade steps the
#: cascade down by 128 at a time until its token budget fits, floored at 1024
#: (pixal3d_image_to_3d.py:738-749), and announces the real value in the sampling
#: banner. Without this, nothing recorded what quality a job really produced — the
#: journal only ever held the cascade we requested.
_CASCADE_USED = re.compile(r"Sampling HR shape SLat \(proj, (\d+)\)")

#: Emitted when the requested resolution was reduced before sampling, or when the
#: shape SLat was decoded at a different resolution than it was sampled at.
_CASCADE_REDUCED = re.compile(
    r"Due to the limited number of tokens, the resolution is reduced to (\d+)"
)

#: How much raw output to keep, and how many stage banners to keep beside it.
MAX_LOG_LINES = 40
MAX_STAGE_LINES = 30

#: How many cascade facts to preserve beside the tail.
MAX_CASCADE_LINES = 10

#: How a CUDA OOM announces itself. Matched against the captured log rather than
#: the exit code: the process exits 1 for every failure mode alike.
_OOM_MARKERS = ("CUDA out of memory", "torch.OutOfMemoryError", "HIP out of memory")


def summarise_log(log: str) -> str:
    """Keep the last of ``log`` PLUS every stage banner, so context survives.

    A torch traceback runs to 40+ lines and would consume the whole tail by
    itself, discarding the only record of which stage produced it. Observed
    2026-12-11: a stored failure was 41 lines, 40 of them traceback, and none of
    them said where the run died. Progress is kept additively alongside the tail
    rather than filtering traceback frames out of it — the tempting alternative,
    and the wrong one, because the final exception line is what you must not lose.

    The cascade the run actually used is preserved too. It is printed inside the
    sampling banner and the token-budget warning, neither of which starts with a
    bracket, so neither would survive the tail on a long run — and the resolution
    a job really ran at was otherwise unrecoverable.

    Example:
        >>> summarise_log("[Pipeline] Loading\\nboom")
        '--- stage progress ---\\n[Pipeline] Loading\\n--- last output ---\\nboom'
    """
    lines = log.splitlines()
    tail = "\n".join(lines[-MAX_LOG_LINES:])
    stages = [line for line in lines if _STAGE_LINE.match(line)][-MAX_STAGE_LINES:]
    cascade = [line for line in lines if _CASCADE_USED.search(line) or _CASCADE_REDUCED.search(line)]
    cascade = cascade[-MAX_CASCADE_LINES:]
    sections = []
    if stages:
        sections.append("--- stage progress ---\n" + "\n".join(stages))
    if cascade:
        sections.append("--- cascade used ---\n" + "\n".join(cascade))
    if not sections:
        return tail
    return "\n".join(sections) + "\n--- last output ---\n" + tail


def cascade_resolution(log: str) -> int | None:
    """The resolution the run actually sampled at, or None if the log never says.

    This is the value after the token-budget loop stepped the cascade down, not the
    one requested. None means the run died before sampling — which is itself the
    answer for an OOM inside the sparse-structure stage.

    Example:
        >>> cascade_resolution("Sampling HR shape SLat (proj, 1280)")
        1280
        >>> cascade_resolution("no output") is None
        True
    """
    matches = _CASCADE_USED.findall(log)
    if not matches:
        return None
    return int(matches[-1])


def is_oom(log: str) -> bool:
    """True when a run died exhausting GPU memory.

    Example:
        >>> is_oom("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 3.7 GiB")
        True
    """
    return any(marker in log for marker in _OOM_MARKERS)


#: The sparse-structure cascade BOTH modes run at, passed explicitly.
#:
#: Upstream defaults this to `1024 if low_vram else 1536` (inference.py:253), which
#: couples output quality to a memory-management flag. That coupling is not
#: necessary: every `self.low_vram` branch in pixal3d_image_to_3d.py is a
#: to(device)/cpu() pair around one stage, so low_vram is purely model residency and
#: never touches sampling, guidance or resolution. Upstream documents the
#: decoupling itself ("Force 1536 even in low-VRAM mode").
#:
#: Naming it here means the quality tier is a constant and the memory toggle only
#: decides where the weights live. CAUTION: the low-VRAM VRAM gate was calibrated
#: against a 1024 cascade (6,844 MiB peak) and is now unvalidated — see VramGate.
CASCADE_RESOLUTION = 1536


class Pixal3DRunner:
    """Adapter around vendor/Pixal3D/inference{,_mv}.py."""

    #: Wall-clock cap per job. Measured runs are 87-137 s; the cap exists so a
    #: wedged CUDA call cannot hold the queue forever, not as an estimate.
    TIMEOUT_SECONDS = 3_600

    def __init__(
        self,
        repo_root: Path | str,
        python: Path | str | None = None,
        timeout_seconds: float | None = None,
    ) -> None:
        self._root = Path(repo_root).resolve()
        self._python = str(Path(python) if python else self._root / ".venv-pixal3d" / "bin" / "python")
        self._timeout = timeout_seconds or self.TIMEOUT_SECONDS
        self._model = str(self._root / "weights" / "Pixal3D")
        self._infer = self._root / "vendor" / "Pixal3D" / "inference.py"
        self._infer_mv = self._root / "vendor" / "Pixal3D" / "inference_mv.py"
        self._capability_cache: dict[str, bool] = {}

    def run_single(self, *, photo: Path, output: Path, low_vram: bool) -> RunResult:
        command = self._command_single(photo, output, low_vram)
        return self._execute(command, output)

    def _command_single(self, photo: Path, output: Path, low_vram: bool) -> list[str]:
        """Build the inference.py command line. Separate so tests assert on it
        without spawning an interpreter."""
        command = [
            self._python, str(self._infer),
            "--image", str(photo),
            "--output", str(output),
            "--model_path", self._model,
        ]
        # A non-positive or malformed override falls back to the default: the
        # MoGe path it would select is a guaranteed 404 on an empty repo.
        try:
            fov = float(os.environ.get("FERMI3D_FOV", DEFAULT_FOV_RADIANS))
        except ValueError:
            fov = DEFAULT_FOV_RADIANS
        if fov <= 0:
            fov = DEFAULT_FOV_RADIANS
        command += ["--fov", str(fov)]
        if low_vram:
            command.append("--low_vram")
        # Explicit, so --low_vram cannot silently halve the output resolution.
        command += ["--resolution", str(CASCADE_RESOLUTION)]
        return command

    def run_fusion(self, *, views_dir: Path, output: Path, low_vram: bool) -> RunResult:
        command = [
            self._python, str(self._infer_mv),
            "--views_dir", str(views_dir),
            "--output", str(output),
            "--model_path", self._model,
        ]
        if low_vram:
            command.append("--low_vram")
        command += ["--resolution", str(CASCADE_RESOLUTION)]
        return self._execute(command, output)

    def _env(self) -> dict[str, str]:
        """Environment mirroring run_pixal3d.sh: vendor paths, sdpa, alloc conf, NAF.

        Capability probes (flash_attn, natten) are cached: they answer the same
        question every job and spawning an interpreter per job wastes seconds.
        """
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(
            [str(self._root / "vendor" / "TRELLIS.2"), str(self._root / "vendor" / "Pixal3D")]
            + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
        )
        env.setdefault("CUDA_HOME", self._cuda_home())
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        # flash_attn cannot be built for sm_120 here; prefer it only if importable.
        if "ATTN_BACKEND" not in env:
            env["ATTN_BACKEND"] = "flash_attn" if self._can_import("flash_attn") else "sdpa"
        # NAF upsampling needs the natten CUDA extension, which has no sm_120
        # support. Without this the job dies in _load_naf() ~30 s in (observed
        # 2026-11-11 via the webapp); inference.py honours FERMI3D_NO_NAF=1 by
        # skipping NAF, at the cost of slightly softer high-res detail.
        if "FERMI3D_NO_NAF" not in env and not self._can_import("natten"):
            env["FERMI3D_NO_NAF"] = "1"
        return env

    def _cuda_home(self) -> str:
        """CUDA toolkit root: explicit env, then the usual locations, then nvcc on PATH.

        ``/opt/cuda`` alone was simply wrong on any box that installed the toolkit
        elsewhere (Debian/Ubuntu use /usr/local/cuda-13.x), and torch reads
        CUDA_HOME when it rebuilds a CUDA op at run time. Mirrors resolve_cuda_home
        in cuda_env.sh, which the shell entry points share.
        """
        override = os.environ.get("CUDA_HOME")
        if override:
            return override
        for candidate in ("/usr/local/cuda", "/usr/local/cuda-13", "/opt/cuda"):
            if (Path(candidate) / "bin" / "nvcc").exists():
                return candidate
        located = shutil.which("nvcc")
        if located:
            return str(Path(located).resolve().parent.parent)
        return "/opt/cuda"

    def _can_import(self, module: str) -> bool:
        """Cached `python -c "import <module>"` probe against the pixal3d venv."""
        cached = self._capability_cache.get(module)
        if cached is None:
            try:
                subprocess.run(
                    [self._python, "-c", f"import {module}"],
                    capture_output=True, timeout=120, check=True,
                )
                cached = True
            except Exception:  # noqa: BLE001 — any failure means "not available"
                cached = False
            self._capability_cache[module] = cached
        return cached

    def _execute(self, command: list[str], output: Path) -> RunResult:
        """Run one inference command, capturing the log tail for the UI."""
        output.parent.mkdir(parents=True, exist_ok=True)
        start = time.time()
        try:
            completed = subprocess.run(
                command, capture_output=True, text=True,
                timeout=self._timeout, env=self._env(), cwd=str(self._root),
            )
        except subprocess.TimeoutExpired:
            return RunResult(False, None, f"timed out after {self._timeout}s", time.time() - start, -1)
        except OSError as exc:
            return RunResult(False, None, f"could not start inference: {exc}", time.time() - start, -1)
        elapsed = time.time() - start
        log = (completed.stdout or "") + (completed.stderr or "")
        ok = completed.returncode == 0 and output.exists() and output.stat().st_size > 0
        return RunResult(ok, output if ok else None, summarise_log(log), elapsed,
                         completed.returncode, oom=is_oom(log),
                         cascade_resolution=cascade_resolution(log))
