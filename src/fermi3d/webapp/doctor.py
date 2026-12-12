"""Environment preflight: turn mysterious late failures into an early diagnosis.

Every machine-specific trap this project has hit (missing venv, missing vendor
clone, unapplied Pixal3D patches, unlicensed rembg default, busy GPU, wrong
CUDA arch in the built extensions, absent natten) used to surface as a cryptic
traceback 30+ seconds into a conversion job. These checks run at server boot,
log a summary, and serve at /api/health so the UI can banner what is missing.

The command runner is injectable so the whole module is testable without a GPU
or a real environment.

Example:
    >>> results = run_doctor(Path("."))                     # doctest: +SKIP
    >>> [r.name for r in results if r.level == "fail"]      # doctest: +SKIP
    []
"""

from __future__ import annotations

import argparse
import json
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

#: Free-VRAM gates, matching gpu.VramGate (measured peaks + headroom).
LOW_VRAM_NEEDED_MIB = 9_000
STANDARD_NEEDED_MIB = 27_000

CommandRunner = Callable[[list[str]], "subprocess.CompletedProcess[str]"]


@dataclass(frozen=True)
class CheckResult:
    """One preflight verdict. ``level`` is ok / warn / fail."""

    name: str
    level: str
    message: str
    fix: str = ""

    def to_dict(self) -> dict[str, str]:
        return {"name": self.name, "level": self.level, "message": self.message, "fix": self.fix}


class _RealRunner(Protocol):
    def __call__(self, command: list[str]) -> subprocess.CompletedProcess[str]: ...


def _default_runner(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(command, capture_output=True, text=True, timeout=120)


def run_doctor(repo_root: Path | str, runner: CommandRunner | None = None) -> list[CheckResult]:
    """Run every check against ``repo_root``. Never raises: a check that itself
    errors becomes a fail verdict quoting the error."""
    run = runner or _default_runner
    root = Path(repo_root).resolve()
    checks: list[Callable[[Path, CommandRunner], CheckResult]] = [
        _check_venv,
        _check_vendor_sources,
        _check_pixal3d_patch,
        _check_weights,
        _check_rembg_license,
        _check_gpu,
        _check_torch_arch,
        _check_natten,
    ]
    results: list[CheckResult] = []
    for check in checks:
        try:
            results.append(check(root, run))
        except Exception as exc:  # noqa: BLE001 — doctor must never die
            results.append(CheckResult(check.__name__.removeprefix("_check_"), "fail",
                                       f"check errored: {type(exc).__name__}: {exc}"))
    return results


def _run(run: CommandRunner, command: list[str]) -> subprocess.CompletedProcess[str]:
    return run(command)


# -- individual checks ------------------------------------------------------------


def _check_venv(root: Path, run: CommandRunner) -> CheckResult:
    python = root / ".venv-pixal3d" / "bin" / "python"
    if python.exists():
        return CheckResult("venv", "ok", ".venv-pixal3d present")
    return CheckResult("venv", "fail", ".venv-pixal3d missing — no inference environment",
                       "./setup_pixal3d.sh")


def _check_vendor_sources(root: Path, run: CommandRunner) -> CheckResult:
    required = [
        "vendor/Pixal3D/inference.py",
        "vendor/Pixal3D/inference_mv.py",
        "vendor/TRELLIS.2/o-voxel",
        "vendor/nvdiffrast",
    ]
    missing = [rel for rel in required if not (root / rel).exists()]
    if not missing:
        return CheckResult("vendor", "ok", "vendor sources present")
    return CheckResult("vendor", "fail", f"missing vendor sources: {', '.join(missing)}",
                       "./setup_pixal3d.sh (clones pinned commits and applies patches)")


def _check_pixal3d_patch(root: Path, run: CommandRunner) -> CheckResult:
    """The fermi3d patches to vendor/Pixal3D are not upstream; verify they are in.

    Without them: NAF-off crashes on a feature-width mismatch and mesh extraction
    OOMs even on 32 GB cards (see patches/pixal3d.patch).
    """
    inference = root / "vendor" / "Pixal3D" / "inference.py"
    if not inference.exists():
        return CheckResult("pixal3d-patch", "warn", "inference.py absent; cannot verify patch")
    text = inference.read_text(errors="replace")
    if "FERMI3D_NO_NAF" in text:
        return CheckResult("pixal3d-patch", "ok", "fermi3d Pixal3D patches applied")
    return CheckResult(
        "pixal3d-patch", "fail",
        "vendor/Pixal3D is unpatched upstream — NAF-off will crash and mesh extraction OOMs",
        "git -C vendor/Pixal3D apply ../../patches/pixal3d.patch (or re-run ./setup_pixal3d.sh)",
    )


def _check_weights(root: Path, run: CommandRunner) -> CheckResult:
    base = root / "weights" / "Pixal3D"
    if not (base / "pipeline.json").exists():
        return CheckResult("weights", "fail", "weights/Pixal3D/pipeline.json missing",
                           "hf download TencentARC/Pixal3D --local-dir weights/Pixal3D")
    ckpts = base / "ckpts"
    n = len(list(ckpts.glob("*.safetensors"))) if ckpts.is_dir() else 0
    if n == 0:
        return CheckResult("weights", "fail", "weights/Pixal3D/ckpts has no .safetensors",
                           "hf download TencentARC/Pixal3D --include 'ckpts/*' --local-dir weights/Pixal3D")
    return CheckResult("weights", "ok", f"{n} checkpoint shards present")


def _check_rembg_license(root: Path, run: CommandRunner) -> CheckResult:
    """pipeline.json ships with gated, non-commercial briaai/RMBG-2.0; setup
    swaps it for MIT BiRefNet. Verify the swap survived (a re-download undoes it)."""
    config = root / "weights" / "Pixal3D" / "pipeline.json"
    if not config.exists():
        return CheckResult("rembg", "warn", "pipeline.json absent; cannot check rembg model")
    try:
        payload = json.loads(config.read_text())
        model = payload["args"]["rembg_model"]["args"]["model_name"]
    except (KeyError, json.JSONDecodeError) as exc:
        return CheckResult("rembg", "warn", f"cannot parse rembg model from pipeline.json: {exc}")
    if str(model).startswith("briaai/"):
        return CheckResult("rembg", "fail",
                           f"rembg model is {model} (gated, non-commercial) — re-run setup to swap it",
                           "./setup_pixal3d.sh")
    return CheckResult("rembg", "ok", f"rembg model: {model}")


def _check_gpu(root: Path, run: CommandRunner) -> CheckResult:
    try:
        completed = _run(run, ["nvidia-smi", "--query-gpu=name,memory.free,memory.total",
                               "--format=csv,noheader,nounits"])
        if completed.returncode != 0:
            return CheckResult("gpu", "fail", f"nvidia-smi failed: {completed.stderr.strip()[:120]}")
        name, free, total = (part.strip() for part in completed.stdout.splitlines()[0].split(","))
        free_mib = int(free)
    except (OSError, ValueError, IndexError) as exc:
        return CheckResult("gpu", "fail", f"cannot query GPU: {type(exc).__name__}: {exc}")
    detail = f"{name}: {free_mib} MiB free of {total} MiB"
    if free_mib >= STANDARD_NEEDED_MIB:
        return CheckResult("gpu", "ok", detail + " — fits standard and low-VRAM modes")
    if free_mib >= LOW_VRAM_NEEDED_MIB:
        return CheckResult("gpu", "warn", detail + " — fits low-VRAM mode only (tick the box)")
    return CheckResult("gpu", "warn",
                       detail + f" — fits neither mode yet (< {LOW_VRAM_NEEDED_MIB} MiB); "
                                "jobs will be rejected",
                       "free the GPU (e.g. stop the LLM server) or retry later")


def _check_torch_arch(root: Path, run: CommandRunner) -> CheckResult:
    """The built extensions must carry kernels for THIS GPU's compute capability."""
    python = root / ".venv-pixal3d" / "bin" / "python"
    if not python.exists():
        return CheckResult("torch-arch", "warn", "venv absent; skipped")
    try:
        # '|' delimiter: whitespace-splitting breaks when the capability string
        # is empty (no CUDA device), collapsing two fields into one.
        completed = _run(run, [str(python), "-c",
                               "import torch;"
                               "cap=''.join(map(str, torch.cuda.get_device_capability(0)))"
                               " if torch.cuda.is_available() else '';"
                               "print('|'.join([torch.__version__, torch.version.cuda or '', cap,"
                               "','.join(torch.cuda.get_arch_list())]))"])
        if completed.returncode != 0:
            return CheckResult("torch-arch", "warn",
                               f"torch probe failed: {completed.stderr.strip()[:120]}")
        version, cuda_version, cap, arch_list = completed.stdout.strip().split("|")
    except (OSError, ValueError) as exc:
        return CheckResult("torch-arch", "warn", f"torch probe errored: {type(exc).__name__}: {exc}")
    if not cap:
        return CheckResult("torch-arch", "warn", "torch reports no CUDA device; cannot verify arch kernels")
    needed = f"sm_{cap}"
    if needed in arch_list:
        return CheckResult("torch-arch", "ok", f"torch {version} cu{cuda_version} has {needed} kernels")
    return CheckResult("torch-arch", "fail",
                       f"torch {version} cu{cuda_version} lacks {needed} kernels (has: {arch_list[:60]})",
                       "rebuild extensions with FERMI3D_CUDA_ARCH matching this GPU, "
                       "or reinstall a matching torch wheel")


def _check_natten(root: Path, run: CommandRunner) -> CheckResult:
    python = root / ".venv-pixal3d" / "bin" / "python"
    if not python.exists():
        return CheckResult("natten", "warn", "venv absent; skipped")
    try:
        completed = _run(run, [str(python), "-c", "import natten"])
    except OSError as exc:
        return CheckResult("natten", "warn", f"probe errored: {exc}")
    if completed.returncode == 0:
        return CheckResult("natten", "ok", "natten importable — NAF upsampling available")
    return CheckResult("natten", "warn",
                       "natten absent — NAF upsampling OFF (slightly softer high-res detail; "
                       "expected on sm_120 where natten cannot build)")


#: The checks whose failure makes a conversion IMPOSSIBLE, in fix order. All three
#: are pure filesystem probes — no subprocess — so the submit gate can call this
#: on every request without paying for nvidia-smi or a torch import.
BLOCKING_CHECKS: tuple[Callable[[Path, CommandRunner], CheckResult], ...] = (
    _check_venv,
    _check_vendor_sources,
    _check_weights,
)


def blocking_gaps(repo_root: Path | str) -> list[str]:
    """Names of the environment pieces a conversion cannot run without.

    An empty list means the stack is installed. The submit gate uses this so a
    fresh clone is told "environment not ready: venv, vendor, weights" at submit
    time, instead of queueing a job that the worker then cannot run because
    .venv-pixal3d does not exist. A probe that itself errors is NOT counted as a
    gap: only a definitive "fail" verdict blocks a job.

    Example:
        >>> blocking_gaps(".")            # doctest: +SKIP
        ['venv', 'vendor', 'weights']
    """
    root = Path(repo_root).resolve()
    gaps: list[str] = []
    for check in BLOCKING_CHECKS:
        try:
            result = check(root, _default_runner)
        except Exception:  # noqa: BLE001 — a broken probe must not block every submit
            continue
        if result.level == "fail":
            gaps.append(result.name)
    return gaps


def main(argv: list[str] | None = None) -> int:
    """Run the doctor from a shell and exit non-zero if anything failed.

    This is the answer to "I cloned the repo, what do I do?": it reports the
    whole environment in a few seconds WITHOUT the 23 GB of weights, a CUDA
    toolkit, or a GPU, so you can see exactly what is missing before committing
    to setup_pixal3d.sh.

    Example:
        >>> raise SystemExit(main([]))    # doctest: +SKIP
    """
    parser = argparse.ArgumentParser(
        prog="python -m fermi3d.webapp.doctor",
        description="Report whether this checkout can run a conversion, and how to fix it.",
    )
    parser.add_argument("--repo-root", type=Path, default=None,
                        help="defaults to the repository this package is installed from")
    args = parser.parse_args(argv)

    root = args.repo_root or default_repo_root()
    print(f"fermi3d environment check: {root}", flush=True)
    failures = 0
    for check in run_doctor(root):
        marker = {"ok": "OK  ", "warn": "WARN", "fail": "FAIL"}[check.level]
        print(f"  [{marker}] {check.name}: {check.message}", flush=True)
        if check.fix:
            print(f"         fix: {check.fix}", flush=True)
        failures += check.level == "fail"

    gaps = blocking_gaps(root)
    print(flush=True)
    if not gaps:
        print("Environment ready — jobs will run.", flush=True)
    else:
        print(f"NOT ready to convert. Missing: {', '.join(gaps)}", flush=True)
        print("  ./setup_pixal3d.sh   installs all of it (~23 GB, ~15 min, needs CUDA 13.x)",
              flush=True)
    return 1 if failures else 0


def default_repo_root() -> Path:
    """The repository root inferred from where this package lives.

    ``src/fermi3d/webapp/doctor.py`` -> parents[3] is the checkout. Deriving it
    rather than using the cwd means state and fixes resolve to the same tree no
    matter which directory the command was run from.
    """
    return Path(__file__).resolve().parents[3]


if __name__ == "__main__":
    raise SystemExit(main())
