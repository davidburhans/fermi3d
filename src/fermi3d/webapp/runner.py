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
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class RunResult:
    """Outcome of one inference invocation."""

    ok: bool
    output: Path | None
    log_tail: str
    elapsed_seconds: float
    exit_code: int


class InferenceRunner(Protocol):
    """Driven port: turn staged photos into one GLB."""

    def run_single(self, *, photo: Path, output: Path, low_vram: bool) -> RunResult: ...

    def run_fusion(self, *, views_dir: Path, output: Path, low_vram: bool) -> RunResult: ...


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

    def run_single(self, *, photo: Path, output: Path, low_vram: bool) -> RunResult:
        command = [
            self._python, str(self._infer),
            "--image", str(photo),
            "--output", str(output),
            "--model_path", self._model,
        ]
        if low_vram:
            command.append("--low_vram")
        return self._execute(command, output)

    def run_fusion(self, *, views_dir: Path, output: Path, low_vram: bool) -> RunResult:
        command = [
            self._python, str(self._infer_mv),
            "--views_dir", str(views_dir),
            "--output", str(output),
            "--model_path", self._model,
        ]
        if low_vram:
            command.append("--low_vram")
        return self._execute(command, output)

    def _env(self) -> dict[str, str]:
        """Environment mirroring run_pixal3d.sh: vendor paths, sdpa, alloc conf."""
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(
            [str(self._root / "vendor" / "TRELLIS.2"), str(self._root / "vendor" / "Pixal3D")]
            + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
        )
        env.setdefault("CUDA_HOME", "/opt/cuda")
        env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
        # flash_attn cannot be built for sm_120 here; prefer it only if importable.
        if "ATTN_BACKEND" not in env:
            try:
                subprocess.run(
                    [self._python, "-c", "import flash_attn"],
                    capture_output=True, timeout=60, check=True,
                )
                env["ATTN_BACKEND"] = "flash_attn"
            except Exception:  # noqa: BLE001 — any failure means "use sdpa"
                env["ATTN_BACKEND"] = "sdpa"
        return env

    def _execute(self, command: list[str], output: Path) -> RunResult:
        """Run one inference command, capturing the log tail for the UI."""
        output.parent.mkdir(parents=True, exist_ok=True)
        start = time.time()
        try:
            completed = subprocess.run(
                command, capture_output=True, text=True,
                timeout=self._timeout, env=self._env(), cwd=str(self._root),
            )
        except subprocess.TimeoutExpired as exc:
            return RunResult(False, None, f"timed out after {self._timeout}s", time.time() - start, -1)
        except OSError as exc:
            return RunResult(False, None, f"could not start inference: {exc}", time.time() - start, -1)
        elapsed = time.time() - start
        log = (completed.stdout or "") + (completed.stderr or "")
        ok = completed.returncode == 0 and output.exists() and output.stat().st_size > 0
        tail = "\n".join(log.splitlines()[-40:])
        return RunResult(ok, output if ok else None, tail, elapsed, completed.returncode)