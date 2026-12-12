"""Orchestration: upload staging, submit gate, serial GPU worker, post-processing.

Rules encoded here (and why):

- **Submit is gated, work is serial.** Both Pixal3D modes need the card to
  themselves, so at most one job runs at a time; a submit that cannot fit is
  accepted as a REJECTED job with a message naming the numbers (the user's
  choice: reject-with-clear-message, never queue-and-pray).
- **Journal before mutate.** Every state change goes through JobStore, which
  appends to the fsynced journal before rewriting the projection.
- **Readers never crash.** A job left RUNNING by a server restart is healed to
  FAILED on startup ("server restarted mid-run") so the user can retry instead
  of waiting on a worker that no longer exists.
- **Fusion needs poses users don't have.** Multi-view photos are placed on a
  synthetic orbit (see :mod:`fermi3d.webapp.multiview`); the UI says so.

Example:
    >>> service = ConversionService(data_dir=Path("data"), ...)   # doctest: +SKIP
    >>> job = service.submit(tokens=("tok",), mode="batch", low_vram=True)
"""

from __future__ import annotations

import contextlib
import io
import re
import shutil
import threading
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from .gpu import GpuVramProbe, VramGate
from .jobs import KIND_FUSION, KIND_SINGLE, Job, JobStatus
from .multiview import write_transforms
from .runner import RETRY_RESOLUTION, InferenceRunner, RunResult
from .store import JobStore

#: Uploads larger than this are refused before touching disk. Phone photos are
#: 3-8 MB; 40 MB leaves room for RAW-adjacent JPEGs without filling the disk.
MAX_UPLOAD_BYTES = 40 * 1024 * 1024

#: A staged upload's token is always ``uuid4().hex[:16]``.
_TOKEN_PATTERN = re.compile(r"[0-9a-f]{16}")


def _validate_upload_token(token: str) -> None:
    """Refuse anything that is not a well-formed upload token.

    This matters because :meth:`ConversionService.upload_path` interpolates the
    token into a **glob pattern**, not a literal filename. Unvalidated, ``"*"``
    matches every staged photo — a job could then be bound to a photo it was
    never given, nondeterministically — and a token containing ``/`` or ``..``
    can climb out of uploads/. Reproduced 2026-12-11.
    """
    if not _TOKEN_PATTERN.fullmatch(token):
        raise ValueError(
            f"upload token {token!r} is not a 16-character lowercase hex id; "
            "expected the uuid4().hex[:16] value returned by POST /api/upload"
        )

_ALLOWED_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


@dataclass(frozen=True)
class ServiceConfig:
    """Where everything lives. Injected so tests use tmp dirs."""

    data_dir: Path
    models_dir: Path
    repo_root: Path

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"


class ConversionService:
    """Thread-safe facade: uploads in, jobs queued, GLBs out."""

    def __init__(
        self,
        config: ServiceConfig,
        store: JobStore,
        probe: GpuVramProbe,
        runner: InferenceRunner,
        gate: VramGate | None = None,
        readiness: Callable[[], list[str]] | None = None,
    ) -> None:
        self._config = config
        self._store = store
        self._probe = probe
        self._runner = runner
        self._gate = gate or VramGate()
        # Driven port: names the environment pieces a conversion cannot run
        # without. None means "assume installed" (what the CPU tests use).
        self._readiness = readiness
        self._worker: threading.Thread | None = None
        self._stop = threading.Event()
        for directory in (config.uploads_dir, config.models_dir):
            directory.mkdir(parents=True, exist_ok=True)

    def _gate_result(self, low_vram: bool, free_mib: int | None = None) -> tuple[bool, str]:
        """(fits, reason) for one job: environment first, then free VRAM.

        ``free_mib`` may be passed when the caller has already probed, so a run
        records the same reading the gate judged instead of paying for a second
        nvidia-smi.

        The environment check comes first on purpose. A fresh clone used to pass
        the VRAM gate, queue, and only then fail in the worker because
        .venv-pixal3d did not exist — a several-second round trip to learn
        something a filesystem stat already knew.
        """
        gaps = self._readiness() if self._readiness else []
        if gaps:
            return False, (
                f"environment not ready: missing {', '.join(gaps)}. "
                "Run ./setup_pixal3d.sh (installs all of it; ~23 GB, ~15 min)."
            )
        if free_mib is None:
            return self._gate.check(self._probe, low_vram)
        needed = self._gate.needed_mib(low_vram)
        if free_mib < needed:
            return False, (
                f"not enough free VRAM: {free_mib} MiB free, ~{needed // 1000} GB needed "
                f"({'low-VRAM' if low_vram else 'standard'} mode). "
                "Check what holds the GPU: nvidia-smi --query-compute-apps=pid,used_memory "
                "--format=csv"
            )
        return True, f"{free_mib} MiB free, ~{needed // 1000} GB needed: OK"

    def _free_mib(self) -> int | None:
        """Free VRAM in MiB, or None when the card cannot be queried.

        A probe failure is not fatal here: the gate reports it properly. This only
        records what the card looked like, and "unknown" is an honest answer.
        """
        try:
            return self._probe.free_mib()
        except Exception:  # noqa: BLE001 — a failed probe must not lose the run
            return None

    # -- uploads -------------------------------------------------------------

    def stage_upload(self, filename: str, payload: bytes) -> str:
        """Validate and store one upload; return its token.

        Validation order matters: size before disk, decode before token. A file
        that is not an image never becomes a job input.
        """
        if len(payload) > MAX_UPLOAD_BYTES:
            raise ValueError(
                f"upload {filename!r} is {len(payload)} bytes; limit is {MAX_UPLOAD_BYTES}"
            )
        suffix = Path(filename).suffix.lower()
        if suffix not in _ALLOWED_SUFFIXES:
            raise ValueError(
                f"upload {filename!r} has suffix {suffix!r}; "
                f"expected one of {sorted(_ALLOWED_SUFFIXES)}"
            )
        try:
            with Image.open(io.BytesIO(payload)) as image:
                image.verify()
        except (UnidentifiedImageError, OSError) as exc:
            raise ValueError(f"upload {filename!r} is not a readable image: {exc}") from exc
        token = uuid.uuid4().hex[:16]
        target = self._config.uploads_dir / f"{token}{suffix}"
        target.write_bytes(payload)
        return token

    def upload_path(self, token: str) -> Path:
        _validate_upload_token(token)
        matches = list(self._config.uploads_dir.glob(f"{token}.*"))
        if not matches:
            raise KeyError(f"no staged upload for token {token!r}")
        return matches[0]

    # -- submit ----------------------------------------------------------------

    def submit(self, *, tokens: tuple[str, ...], mode: str, low_vram: bool,
               client_id: str = "") -> list[Job]:
        """Accept an upload batch: batch mode -> one job per photo, else one fusion job.

        Each photo's token must already be staged. The VRAM gate runs at submit:
        a job that cannot fit is created directly in REJECTED with the reason, so
        the user sees exactly what is missing and can retry later.
        """
        if mode not in ("batch", "fusion"):
            raise ValueError(f"mode {mode!r}; expected 'batch' or 'fusion'")
        if not tokens:
            raise ValueError("submit requires at least one photo token")
        for token in tokens:
            self.upload_path(token)  # KeyError if unknown

        if mode == "fusion" and len(tokens) < 2:
            raise ValueError(
                f"fusion needs at least 2 photos (got {len(tokens)}); "
                "use batch mode for a single photo"
            )

        gate_ok, gate_reason = self._gate_result(low_vram)
        jobs: list[Job] = []
        if mode == "batch":
            # Idempotency is per JOB, not per submit: without the index suffix every
            # photo in one batch shares a client_id and all but the first dedupe away.
            for index, token in enumerate(tokens):
                per_photo_id = f"{client_id}:{index}" if client_id else ""
                jobs.append(self._create_job(
                    KIND_SINGLE, (token,), low_vram, per_photo_id, gate_ok, gate_reason))
        else:
            jobs.append(self._create_job(KIND_FUSION, tokens, low_vram, client_id, gate_ok, gate_reason))
        return jobs

    def _create_job(self, kind: str, photos: tuple[str, ...], low_vram: bool,
                    client_id: str, gate_ok: bool, gate_reason: str) -> Job:
        job, created = self._store.submit(
            kind=kind, photos=photos, low_vram=low_vram, client_id=client_id
        )
        if not created:
            # Idempotent merge (repush/retry after a lost response): the job
            # exists and its state already reflects an earlier decision.
            return job
        if gate_ok:
            return self._store.transition(job.id, JobStatus.QUEUED)
        return self._reject(job, gate_reason)

    def _reject(self, job: Job, reason: str) -> Job:
        """Record a submit-time rejection (UPLOADED -> REJECTED, error carries why)."""
        return self._store.transition(job.id, JobStatus.REJECTED, error=reason)

    def get_job(self, job_id: str) -> Job | None:
        """One job by id, or None."""
        return self._store.get(job_id)

    def all_jobs(self) -> list[Job]:
        """All jobs, newest first."""
        return self._store.all_jobs()

    def retry(self, job_id: str) -> Job:
        """Re-queue a FAILED or REJECTED job, re-running the VRAM gate."""
        job = self._store.get(job_id)
        if job is None:
            raise KeyError(f"unknown job {job_id!r}")
        if job.status not in (JobStatus.FAILED, JobStatus.REJECTED):
            raise ValueError(f"job {job_id!r} is {job.status.value}; only failed/rejected can retry")
        gate_ok, gate_reason = self._gate_result(job.low_vram)
        queued = self._store.transition(job.id, JobStatus.QUEUED, error="")
        if not gate_ok:
            return self._store.transition(queued.id, JobStatus.REJECTED, error=gate_reason)
        return queued

    def delete(self, job_id: str) -> None:
        """Delete a finished/queued job and its files.

        RUNNING jobs are refused: the inference subprocess is a child of this
        process and deleting its record mid-run would orphan both the process
        and its output. QUEUED is safe — the worker skips jobs that vanish
        between the queue read and the run (see _run_one's KeyError guard).

        Uploads are only unlinked when no other job references the token;
        a repush or a batch resubmit can share tokens between jobs.
        """
        job = self._store.get(job_id)
        if job is None:
            raise KeyError(f"unknown job {job_id!r}")
        if job.status is JobStatus.RUNNING:
            raise ValueError(
                f"job {job_id!r} is running; wait for it to finish before deleting"
            )
        self._store.delete(job_id)
        self._remove_job_files(job)

    def _remove_job_files(self, job: Job) -> None:
        """Best-effort cleanup of the job's GLB(s) and unreferenced uploads.

        Deletion of the record already succeeded and is journaled; a file that
        resists removal (permissions, already gone) must not fail the request —
        the user asked to forget the job, and the journal remembers that.
        """
        for name in (f"{job.id}.glb", job.model):
            if not name:
                continue
            with contextlib.suppress(OSError):
                (self._config.models_dir / name).unlink(missing_ok=True)
        referenced = {
            token for other in self._store.all_jobs() for token in other.photos
        }
        for token in job.photos:
            if token in referenced:
                continue
            # Best-effort cleanup must never glob an unvalidated token: a job
            # journaled before token validation existed could carry "*" here.
            try:
                _validate_upload_token(token)
            except ValueError:
                continue
            try:
                for staged in self._config.uploads_dir.glob(f"{token}.*"):
                    staged.unlink()
            except OSError:
                pass

    # -- worker ------------------------------------------------------------------

    def heal_interrupted(self) -> int:
        """Mark jobs left RUNNING by a previous server process as FAILED.

        Returns how many were healed. Called once at startup: a RUNNING job with
        no live worker would otherwise sit forever.
        """
        healed = 0
        for job in self._store.all_jobs():
            if job.status is JobStatus.RUNNING:
                self._store.transition(
                    job.id, JobStatus.FAILED,
                    error="server restarted mid-run; retry to re-queue",
                )
                healed += 1
        return healed

    def start_worker(self, poll_seconds: float = 2.0) -> None:
        """Start the serial worker thread. Idempotent."""
        if self._worker is not None and self._worker.is_alive():
            return
        self._stop.clear()

        def loop() -> None:
            while not self._stop.is_set():
                job = next(iter(self._store.queued_jobs()), None)
                if job is None:
                    self._stop.wait(poll_seconds)
                    continue
                self._run_one(job)

        self._worker = threading.Thread(target=loop, name="fermi3d-worker", daemon=True)
        self._worker.start()

    def stop_worker(self, timeout_seconds: float = 5.0) -> None:
        self._stop.set()
        if self._worker is not None:
            self._worker.join(timeout=timeout_seconds)
            self._worker = None

    def _run_one(self, job: Job) -> None:
        """Re-check the gate, run the job, post-process. Never raises.

        A job deleted between the queue read and here raises KeyError from the
        first transition; that is an expected race, not a failure, so it is
        swallowed and the worker moves on.
        """
        try:
            free_mib = self._free_mib()
            gate_ok, gate_reason = self._gate_result(job.low_vram, free_mib)
            if not gate_ok:
                self._store.transition(job.id, JobStatus.REJECTED, error=gate_reason)
                return
            # Record the card's free memory at the moment the run starts: an OOM
            # names this process's usage but never what else was resident.
            running = self._store.transition(job.id, JobStatus.RUNNING, vram_free_mib=free_mib)
        except KeyError:
            return
        try:
            result = (self._run_single(running) if running.kind == KIND_SINGLE
                      else self._run_fusion(running))
        except Exception as exc:  # noqa: BLE001 — a worker must survive any job
            self._store.transition(
                running.id, JobStatus.FAILED,
                error=f"internal error: {type(exc).__name__}: {exc}",
            )
            return
        if result.ok and result.output is not None:
            model_name = self._postprocess(running, result.output)
            self._store.transition(running.id, JobStatus.DONE, model=model_name, error="")
        elif self._should_retry_smaller(running, result):
            return
        else:
            self._store.transition(
                running.id, JobStatus.FAILED,
                error=f"exit {result.exit_code} after {result.elapsed_seconds:.0f}s\n{result.log_tail}",
            )

    def _should_retry_smaller(self, job: Job, result: RunResult) -> bool:
        """Re-queue an OOMed run at a smaller cascade; True if that is what happened.

        The VRAM gate admits a run against ONE measured peak, but sparse-3D memory
        scales with the input's active-voxel count, not its pixel count — so a run
        the gate cleared can still OOM. Observed 2026-12-11: a job needed ~29,860
        MiB against a 27,000 MiB threshold and died in the sparse-structure decoder.

        Retries exactly once. ``Job.resolution`` is only ever lowered, from None to
        RETRY_RESOLUTION, so a second OOM fails instead of looping. The retry is
        not guaranteed to fit: this buys a second attempt at half the cascade,
        rather than promising a smaller model.
        """
        # result.oom comes from the full log, not the tail: the tail is a window.
        if job.resolution is not None or not result.oom:
            return False
        self._store.transition(
            job.id, JobStatus.QUEUED, resolution=RETRY_RESOLUTION,
            error=(f"ran out of GPU memory at Pixal3D's default cascade "
                   f"({self._free_mib()} MiB free when the run started); "
                   f"retrying once at --resolution {RETRY_RESOLUTION}. "
                   f"If it fails again, tick Low-VRAM mode."),
        )
        return True

    def _run_single(self, job: Job) -> RunResult:
        photo = self.upload_path(job.photos[0])
        output = self._config.models_dir / f"{job.id}.glb"
        return self._runner.run_single(photo=photo, output=output, low_vram=job.low_vram,
                                       resolution=job.resolution)

    def _run_fusion(self, job: Job) -> RunResult:
        views_dir = self._config.data_dir / "views" / job.id
        names: list[str] = []
        for index, token in enumerate(job.photos):
            source = self.upload_path(token)
            name = f"view{index:02d}{source.suffix}"
            shutil.copy2(source, views_dir / name)
            names.append(name)
        write_transforms(views_dir, names)
        output = self._config.models_dir / f"{job.id}.glb"
        return self._runner.run_fusion(views_dir=views_dir, output=output, low_vram=job.low_vram,
                                       resolution=job.resolution)

    def _postprocess(self, job: Job, glb: Path) -> str:
        """Rewrite textures to core formats so any viewer can open the result.

        Pixal3D emits WebP textures behind a REQUIRED extension that most viewers
        reject; retexture is cheap (~0.5 s) and runs in-process here. The raw GLB
        is kept alongside for tools that do support the extension.
        """
        from ..retexture import retexture_to_core_formats

        core_name = f"{job.id}_core.glb"
        try:
            retexture_to_core_formats(glb, self._config.models_dir / core_name)
        except Exception:  # noqa: BLE001 — a failed rewrite must not lose the model
            return glb.name
        return core_name
