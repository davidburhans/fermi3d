"""Job store: journal-first writes with a corrupt-proof JSON projection.

Ordering rule (from the 2026-11-06 review-tool incident): the journal is appended
and fsynced BEFORE the projection is touched, so the journal is the recovery
source of truth and the projection is a disposable cache. Three more rules live
here:

- Readers never crash on bad state: a corrupt projection is archived to
  ``jobs.json.corrupt-<ts>`` and rebuilt from the journal. One bad file must not
  cascade into "every subsequent save fails".
- Unique temp file per writer (``.<pid>.<thread>.tmp``), then atomic replace.
  A shared tmp path under a threaded server interleaves buffered writes.
- All read-merge-write sequences hold one lock, so the projection and the
  journal can never disagree about ordering.

Example:
    >>> store = JobStore(data_dir=tmp_path)                    # doctest: +SKIP
    >>> job = store.submit(kind="single", photos=("tok",), low_vram=True)
"""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
from pathlib import Path
from typing import Any

from .jobs import Job, JobStatus, job_from_dict, job_to_dict, new_job
from .journal import JobJournal


class JobStore:
    """Durable job registry backed by a journal + JSON projection."""

    def __init__(self, data_dir: Path | str) -> None:
        self._dir = Path(data_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._projection_path = self._dir / "jobs.json"
        self._journal = JobJournal(self._dir / "journal.jsonl")
        self._lock = threading.RLock()
        self._jobs: dict[str, Job] = {}
        self._load()

    # -- public API ---------------------------------------------------------

    def submit(self, *, kind: str, photos: tuple[str, ...], low_vram: bool,
               client_id: str = "") -> tuple[Job, bool]:
        """Record a new job (UPLOADED); return (job, created).

        ``created`` is False when a job with the same client_id already exists and
        is returned unchanged, which makes the browser's retry/repush safe: a
        duplicated submit after a lost response never creates a duplicate job and
        never re-runs transitions on the existing one.
        """
        with self._lock:
            if client_id:
                existing = next(
                    (job for job in self._jobs.values() if job.client_id == client_id),
                    None,
                )
                if existing is not None:
                    return existing, False
            job = new_job(kind=kind, photos=photos, low_vram=low_vram, client_id=client_id)
            self._journal.append({"event": "job.created", "job": job_to_dict(job)})
            self._jobs[job.id] = job
            self._write_projection()
            return job, True

    def transition(self, job_id: str, status: JobStatus, **changes: object) -> Job:
        """Move a job to ``status`` (journal first), applying field changes.

        Raises KeyError when the job is unknown and ValueError on an illegal
        transition; both are programming errors and must be loud.
        """
        with self._lock:
            current = self._jobs.get(job_id)
            if current is None:
                raise KeyError(f"unknown job {job_id!r}; known ids: {sorted(self._jobs)}")
            from .jobs import advanced

            updated = advanced(current, status, **changes)
            self._journal.append(
                {"event": f"job.{status.value}", "id": job_id, "job": job_to_dict(updated)}
            )
            self._jobs[job_id] = updated
            self._write_projection()
            return updated

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def delete(self, job_id: str) -> None:
        """Remove a job: journal tombstone FIRST, then the projection.

        Same ordering rule as every mutation — the journal is the recovery
        source of truth. Replay honours ``job.deleted`` tombstones, so a
        restart cannot resurrect a deleted job.
        """
        with self._lock:
            if job_id not in self._jobs:
                raise KeyError(f"unknown job {job_id!r}")
            self._journal.append({"event": "job.deleted", "id": job_id})
            del self._jobs[job_id]
            self._write_projection()

    def all_jobs(self) -> list[Job]:
        """All jobs, newest first."""
        with self._lock:
            return sorted(self._jobs.values(), key=lambda j: j.created, reverse=True)
    def queued_jobs(self) -> list[Job]:
        with self._lock:
            return [j for j in self._jobs.values() if j.status is JobStatus.QUEUED]

    def close(self) -> None:
        self._journal.close()

    # -- persistence ----------------------------------------------------------

    def _write_projection(self) -> None:
        """Atomically rewrite the projection. Caller holds the lock.

        Unique temp name per writer: ``.<pid>.<thread-id>.tmp``. A fixed tmp path
        under a threaded server lets two writers interleave partial buffers and
        silently corrupt the file — the original sin of the 2026-11-06 incident.
        """
        payload = {"version": 1, "jobs": [job_to_dict(j) for j in self._jobs.values()]}
        tmp = self._dir / f".jobs.{os.getpid()}.{threading.get_ident()}.tmp"
        data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        with open(tmp, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, self._projection_path)

    def _load(self) -> None:
        """Rebuild state: projection if sane, healed by journal replay.

        Two failure modes are covered:

        - Corrupt projection: archived (never deleted) and rebuilt from the journal.
        - Stale projection: a crash between journal-append and projection-write
          leaves events only in the journal. Replaying the journal over the
          projection and keeping the newer ``updated`` per job heals it, because
          the journal is the recovery source of truth.
        """
        jobs: dict[str, Job] = {}
        if self._projection_path.exists():
            try:
                jobs = self._parse_projection(self._projection_path.read_text())
            except (json.JSONDecodeError, KeyError, ValueError, TypeError):
                jobs = {}
                self._archive_corrupt_projection()
        for event in self._journal.replay():
            if event.get("event") == "job.deleted":
                # Tombstone: the job existed in earlier events but was deleted.
                # Events are chronological, so popping here is order-safe.
                jobs.pop(str(event.get("id", "")), None)
                continue
            record = event.get("job")
            if not isinstance(record, dict):
                continue
            try:
                job = job_from_dict(record)
            except (KeyError, ValueError, TypeError):
                continue  # malformed event; skip rather than die
            current = jobs.get(job.id)
            if current is None or job.updated >= current.updated:
                jobs[job.id] = job
        self._jobs = jobs
        # Rewrite only when the journal held something the projection lacked.
        if self._projection_path.exists() or jobs:
            self._write_projection()

    def _parse_projection(self, text: str) -> dict[str, Job]:
        payload = json.loads(text)
        if payload.get("version") != 1:
            raise ValueError(f"projection version {payload.get('version')!r}; expected 1")
        jobs = [job_from_dict(record) for record in payload["jobs"]]
        return {job.id: job for job in jobs}

    def _archive_corrupt_projection(self) -> None:
        stamp = time.strftime("%Y%m%d-%H%M%S")
        archive = self._dir / f"jobs.json.corrupt-{stamp}"
        shutil.move(str(self._projection_path), str(archive))