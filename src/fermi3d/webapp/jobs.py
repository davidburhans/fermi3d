"""Domain model for webapp conversion jobs.

Pure domain: no I/O, no HTTP, no torch. A Job is an immutable record; every state
change produces a new Job via :func:`advanced`, and :data:`ALLOWED_TRANSITIONS` is
the single place that decides what is legal. Keeping the machine here means the
store, the worker and the HTTP layer all agree without importing each other.

Example:
    >>> job = new_job(kind="single", photos=("tok1",), low_vram=True)
    >>> advanced(job, JobStatus.QUEUED).status is JobStatus.QUEUED
    True
"""

from __future__ import annotations

import enum
import time
import uuid
from dataclasses import dataclass, replace


class JobStatus(str, enum.Enum):  # noqa: UP042 — str-Enum, not StrEnum: see the docstring below
    """Lifecycle of one conversion request.

    ``str`` subclass so JSON serialization is the bare value ("queued"), which
    keeps the journal, the projection and the API all speaking one vocabulary.
    """

    UPLOADED = "uploaded"    #: photos staged, no conversion asked for yet
    QUEUED = "queued"        #: accepted, waiting for the GPU
    RUNNING = "running"      #: inference subprocess in flight
    DONE = "done"            #: GLB written and published
    FAILED = "failed"        #: inference ran and failed; retryable
    REJECTED = "rejected"    #: not enough free VRAM at submit/run time; retryable


#: Legal transitions, and nothing else. UPLOADED->REJECTED is the submit-time gate
#: firing; QUEUED->REJECTED covers "VRAM freed up between submit and run";
#: FAILED/REJECTED->QUEUED is the user-initiated retry.
ALLOWED_TRANSITIONS: dict[JobStatus, frozenset[JobStatus]] = {
    JobStatus.UPLOADED: frozenset({JobStatus.QUEUED, JobStatus.REJECTED}),
    JobStatus.QUEUED: frozenset({JobStatus.RUNNING, JobStatus.REJECTED}),
    # RUNNING is terminal by design. An OOM fails loudly rather than being
    # re-queued: the automatic retry that used to live here (RUNNING -> QUEUED)
    # silently downgraded the output to the 1024 cascade without telling the user
    # they were no longer getting standard mode.
    JobStatus.RUNNING: frozenset({JobStatus.DONE, JobStatus.FAILED, JobStatus.REJECTED}),
    JobStatus.DONE: frozenset(),
    JobStatus.FAILED: frozenset({JobStatus.QUEUED}),
    JobStatus.REJECTED: frozenset({JobStatus.QUEUED}),
}

#: Kinds of conversion. "single" runs inference.py per photo; "fusion" runs
#: inference_mv.py once over all photos as posed views of one object.
KIND_SINGLE = "single"
KIND_FUSION = "fusion"


@dataclass(frozen=True)
class Job:
    """One conversion request: N staged photos -> one GLB."""

    id: str
    kind: str
    photos: tuple[str, ...]  #: staged upload tokens, in view order
    low_vram: bool
    status: JobStatus
    created: float
    updated: float
    client_id: str = ""      #: caller-supplied, makes submit idempotent (repush)
    error: str = ""
    model: str | None = None  #: file name under models/ once DONE
    #: Free VRAM in MiB at the moment the run started. Recorded because an OOM
    #: names this process's usage but never what ELSE was on the card, so without
    #: it a later failure cannot be told apart from "something else was running".
    vram_free_mib: int | None = None
    #: The resolution the run actually sampled at. The request asks for
    #: CASCADE_RESOLUTION, but the token-budget loop can step it down by 128 at a
    #: time, so the two are not the same number and only this one describes the
    #: output's detail. None when the run never reached sampling.
    cascade_resolution: int | None = None


def new_job(
    *,
    kind: str,
    photos: tuple[str, ...],
    low_vram: bool,
    client_id: str = "",
    job_id: str | None = None,
) -> Job:
    """Create a job in UPLOADED state. ``job_id`` exists for journal replay."""
    now = time.time()
    return Job(
        id=job_id or uuid.uuid4().hex[:12],
        kind=kind,
        photos=tuple(photos),
        low_vram=low_vram,
        status=JobStatus.UPLOADED,
        created=now,
        updated=now,
        client_id=client_id,
    )


def advanced(job: Job, status: JobStatus, **changes: object) -> Job:
    """Return ``job`` in ``status``, refusing illegal transitions.

    Raises ValueError with the offending pair when the transition is not legal,
    because a bad transition here is a programming error, not user error.

    Example:
        >>> advanced(new_job(kind="single", photos=("a",), low_vram=True),
        ...          JobStatus.QUEUED).status.value
        'queued'
    """
    if status not in ALLOWED_TRANSITIONS[job.status]:
        raise ValueError(
            f"illegal transition {job.status.value!r} -> {status.value!r} for job {job.id!r}; "
            f"allowed from {job.status.value!r}: "
            f"{sorted(s.value for s in ALLOWED_TRANSITIONS[job.status])}"
        )
    return replace(job, status=status, updated=time.time(), **changes)  # type: ignore[arg-type]


def job_to_dict(job: Job) -> dict[str, object]:
    """Serialize for the journal and the projection (status as its string value)."""
    return {
        "id": job.id,
        "kind": job.kind,
        "photos": list(job.photos),
        "low_vram": job.low_vram,
        "status": job.status.value,
        "created": job.created,
        "updated": job.updated,
        "client_id": job.client_id,
        "error": job.error,
        "model": job.model,
        "vram_free_mib": job.vram_free_mib,
        "cascade_resolution": job.cascade_resolution,
    }


def _optional_int(record: dict[str, object], key: str) -> int | None:
    """Read an optional integer field, tolerating both absent and null.

    vram_free_mib postdates journals already on disk, so its absence is normal and
    must not raise: a KeyError here would make the store archive a good projection.
    """
    value = record.get(key)
    if value is None:
        return None
    if not isinstance(value, int):
        raise ValueError(
            f"job record '{key}' must be an int or null; got "
            f"{type(value).__name__} = {value!r}"
        )
    return value


def job_from_dict(record: dict[str, object]) -> Job:
    """Inverse of :func:`job_to_dict`; raises KeyError on a malformed record.

    ``photos`` is validated rather than cast: a journal line edited by hand into
    a non-list would otherwise raise a bare TypeError deep inside tuple().
    """
    raw_photos = record["photos"]
    if not isinstance(raw_photos, list):
        raise ValueError(
            f"job record 'photos' must be a list of tokens; got "
            f"{type(raw_photos).__name__} = {raw_photos!r}"
        )
    return Job(
        id=str(record["id"]),
        kind=str(record["kind"]),
        photos=tuple(str(p) for p in raw_photos),
        low_vram=bool(record["low_vram"]),
        status=JobStatus(str(record["status"])),
        created=float(record["created"]),  # type: ignore[arg-type]
        updated=float(record["updated"]),  # type: ignore[arg-type]
        client_id=str(record.get("client_id", "")),
        error=str(record.get("error", "")),
        model=record.get("model"),  # type: ignore[arg-type]
        # Optional: journals written before it existed must still load.
        vram_free_mib=_optional_int(record, "vram_free_mib"),
        cascade_resolution=_optional_int(record, "cascade_resolution"),
    )
