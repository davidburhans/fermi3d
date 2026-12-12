"""Pure HTTP request dispatch for the webapp API.

Kept free of sockets and handler classes so every route is testable with a dict
in and a dict out. The stdlib handler in :mod:`serve` is a thin shell over this.

Routes:
    POST /api/upload        multipart-less: raw body, filename in X-Filename header
    POST /api/jobs          {tokens, mode, low_vram, client_id} -> jobs
    GET  /api/jobs          all jobs, newest first
    GET  /api/job/<id>      one job
    POST /api/job/<id>/retry
    POST /api/job/<id>/delete
    POST /api/repush        {jobs: [{client_id, tokens, mode, low_vram}]} bulk re-push

The repush endpoint exists because the browser tab's memory is the recovery
source when anything breaks: the client keeps every submit it made (with a
stable client_id) and can push the whole set in one POST; submits are idempotent
per client_id, so a repush merges instead of duplicating.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from http import HTTPStatus
from typing import Any

from .doctor import CheckResult
from .jobs import Job
from .service import ConversionService


@dataclass
class ApiResult:
    """One HTTP answer: status, JSON body, and optional extra headers."""

    status: int
    body: dict[str, Any] = field(default_factory=dict)
    headers: dict[str, str] = field(default_factory=dict)


def job_json(job: Job) -> dict[str, Any]:
    """Serialize a job for the API, adding elapsed seconds for RUNNING jobs."""
    import time

    return {
        "id": job.id,
        "kind": job.kind,
        "photos": list(job.photos),
        "low_vram": job.low_vram,
        "status": job.status.value,
        "created": job.created,
        "updated": job.updated,
        "elapsed": round(time.time() - job.updated, 1) if job.status.value == "running" else 0,
        "client_id": job.client_id,
        "error": job.error,
        "model": job.model,
        # Diagnostic: free VRAM at the moment the run started is what tells a
        # later OOM apart from contention with something else on the card.
        "vram_free_mib": job.vram_free_mib,
        # Diagnostic: the resolution actually sampled at, which the token-budget
        # loop can lower below what was asked for. Exposed so a quietly degraded
        # output is visible without reading the stored log.
        "cascade_resolution": job.cascade_resolution,
    }


def dispatch(method: str, path: str, service: ConversionService,
             body: bytes = b"", headers: dict[str, str] | None = None,
             context: dict[str, object] | None = None) -> ApiResult:
    """Route one request. Never raises: every failure is an ApiResult.

    ``context`` carries server-injected read-only data (currently the boot-time
    doctor results under "doctor") so pure dispatch can answer /api/health
    without importing the server.
    """
    headers = headers or {}
    try:
        return _dispatch(method, path, service, body, headers, context or {})
    except ValueError as exc:
        return ApiResult(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
    except KeyError as exc:
        return ApiResult(HTTPStatus.NOT_FOUND, {"error": str(exc)})
    except Exception as exc:  # noqa: BLE001 — the API must not 500 with a traceback
        return ApiResult(HTTPStatus.INTERNAL_SERVER_ERROR,
                         {"error": f"{type(exc).__name__}: {exc}"})


def _dispatch(method: str, path: str, service: ConversionService,
              body: bytes, headers: dict[str, str], context: dict[str, object]) -> ApiResult:
    if path == "/api/health" and method == "GET":
        raw = context.get("doctor") or []
        checks: list[CheckResult] = raw if isinstance(raw, list) else []
        return ApiResult(HTTPStatus.OK, {"checks": [c.to_dict() for c in checks]})
    if path == "/api/upload" and method == "POST":
        return _upload(service, body, headers)
    if path == "/api/jobs" and method == "POST":
        return _submit(service, body)
    if path == "/api/jobs" and method == "GET":
        return ApiResult(HTTPStatus.OK, {"jobs": [job_json(j) for j in service.all_jobs()]})
    if path == "/api/repush" and method == "POST":
        return _repush(service, body)
    if path.startswith("/api/job/") and path.endswith("/retry") and method == "POST":
        job_id = path[len("/api/job/"):-len("/retry")]
        return ApiResult(HTTPStatus.OK, job_json(service.retry(job_id)))
    if path.startswith("/api/job/") and path.endswith("/delete") and method == "POST":
        job_id = path[len("/api/job/"):-len("/delete")]
        service.delete(job_id)
        return ApiResult(HTTPStatus.OK, {"deleted": job_id})
    if path.startswith("/api/job/") and method == "GET":
        job_id = path[len("/api/job/"):]
        job = service.get_job(job_id)
        if job is None:
            raise KeyError(f"no job {job_id!r}")
        return ApiResult(HTTPStatus.OK, job_json(job))
    raise KeyError(f"no route for {method} {path}")


def _upload(service: ConversionService, body: bytes, headers: dict[str, str]) -> ApiResult:
    filename = headers.get("X-Filename", "upload.jpg")
    token = service.stage_upload(filename, body)
    return ApiResult(HTTPStatus.CREATED, {"token": token})


def _submit(service: ConversionService, body: bytes) -> ApiResult:
    payload = json.loads(body or b"{}")
    tokens = tuple(str(t) for t in payload.get("tokens", []))
    mode = str(payload.get("mode", "batch"))
    low_vram = bool(payload.get("low_vram", True))
    client_id = str(payload.get("client_id", ""))
    jobs = service.submit(tokens=tokens, mode=mode, low_vram=low_vram, client_id=client_id)
    return ApiResult(HTTPStatus.CREATED, {"jobs": [job_json(j) for j in jobs]})


def _repush(service: ConversionService, body: bytes) -> ApiResult:
    """Merge the client's whole submit history; idempotent per client_id.

    Entries without a client_id cannot be merged safely and are rejected with a
    count, because guessing which job a duplicate refers to is worse than saying
    no. Each entry's tokens must already be staged; unknown tokens fail just
    that entry, and the response reports per-entry outcomes.
    """
    payload = json.loads(body or b"{}")
    entries = payload.get("jobs", [])
    if not isinstance(entries, list):
        raise ValueError(f"repush 'jobs' must be a list; got {type(entries).__name__}")
    accepted: list[dict[str, Any]] = []
    rejected: list[dict[str, str]] = []
    for index, entry in enumerate(entries):
        try:
            client_id = str(entry.get("client_id", ""))
            if not client_id:
                raise ValueError("entry missing client_id; cannot merge idempotently")
            jobs = service.submit(
                tokens=tuple(str(t) for t in entry.get("tokens", [])),
                mode=str(entry.get("mode", "batch")),
                low_vram=bool(entry.get("low_vram", True)),
                client_id=client_id,
            )
            accepted.extend(job_json(j) for j in jobs)
        except (ValueError, KeyError) as exc:
            rejected.append({"index": str(index), "error": str(exc)})
    return ApiResult(HTTPStatus.OK, {"accepted": accepted, "rejected": rejected})
