"""Tests for the pure HTTP dispatch layer (no sockets)."""

from __future__ import annotations

from pathlib import Path

from fermi3d.webapp.http_api import dispatch
from fermi3d.webapp.jobs import JobStatus
from fermi3d.webapp.service import ConversionService
from webapp_fakes import make_service, tiny_png_bytes


def test_upload_then_submit_then_list(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    up = dispatch("POST", "/api/upload", service, tiny_png_bytes(),
                  {"X-Filename": "dog.png"})
    assert up.status == 201
    token = up.body["token"]

    sub = dispatch("POST", "/api/jobs", service,
                   __import__("json").dumps(
                       {"tokens": [token], "mode": "batch", "low_vram": True,
                        "client_id": "c1"}).encode())
    assert sub.status == 201
    assert sub.body["jobs"][0]["status"] == JobStatus.QUEUED.value

    listing = dispatch("GET", "/api/jobs", service)
    assert listing.status == 200
    assert len(listing.body["jobs"]) == 1


def test_unknown_route_is_404_not_500(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    res = dispatch("GET", "/api/nope", service)
    assert res.status == 404


def test_bad_json_body_is_400(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    res = dispatch("POST", "/api/jobs", service, b"{not json")
    assert res.status == 400


def test_retry_unknown_job_is_404(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    res = dispatch("POST", "/api/job/missing/retry", service)
    assert res.status == 404


def test_repush_merges_idempotently(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    token = service.stage_upload("p.png", tiny_png_bytes())
    import json as _json

    payload = _json.dumps({"jobs": [
        {"client_id": "c1", "tokens": [token], "mode": "batch", "low_vram": True},
        {"client_id": "c1", "tokens": [token], "mode": "batch", "low_vram": True},
    ]}).encode()
    res = dispatch("POST", "/api/repush", service, payload)
    assert res.status == 200
    # Same client_id twice -> one job accepted (the second is a no-op merge).
    assert len(service.all_jobs()) == 1
    assert len(res.body["accepted"]) == 2  # both submissions "succeed", same job


def test_repush_rejects_entries_without_client_id(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    token = service.stage_upload("p.png", tiny_png_bytes())
    import json as _json

    payload = _json.dumps({"jobs": [{"tokens": [token], "mode": "batch"}]}).encode()
    res = dispatch("POST", "/api/repush", service, payload)
    assert res.status == 200
    assert len(res.body["rejected"]) == 1
    assert "client_id" in res.body["rejected"][0]["error"]


def test_repush_reports_per_entry_failures(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    import json as _json

    payload = _json.dumps({"jobs": [{"client_id": "c1", "tokens": ["nope"]}]}).encode()
    res = dispatch("POST", "/api/repush", service, payload)
    assert len(res.body["rejected"]) == 1
    assert "nope" in res.body["rejected"][0]["error"]

def test_delete_route(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    import json as _json

    from webapp_fakes import tiny_png_bytes as png

    token = service.stage_upload("p.png", png())
    sub = dispatch("POST", "/api/jobs", service, _json.dumps(
        {"tokens": [token], "mode": "batch", "client_id": "d1"}).encode(),
        {"Content-Type": "application/json"})
    job_id = sub.body["jobs"][0]["id"]
    res = dispatch("POST", f"/api/job/{job_id}/delete", service)
    assert res.status == 200 and res.body == {"deleted": job_id}
    assert service.get_job(job_id) is None


def test_delete_running_job_is_400(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    import json as _json

    from fermi3d.webapp.jobs import JobStatus
    from webapp_fakes import tiny_png_bytes as png

    token = service.stage_upload("p.png", png())
    job = service.submit(tokens=(token,), mode="batch", low_vram=True, client_id="d2")[0]
    service._store.transition(job.id, JobStatus.RUNNING)
    res = dispatch("POST", f"/api/job/{job.id}/delete", service)
    assert res.status == 400 and "running" in res.body["error"]
