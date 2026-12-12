"""Tests for the webapp domain, store durability, gate, multiview and service.

Fakes are named classes (not inline stubs) per project rules. The durability
tests mirror the 2026-11-06 incident checklist: journal-before-mutate, corrupt
projection recovery, concurrent writers, and idempotent repush.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

import pytest

from fermi3d.webapp.gpu import GpuVramProbe, VramGate
from fermi3d.webapp.jobs import (
    ALLOWED_TRANSITIONS,
    JobStatus,
    advanced,
    job_from_dict,
    job_to_dict,
    new_job,
)
from fermi3d.webapp.multiview import orbit_frames, write_transforms
from fermi3d.webapp.store import JobStore
from webapp_fakes import (
    CUDA_OOM_LOG,
    BrokenEnvironment,
    ExplodingProbe,
    FakeProbe,
    FakeRunner,
    make_service,
    tiny_png_bytes,
)


def _wait_for(service, job_id: str, wanted: JobStatus, attempts: int = 200):
    """Poll the worker until the job reaches ``wanted``, or fail with its last state.

    The worker runs on its own thread, so every worker test has to wait for a
    transition rather than calling it directly.
    """
    for _ in range(attempts):
        job = service.get_job(job_id)
        if job is not None and job.status is wanted:
            return job
        threading.Event().wait(0.05)
    raise AssertionError(f"job never reached {wanted.value}: {service.get_job(job_id)}")

# -- jobs domain ----------------------------------------------------------------


def test_transition_table_covers_every_status() -> None:
    assert set(ALLOWED_TRANSITIONS) == set(JobStatus)


def test_done_is_terminal() -> None:
    assert ALLOWED_TRANSITIONS[JobStatus.DONE] == frozenset()


def test_illegal_transition_raises_with_values() -> None:
    job = new_job(kind="single", photos=("a",), low_vram=True)
    with pytest.raises(ValueError, match=r"uploaded.*done"):
        advanced(job, JobStatus.DONE)


def test_job_dict_round_trips() -> None:
    job = new_job(kind="fusion", photos=("a", "b"), low_vram=False, client_id="c1")
    assert job_from_dict(job_to_dict(job)) == job


# -- store durability ------------------------------------------------------------


def test_journal_is_written_before_projection(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "d")
    job, _created = store.submit(kind="single", photos=("t",), low_vram=True)
    store.transition(job.id, JobStatus.QUEUED)
    events = [json.loads(line) for line in (tmp_path / "d" / "journal.jsonl").read_text().splitlines()]
    assert [e["event"] for e in events] == ["job.created", "job.queued"]
    store.close()


def test_corrupt_projection_is_archived_and_healed_from_journal(tmp_path: Path) -> None:
    data = tmp_path / "d"
    store = JobStore(data)
    job, _created = store.submit(kind="single", photos=("t",), low_vram=True)
    store.transition(job.id, JobStatus.QUEUED)
    store.close()

    (data / "jobs.json").write_text("{corrupt!!")
    healed = JobStore(data)
    assert healed.get(job.id) is not None
    assert healed.get(job.id).status is JobStatus.QUEUED
    archives = list(data.glob("jobs.json.corrupt-*"))
    assert len(archives) == 1, "corrupt file must be archived, never deleted"
    healed.close()


def test_stale_projection_is_healed_by_journal(tmp_path: Path) -> None:
    """A crash between journal-append and projection-write must not lose the event."""
    data = tmp_path / "d"
    store = JobStore(data)
    job, _created = store.submit(kind="single", photos=("t",), low_vram=True)
    # Simulate the crash: projection on disk shows UPLOADED, journal has QUEUED.
    stale = {"version": 1, "jobs": [job_to_dict(job)]}
    (data / "jobs.json").write_text(json.dumps(stale))
    store.transition(job.id, JobStatus.QUEUED)
    store.close()

    # Rewrite the projection to the stale state again, keeping the journal.
    (data / "jobs.json").write_text(json.dumps(stale))
    reopened = JobStore(data)
    assert reopened.get(job.id).status is JobStatus.QUEUED
    reopened.close()


def test_concurrent_submits_all_land(tmp_path: Path) -> None:
    """N>1 simultaneous writers: every job must exist in journal AND projection."""
    store = JobStore(tmp_path / "d")
    errors: list[BaseException] = []

    def writer(index: int) -> None:
        try:
            for i in range(5):
                store.submit(kind="single", photos=(f"t{index}-{i}",), low_vram=True)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=writer, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    jobs = store.all_jobs()
    assert len(jobs) == 30
    journal_lines = (tmp_path / "d" / "journal.jsonl").read_text().splitlines()
    assert len(journal_lines) == 30
    for line in journal_lines:
        json.loads(line)  # every line well-formed: no interleaved partial writes
    store.close()


def test_submit_is_idempotent_per_client_id(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "d")
    first, created_first = store.submit(kind="single", photos=("t",), low_vram=True, client_id="abc")
    again, created_again = store.submit(kind="single", photos=("t",), low_vram=True, client_id="abc")
    assert created_first and not created_again
    assert first.id == again.id
    assert len(store.all_jobs()) == 1
    store.close()


# -- VRAM gate --------------------------------------------------------------------


def test_gate_uses_measured_thresholds() -> None:
    gate = VramGate()
    # 11,000 not the 8,602 measured peak: the gate clears the peak plus headroom
    # for the CUDA context, and a denser scene than the probe photo would push
    # activations past the measurement.
    assert gate.needed_mib(True) == 11_000
    # 29,500 not the 24,730 calibration peak: the 1536 cascade reached >=28,876
    # MiB on a 1024x1024 PNG (2026-12-11), so the threshold has to clear the worst
    # input seen, not the one that was measured.
    assert gate.needed_mib(False) == 29_500


def test_gate_rejects_when_vram_short_and_names_numbers() -> None:
    fits, reason = VramGate().check(FakeProbe(free_mib=1_200), low_vram=True)
    assert not fits
    assert "1200 MiB free" in reason and "11 GB needed" in reason


def test_gate_rejects_when_probe_explodes() -> None:
    fits, reason = VramGate().check(ExplodingProbe(), low_vram=True)
    assert not fits
    assert "cannot query GPU" in reason


def test_gate_accepts_when_vram_sufficient() -> None:
    fits, _ = VramGate().check(FakeProbe(free_mib=12_000), low_vram=True)
    assert fits


# -- multiview ---------------------------------------------------------------------


def test_orbit_first_frame_is_the_canonical_front() -> None:
    frames = orbit_frames(["a.png", "b.png"])
    # Upstream requires frame 0 to be exactly the example's front view.
    assert frames[0]["transform_matrix"][1][3] == pytest.approx(-3.1192049980163574)
    assert frames[0]["name"] == "azim000"


def test_orbit_spaces_views_evenly() -> None:
    frames = orbit_frames([f"v{i}.png" for i in range(4)])
    assert [f["name"] for f in frames] == ["azim000", "azim090", "azim180", "azim270"]


def test_orbit_rejects_empty() -> None:
    with pytest.raises(ValueError, match="empty"):
        orbit_frames([])


def test_write_transforms_produces_valid_json(tmp_path: Path) -> None:
    path = write_transforms(tmp_path / "views", ["a.png", "b.png", "c.png"])
    payload = json.loads(path.read_text())
    assert payload["camera_angle_x"] == pytest.approx(0.3490658503988659)
    assert len(payload["frames"]) == 3


# -- service -------------------------------------------------------------------------


def test_stage_upload_rejects_non_image(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    with pytest.raises(ValueError, match="not a readable image"):
        service.stage_upload("x.png", b"definitely not a png")


def test_stage_upload_rejects_bad_suffix(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    with pytest.raises(ValueError, match="suffix"):
        service.stage_upload("x.exe", tiny_png_bytes())


def test_stage_upload_rejects_oversize(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    with pytest.raises(ValueError, match="limit is"):
        service.stage_upload("x.png", b"\x00" * (41 * 1024 * 1024))


def test_submit_batch_creates_one_job_per_photo(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    tokens = [service.stage_upload(f"p{i}.png", tiny_png_bytes()) for i in range(3)]
    jobs = service.submit(tokens=tuple(tokens), mode="batch", low_vram=True)
    assert len(jobs) == 3
    assert all(j.kind == "single" and j.status is JobStatus.QUEUED for j in jobs)


def test_batch_resubmit_is_idempotent_per_photo(tmp_path: Path) -> None:
    """Regression: a batch shared one client_id, so all but the first job deduped away.

    Repushing the same batch must yield the same jobs — not one job, not duplicates.
    """
    service = make_service(tmp_path)
    tokens = [service.stage_upload(f"p{i}.png", tiny_png_bytes()) for i in range(2)]
    first = service.submit(tokens=tuple(tokens), mode="batch", low_vram=True, client_id="c1")
    again = service.submit(tokens=tuple(tokens), mode="batch", low_vram=True, client_id="c1")
    assert len(first) == len(again) == 2
    assert {j.id for j in first} == {j.id for j in again}
    assert len(service.all_jobs()) == 2


def test_submit_fusion_needs_two_photos(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    token = service.stage_upload("p.png", tiny_png_bytes())
    with pytest.raises(ValueError, match="at least 2"):
        service.submit(tokens=(token,), mode="fusion", low_vram=True)


def test_submit_rejected_when_gpu_busy(tmp_path: Path) -> None:
    service = make_service(tmp_path, probe=FakeProbe(free_mib=1_000))
    token = service.stage_upload("p.png", tiny_png_bytes())
    jobs = service.submit(tokens=(token,), mode="batch", low_vram=True)
    assert jobs[0].status is JobStatus.REJECTED
    assert "1000 MiB free" in jobs[0].error


def test_retry_after_gpu_frees_up(tmp_path: Path) -> None:
    probe = FakeProbe(free_mib=1_000)
    service = make_service(tmp_path, probe=probe)
    token = service.stage_upload("p.png", tiny_png_bytes())
    job = service.submit(tokens=(token,), mode="batch", low_vram=True)[0]
    assert job.status is JobStatus.REJECTED

    probe.free = 30_000
    retried = service.retry(job.id)
    assert retried.status is JobStatus.QUEUED


def test_worker_runs_job_to_done(tmp_path: Path) -> None:
    runner = FakeRunner(ok=True)
    service = make_service(tmp_path, runner=runner)
    token = service.stage_upload("p.png", tiny_png_bytes())
    job = service.submit(tokens=(token,), mode="batch", low_vram=True)[0]

    service.start_worker(poll_seconds=0.05)
    try:
        deadline = threading.Event()
        for _ in range(100):
            if service.get_job(job.id).status is JobStatus.DONE:
                break
            deadline.wait(0.05)
        result = service.get_job(job.id)
        assert result.status is JobStatus.DONE
        assert result.model is not None
        assert (tmp_path / "models" / result.model).exists()
    finally:
        service.stop_worker()
    assert runner.calls[0][0] == "single"


def test_worker_failure_is_recorded_not_raised(tmp_path: Path) -> None:
    service = make_service(tmp_path, runner=FakeRunner(ok=False))
    token = service.stage_upload("p.png", tiny_png_bytes())
    job = service.submit(tokens=(token,), mode="batch", low_vram=True)[0]

    service.start_worker(poll_seconds=0.05)
    try:
        for _ in range(100):
            if service.get_job(job.id).status is JobStatus.FAILED:
                break
            threading.Event().wait(0.05)
        assert service.get_job(job.id).status is JobStatus.FAILED
        assert "exit 1" in service.get_job(job.id).error
    finally:
        service.stop_worker()


def test_heal_interrupted_marks_running_as_failed(tmp_path: Path) -> None:
    store = JobStore(tmp_path / "data")
    job, _created = store.submit(kind="single", photos=("t",), low_vram=True)
    store.transition(job.id, JobStatus.QUEUED)
    store.transition(job.id, JobStatus.RUNNING)
    store.close()

    service = make_service(tmp_path)
    assert service.heal_interrupted() == 1
    assert service.get_job(job.id).status is JobStatus.FAILED
    assert "restarted" in service.get_job(job.id).error

# -- runner environment (NAF / attention backend) --------------------------------


class FakePythonRunner:
    """Pixal3DRunner pointed at a fake interpreter, for _env() tests.

    The fake python exits 0 only for modules listed in `importable`, so the
    capability probes take deterministic answers without a real GPU env.
    """

    def __init__(self, tmp_path: Path, importable: set[str]) -> None:
        from fermi3d.webapp.runner import Pixal3DRunner

        fake = tmp_path / "fakepython"
        # Invoked as: fakepython -c "import <module>" — the module is the last
        # word of $2, not $3.
        fake.write_text(
            "#!/bin/sh\n"
            "mod=$(echo \"$2\" | awk '{print $NF}')\n"
            "case \"$mod\" in\n"
            + "".join(f"  {m}) exit 0;;\n" for m in sorted(importable))
            + "  *) exit 1;;\n"
            "esac\n"
        )
        fake.chmod(0o755)
        self.runner = Pixal3DRunner(repo_root=tmp_path, python=fake)


def test_env_disables_naf_when_natten_missing(tmp_path: Path) -> None:
    """Regression: a webapp job died ~30 s in because NAF loading needs natten,
    which cannot be built for sm_120. run_pixal3d.sh sets FERMI3D_NO_NAF=1 in
    that case; the runner must do the same or every webapp job fails."""
    harness = FakePythonRunner(tmp_path, importable=set())  # nothing importable
    env = harness.runner._env()
    assert env["FERMI3D_NO_NAF"] == "1"
    assert env["ATTN_BACKEND"] == "sdpa"


def test_env_keeps_naf_when_natten_present(tmp_path: Path) -> None:
    harness = FakePythonRunner(tmp_path, importable={"natten", "flash_attn"})
    env = harness.runner._env()
    assert "FERMI3D_NO_NAF" not in env
    assert env["ATTN_BACKEND"] == "flash_attn"


def test_env_respects_explicit_naf_override(tmp_path: Path) -> None:
    """An operator-forced FERMI3D_NO_NAF wins over the probe, both directions."""
    import os

    harness = FakePythonRunner(tmp_path, importable={"natten"})
    old = os.environ.get("FERMI3D_NO_NAF")
    os.environ["FERMI3D_NO_NAF"] = "1"
    try:
        env = harness.runner._env()
        assert env["FERMI3D_NO_NAF"] == "1"
    finally:
        if old is None:
            del os.environ["FERMI3D_NO_NAF"]
        else:
            os.environ["FERMI3D_NO_NAF"] = old


def test_capability_probes_are_cached(tmp_path: Path) -> None:
    """Probes answer once per process; a second _env() must not re-spawn python."""
    harness = FakePythonRunner(tmp_path, importable=set())
    harness.runner._env()
    calls_after_first = len(harness.runner._capability_cache)
    harness.runner._env()
    assert len(harness.runner._capability_cache) == calls_after_first


# -- runner command line (MoGe FOV bypass) ----------------------------------------


def _runner_for(tmp_path: Path):
    from fermi3d.webapp.runner import Pixal3DRunner

    return Pixal3DRunner(repo_root=tmp_path, python=tmp_path / "py")


def test_single_command_passes_manual_fov_by_default(tmp_path: Path) -> None:
    """Regression: without --fov, inference.py loads MoGe-2 from
    Ruicheng/moge-2-vitl — an EMPTY repo whose model.pt 404s — and every
    single-photo webapp job died ~35 s in (observed 2026-11-11). The batch
    runner always passed --fov 0.2; the webapp runner must too."""
    from fermi3d.webapp.runner import DEFAULT_FOV_RADIANS

    cmd = _runner_for(tmp_path)._command_single(
        photo=tmp_path / "p.jpg", output=tmp_path / "o.glb", low_vram=True)
    assert "--fov" in cmd
    assert cmd[cmd.index("--fov") + 1] == str(DEFAULT_FOV_RADIANS)
    assert "--low_vram" in cmd


def test_single_command_fov_overridable_by_env(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("FERMI3D_FOV", "0.35")
    cmd = _runner_for(tmp_path)._command_single(
        photo=tmp_path / "p.jpg", output=tmp_path / "o.glb", low_vram=False)
    assert cmd[cmd.index("--fov") + 1] == "0.35"
    assert "--low_vram" not in cmd


def test_single_command_fov_nonpositive_falls_back_to_default(tmp_path: Path, monkeypatch) -> None:
    """There is no MoGe escape hatch: the pinned repo is an empty hard-404 and
    NC-licensed, so a non-positive override falls back to the default instead of
    walking the job into a guaranteed failure 35 s in."""
    from fermi3d.webapp.runner import DEFAULT_FOV_RADIANS

    monkeypatch.setenv("FERMI3D_FOV", "-1")
    cmd = _runner_for(tmp_path)._command_single(
        photo=tmp_path / "p.jpg", output=tmp_path / "o.glb", low_vram=False)
    assert cmd[cmd.index("--fov") + 1] == str(DEFAULT_FOV_RADIANS)


def test_single_command_fov_malformed_falls_back_to_default(tmp_path: Path, monkeypatch) -> None:
    from fermi3d.webapp.runner import DEFAULT_FOV_RADIANS

    monkeypatch.setenv("FERMI3D_FOV", "banana")
    cmd = _runner_for(tmp_path)._command_single(
        photo=tmp_path / "p.jpg", output=tmp_path / "o.glb", low_vram=False)
    assert cmd[cmd.index("--fov") + 1] == str(DEFAULT_FOV_RADIANS)


# -- deletion ----------------------------------------------------------------------


def test_delete_removes_job_and_files(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    token = service.stage_upload("p.png", tiny_png_bytes())
    job = service.submit(tokens=(token,), mode="batch", low_vram=True)[0]
    # Fake a finished model file the way the worker would leave it.
    model_file = tmp_path / "models" / f"{job.id}_core.glb"
    model_file.write_bytes(b"glb")
    # submit already queued it; QUEUED -> DONE is not legal, so go via RUNNING.
    service._store.transition(job.id, JobStatus.RUNNING)
    service._store.transition(job.id, JobStatus.DONE, model=model_file.name)

    service.delete(job.id)
    assert service.get_job(job.id) is None
    assert not model_file.exists()
    assert not list((tmp_path / "data" / "uploads").glob(f"{token}.*"))


def test_delete_refuses_running_job(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    token = service.stage_upload("p.png", tiny_png_bytes())
    job = service.submit(tokens=(token,), mode="batch", low_vram=True)[0]
    # submit already queued it (gate passes with FakeProbe's 30 GB); just run it.
    service._store.transition(job.id, JobStatus.RUNNING)
    with pytest.raises(ValueError, match="running"):
        service.delete(job.id)
    assert service.get_job(job.id) is not None


def test_delete_keeps_uploads_shared_with_other_jobs(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    token = service.stage_upload("p.png", tiny_png_bytes())
    job_a = service.submit(tokens=(token,), mode="batch", low_vram=True)[0]
    job_b = service.submit(tokens=(token,), mode="batch", low_vram=True, client_id="b")[0]
    service.delete(job_a.id)
    # job_b still references the token: the staged file must survive.
    assert service.upload_path(token).exists()
    assert service.get_job(job_b.id) is not None


def test_deleted_job_stays_deleted_across_restart(tmp_path: Path) -> None:
    """The tombstone is journaled, so replay must not resurrect the job."""
    data = tmp_path / "data"
    service = make_service(tmp_path)
    token = service.stage_upload("p.png", tiny_png_bytes())
    job = service.submit(tokens=(token,), mode="batch", low_vram=True)[0]
    service.delete(job.id)
    service._store.close()

    reopened = JobStore(data)
    assert reopened.get(job.id) is None
    assert reopened.all_jobs() == []
    reopened.close()


def test_delete_unknown_job_is_keyerror(tmp_path: Path) -> None:
    service = make_service(tmp_path)
    with pytest.raises(KeyError):
        service.delete("nope")


# -- upload tokens are identifiers, not glob patterns --------------------------


@pytest.mark.parametrize("bad_token", ["*", "..", "../../../etc", "nope", "A" * 16, "", "a" * 17])
def test_malformed_upload_token_is_rejected(tmp_path: Path, bad_token: str) -> None:
    """A token must match uuid4().hex[:16] exactly.

    upload_path() interpolates it into glob(), so "*" would match every staged
    photo and ".." could climb out of uploads/. Reproduced 2026-12-11: a job
    submitted with tokens=["*"] was bound to a photo it was never given.
    """
    service = make_service(tmp_path)
    service.stage_upload("p.png", tiny_png_bytes())
    with pytest.raises(ValueError, match="not a 16-character lowercase hex id"):
        service.upload_path(bad_token)


def test_submit_with_a_wildcard_token_creates_no_job(tmp_path: Path) -> None:
    """The whole point: "*" must not bind a job to someone else's upload."""
    service = make_service(tmp_path)
    service.stage_upload("victim.png", tiny_png_bytes())
    with pytest.raises(ValueError, match="not a 16-character"):
        service.submit(tokens=("*",), mode="batch", low_vram=True, client_id="c1")
    assert service.all_jobs() == []


def test_wellformed_but_unstaged_token_is_still_a_miss(tmp_path: Path) -> None:
    """Validation must not turn a genuine 404-shaped miss into a 400."""
    service = make_service(tmp_path)
    service.stage_upload("p.png", tiny_png_bytes())
    with pytest.raises(KeyError, match="no staged upload"):
        service.upload_path("0" * 16)


# -- the environment gate: a fresh clone must not queue into a wall ------------


def test_submit_is_rejected_when_the_environment_is_missing(tmp_path: Path) -> None:
    """A bare clone gets a named rejection, not a job the worker cannot run.

    Before the gate existed, submit only checked free VRAM: a job was QUEUED and
    the worker then failed because .venv-pixal3d did not exist. The user learned
    that seconds later, from a log tail.
    """
    service = make_service(tmp_path, readiness=BrokenEnvironment(["venv", "vendor", "weights"]))
    token = service.stage_upload("p.png", tiny_png_bytes())
    job = service.submit(tokens=(token,), mode="batch", low_vram=True, client_id="c1")[0]

    assert job.status is JobStatus.REJECTED
    assert "environment not ready" in job.error
    for gap in ("venv", "vendor", "weights"):
        assert gap in job.error
    assert "setup_pixal3d.sh" in job.error


def test_environment_gap_beats_a_plenty_free_gpu(tmp_path: Path) -> None:
    """Plenty of free VRAM does not make an uninstalled stack runnable.

    The probe reads 30 GB free, so the VRAM gate would pass; the environment
    check must still reject, and must be the reason reported.
    """
    service = make_service(
        tmp_path,
        probe=FakeProbe(free_mib=30_000),
        readiness=BrokenEnvironment(["weights"]),
    )
    token = service.stage_upload("p.png", tiny_png_bytes())
    job = service.submit(tokens=(token,), mode="batch", low_vram=True)[0]

    assert job.status is JobStatus.REJECTED
    assert "weights" in job.error
    assert "not enough free VRAM" not in job.error


def test_ready_environment_still_gates_on_vram(tmp_path: Path) -> None:
    """A fully installed stack must fall through to the VRAM gate unchanged."""
    service = make_service(tmp_path, probe=FakeProbe(free_mib=1_000),
                           readiness=BrokenEnvironment([]))
    token = service.stage_upload("p.png", tiny_png_bytes())
    job = service.submit(tokens=(token,), mode="batch", low_vram=True)[0]

    assert job.status is JobStatus.REJECTED
    assert "not enough free VRAM" in job.error


def test_no_readiness_probe_means_no_environment_gate(tmp_path: Path) -> None:
    """Tests and embedders without a probe keep the old VRAM-only behaviour."""
    service = make_service(tmp_path, probe=FakeProbe(free_mib=30_000))
    token = service.stage_upload("p.png", tiny_png_bytes())
    job = service.submit(tokens=(token,), mode="batch", low_vram=True)[0]
    assert job.status is JobStatus.QUEUED


def test_retry_rechecks_the_environment(tmp_path: Path) -> None:
    """Retrying a rejected job must re-run the environment gate, not just VRAM."""
    service = make_service(tmp_path, readiness=BrokenEnvironment(["vendor"]))
    token = service.stage_upload("p.png", tiny_png_bytes())
    job = service.submit(tokens=(token,), mode="batch", low_vram=True)[0]
    assert job.status is JobStatus.REJECTED

    retried = service.retry(job.id)
    assert retried.status is JobStatus.REJECTED
    assert "vendor" in retried.error


# -- diagnosing a failed run: stage banners, VRAM at start, and the OOM retry ----


def test_an_oom_fails_loudly_instead_of_being_retried(tmp_path: Path) -> None:
    """A CUDA OOM must FAIL, name the cause, and run exactly once.

    An automatic retry used to re-queue at --resolution 1024. That silently handed
    back the 1024 cascade — the low-VRAM quality tier — while the job still said
    "standard", so the user got a different model than they asked for. Failing
    loudly keeps the output tier honest: standard mode either runs standard or
    says it did not.
    """
    runner = FakeRunner(ok=False, log=CUDA_OOM_LOG)
    service = make_service(tmp_path, runner=runner)
    token = service.stage_upload("p.png", tiny_png_bytes())
    job = service.submit(tokens=(token,), mode="batch", low_vram=False)[0]

    service.start_worker(poll_seconds=0.05)
    try:
        _wait_for(service, job.id, JobStatus.FAILED)
    finally:
        service.stop_worker()

    failed = service.get_job(job.id)
    assert failed.status is JobStatus.FAILED
    # Exactly one invocation: no silent second attempt at a cheaper cascade.
    assert len(runner.calls) == 1
    assert failed.error.startswith("ran out of GPU memory in standard (1536 cascade) mode")
    # The traceback is still attached — naming the cause is not a substitute for it.
    assert "CUDA out of memory" in failed.error


def test_a_non_oom_failure_keeps_its_traceback_verbatim(tmp_path: Path) -> None:
    """Only OOMs get the VRAM preamble; anything else must not be mislabelled."""
    runner = FakeRunner(ok=False, log="[Inference] boom\nValueError: bad input")
    service = make_service(tmp_path, runner=runner)
    token = service.stage_upload("p.png", tiny_png_bytes())
    job = service.submit(tokens=(token,), mode="batch", low_vram=True)[0]

    service.start_worker(poll_seconds=0.05)
    try:
        _wait_for(service, job.id, JobStatus.FAILED)
    finally:
        service.stop_worker()

    failed = service.get_job(job.id)
    assert "ValueError" in failed.error
    assert "ran out of GPU memory" not in failed.error


def test_the_transition_table_has_no_automatic_oom_retry() -> None:
    """RUNNING is terminal: nothing may re-queue a job the worker already started.

    Guarding the table itself rather than one call site means a future retry cannot
    be reintroduced by accident.
    """
    assert JobStatus.QUEUED not in ALLOWED_TRANSITIONS[JobStatus.RUNNING]


def test_vram_free_at_run_start_is_recorded(tmp_path: Path) -> None:
    """An OOM names this process's usage but never what ELSE was on the card.

    Recording free VRAM at the moment the run starts is what makes a later
    failure correlatable with contention. Without it there is no way to tell
    "the gate was wrong" from "something else was running".
    """
    service = make_service(tmp_path, probe=FakeProbe(free_mib=17_321))
    token = service.stage_upload("p.png", tiny_png_bytes())
    job = service.submit(tokens=(token,), mode="batch", low_vram=True)[0]

    service.start_worker(poll_seconds=0.05)
    try:
        _wait_for(service, job.id, JobStatus.DONE)
    finally:
        service.stop_worker()

    assert service.get_job(job.id).vram_free_mib == 17_321


def test_stage_banners_survive_a_traceback_long_enough_to_fill_the_tail() -> None:
    """The 2026-12-11 failure stored 41 lines, 40 of them traceback, and not one
    said which stage died. Progress must survive additively."""
    from fermi3d.webapp.runner import MAX_LOG_LINES, summarise_log

    summary = summarise_log(CUDA_OOM_LOG)
    assert "--- stage progress ---" in summary
    for banner in ("[Pipeline]", "[ImageCond]", "[Inference]"):
        assert banner in summary
    # ...and the exception itself must still be there: filtering traceback frames
    # out was the tempting alternative and would have thrown away the cause.
    assert "CUDA out of memory" in summary
    assert summary.count("\n") >= MAX_LOG_LINES


def test_summarise_log_is_unchanged_when_there_are_no_banners() -> None:
    """No progress lines means no decoration — a plain tail, as before."""
    from fermi3d.webapp.runner import summarise_log

    assert summarise_log("just some\nplain output") == "just some\nplain output"


def test_old_journal_records_without_the_new_fields_still_load(tmp_path: Path) -> None:
    """A journal written before vram_free_mib existed must still replay.

    The field is optional for exactly this reason; a KeyError on an old record
    would make the store archive a perfectly good projection.
    """
    legacy = {
        "id": "old1", "kind": "single", "photos": ["tok"], "low_vram": True,
        "status": "done", "created": 1.0, "updated": 2.0, "client_id": "", "error": "",
        "model": "old1.glb",
    }
    assert job_from_dict(legacy).vram_free_mib is None


def test_both_modes_run_the_same_cascade(tmp_path: Path) -> None:
    """--resolution is pinned so --low_vram cannot silently halve the output.

    Upstream defaults the cascade to `1024 if low_vram else 1536`, coupling output
    quality to a memory-management flag. low_vram is purely model residency — every
    self.low_vram branch in the pipeline is a to(device)/cpu() pair — so the
    coupling buys nothing. Both modes must ask for the same resolution.
    """
    from fermi3d.webapp.runner import CASCADE_RESOLUTION, Pixal3DRunner

    runner = Pixal3DRunner("/repo")
    photo, out = Path("/x/a.png"), Path("/x/a.glb")
    for low in (True, False):
        command = runner._command_single(photo, out, low)
        assert command[-2:] == ["--resolution", str(CASCADE_RESOLUTION)]
        assert ("--low_vram" in command) is low


def test_fusion_also_pins_the_cascade(tmp_path: Path) -> None:
    """The multi-view entry point has the same upstream default and the same fix."""
    import inspect

    from fermi3d.webapp.runner import CASCADE_RESOLUTION, Pixal3DRunner

    source = inspect.getsource(Pixal3DRunner.run_fusion)
    assert "--resolution" in source and "CASCADE_RESOLUTION" in source


def test_the_resolution_actually_used_is_preserved_beside_the_tail() -> None:
    """A degraded cascade must survive a long traceback, not just the last 40 lines.

    The sampling banner and the token-budget warning are printed without a leading
    bracket, so neither matched the stage-banner pattern and both were lost whenever
    the traceback filled the tail — which is exactly when the run failed and the
    resolution matters most.
    """
    from fermi3d.webapp.runner import summarise_log

    filler = "\n".join(f"traceback frame {i}" for i in range(80))
    log = f"Sampling HR shape SLat (proj, 1280)\n{filler}\nCUDA out of memory"
    summary = summarise_log(log)
    assert "1280" in summary
    assert "CUDA out of memory" in summary
    assert "--- cascade used ---" in summary


def test_cascade_resolution_reads_the_last_sampling_banner() -> None:
    """The last banner wins: several stages print one, and only the last is final."""
    from fermi3d.webapp.runner import cascade_resolution

    assert cascade_resolution("Sampling HR shape SLat (proj, 1536)") == 1536
    assert cascade_resolution("(proj, 1536)\nSampling HR shape SLat (proj, 1152)") == 1152
    assert cascade_resolution("nothing here") is None


def test_a_degraded_cascade_is_recorded_on_the_job(tmp_path: Path) -> None:
    """The resolution the run really used lands in the journal, not just the log.

    Without this the token-budget step-down is invisible after the fact: the job
    would say 1536 because that is what was asked for.
    """
    import dataclasses

    from fermi3d.webapp.jobs import job_from_dict, job_to_dict, new_job

    job = new_job(kind="single", photos=("a.png",), low_vram=False)
    job = dataclasses.replace(job, status=JobStatus.RUNNING, cascade_resolution=1152)
    restored = job_from_dict(job_to_dict(job))
    assert restored.cascade_resolution == 1152

    legacy = job_to_dict(job)
    del legacy["cascade_resolution"]
    assert job_from_dict(legacy).cascade_resolution is None


def test_the_api_exposes_the_cascade_resolution() -> None:
    """A quietly degraded output must be visible from the API alone."""
    import dataclasses

    from fermi3d.webapp.http_api import job_json
    from fermi3d.webapp.jobs import new_job

    job = new_job(kind="single", photos=("a.png",), low_vram=False)
    job = dataclasses.replace(job, cascade_resolution=1152)
    assert job_json(job)["cascade_resolution"] == 1152


def test_the_low_vram_gate_clears_its_measured_peak() -> None:
    """The gate must sit above the peak actually measured, not above a stale figure.

    8,602 MiB was measured on the 5090 on 2026-12-11 for a 12.5 Mpx photo at the
    1536 cascade. The gate must exceed it, and the CLI gate must agree with the
    webapp one — the two drifted once already (27,000 here vs 29,500 there) and
    nothing but this test ties them together.
    """
    import re
    from pathlib import Path

    from fermi3d.webapp.gpu import VramGate

    measured_peak_mib = 8_602
    gate = VramGate()
    assert gate.low_vram_needed_mib > measured_peak_mib

    script = Path("run_pixal3d.sh").read_text()
    cli_low = int(re.search(r"--low_vram\* \]\] && needed=(\d+)", script).group(1))
    cli_standard = int(re.search(r"^needed=(\d+)", script, re.M).group(1))
    assert cli_low == gate.low_vram_needed_mib
    assert cli_standard == gate.standard_needed_mib


def test_a_malformed_optional_int_is_rejected_with_its_value(tmp_path: Path) -> None:
    """A hand-edited journal with a string where an int belongs must say so.

    Silently coercing would hide corruption; raising a bare TypeError from deep
    inside int() would hide the offending value.
    """
    legacy = {
        "id": "x", "kind": "single", "photos": ["t"], "low_vram": True,
        "status": "done", "created": 1.0, "updated": 2.0,
        "vram_free_mib": "lots",
    }
    with pytest.raises(ValueError, match="must be an int or null"):
        job_from_dict(legacy)
