"""Tests for the environment doctor.

Every check is exercised against a temporary repo layout and a fake command
runner, so the suite needs no GPU, no venv and no network. The doctor's whole
job is turning machine-specific surprises into clear verdicts; these tests pin
each verdict down.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from fermi3d.webapp.doctor import CheckResult, run_doctor


class FakeRunner:
    """Command runner with scripted responses keyed by the command's last arg."""

    def __init__(self, responses: dict[str, tuple[int, str, str]] | None = None) -> None:
        self.responses = responses or {}
        self.calls: list[list[str]] = []

    def __call__(self, command: list[str]) -> subprocess.CompletedProcess[str]:
        self.calls.append(command)
        key = command[-1]
        code, out, err = self.responses.get(key, (1, "", f"no scripted response for {key!r}"))
        return subprocess.CompletedProcess(command, code, out, err)


def healthy_repo(tmp_path: Path) -> Path:
    """A repo layout where every check should pass."""
    root = tmp_path
    (root / ".venv-pixal3d" / "bin").mkdir(parents=True)
    (root / ".venv-pixal3d" / "bin" / "python").write_text("#!/bin/sh\nexit 0\n")
    (root / "vendor" / "Pixal3D").mkdir(parents=True)
    (root / "vendor" / "Pixal3D" / "inference.py").write_text(
        "import os\n_NO_NAF = os.environ.get('FERMI3D_NO_NAF', '0') == '1'\n")
    (root / "vendor" / "Pixal3D" / "inference_mv.py").write_text("# mv\n")
    (root / "vendor" / "TRELLIS.2" / "o-voxel").mkdir(parents=True)
    (root / "vendor" / "nvdiffrast").mkdir(parents=True)
    ckpts = root / "weights" / "Pixal3D" / "ckpts"
    ckpts.mkdir(parents=True)
    (ckpts / "shape.safetensors").write_text("x")
    (root / "weights" / "Pixal3D" / "pipeline.json").write_text(json.dumps({
        "args": {"rembg_model": {"args": {"model_name": "ZhengPeng7/BiRefNet"}}}}))
    return root


def by_name(results: list[CheckResult]) -> dict[str, CheckResult]:
    return {r.name: r for r in results}


def test_healthy_repo_passes_everything(tmp_path: Path) -> None:
    root = healthy_repo(tmp_path)

    def scripted(command: list[str]) -> subprocess.CompletedProcess[str]:
        joined = " ".join(command)
        if "nvidia-smi" in joined:
            return subprocess.CompletedProcess(command, 0, "RTX 5090, 30000, 32607\n", "")
        if "import natten" in joined:
            return subprocess.CompletedProcess(command, 0, "", "")
        if "get_device_capability" in joined:
            return subprocess.CompletedProcess(command, 0, "2.11.0|13.2|120|sm_75,sm_120\n", "")
        return subprocess.CompletedProcess(command, 1, "", "unscripted")

    results = by_name(run_doctor(root, runner=scripted))
    assert all(r.level == "ok" for r in results.values()), \
        [(r.name, r.level, r.message) for r in results if r.level != "ok"]


def test_missing_venv_fails_with_fix(tmp_path: Path) -> None:
    results = by_name(run_doctor(tmp_path, runner=FakeRunner()))
    assert results["venv"].level == "fail"
    assert "setup_pixal3d.sh" in results["venv"].fix


def test_unpatched_pixal3d_is_called_out(tmp_path: Path) -> None:
    root = healthy_repo(tmp_path)
    # Strip the fermi3d patch marker from inference.py.
    (root / "vendor" / "Pixal3D" / "inference.py").write_text("print('upstream')\n")
    results = by_name(run_doctor(root, runner=FakeRunner()))
    assert results["pixal3d-patch"].level == "fail"
    assert "patches/pixal3d.patch" in results["pixal3d-patch"].fix


def test_briaai_rembg_fails(tmp_path: Path) -> None:
    root = healthy_repo(tmp_path)
    (root / "weights" / "Pixal3D" / "pipeline.json").write_text(json.dumps({
        "args": {"rembg_model": {"args": {"model_name": "briaai/RMBG-2.0"}}}}))
    results = by_name(run_doctor(root, runner=FakeRunner()))
    assert results["rembg"].level == "fail"
    assert "briaai" in results["rembg"].message


def test_missing_weights_names_the_download_command(tmp_path: Path) -> None:
    root = healthy_repo(tmp_path)
    (root / "weights" / "Pixal3D" / "pipeline.json").unlink()
    results = by_name(run_doctor(root, runner=FakeRunner()))
    assert results["weights"].level == "fail"
    assert "hf download" in results["weights"].fix


def test_gpu_levels(tmp_path: Path) -> None:
    root = healthy_repo(tmp_path)

    def gpu_runner(free: str):
        def run(command: list[str]) -> subprocess.CompletedProcess[str]:
            if "nvidia-smi" in " ".join(command):
                return subprocess.CompletedProcess(command, 0, f"RTX 5090, {free}, 32607\n", "")
            return subprocess.CompletedProcess(command, 1, "", "")
        return run

    assert by_name(run_doctor(root, runner=gpu_runner("30000")))["gpu"].level == "ok"
    warn = by_name(run_doctor(root, runner=gpu_runner("10000")))["gpu"]
    assert warn.level == "warn" and "low-VRAM" in warn.message
    bad = by_name(run_doctor(root, runner=gpu_runner("800")))["gpu"]
    assert bad.level == "warn" and "rejected" in bad.message


def test_wrong_arch_kernel_fails(tmp_path: Path) -> None:
    root = healthy_repo(tmp_path)

    def run(command: list[str]) -> subprocess.CompletedProcess[str]:
        joined = " ".join(command)
        if "get_device_capability" in joined:
            # GPU is sm_120 but the torch build only knows older archs.
            return subprocess.CompletedProcess(command, 0, "2.11.0|12.8|120|sm_75,sm_86,sm_90\n", "")
        return subprocess.CompletedProcess(command, 1, "", "")

    results = by_name(run_doctor(root, runner=run))
    assert results["torch-arch"].level == "fail"
    assert "sm_120" in results["torch-arch"].message


def test_missing_natten_is_a_warning_not_a_failure(tmp_path: Path) -> None:
    root = healthy_repo(tmp_path)

    def run(command: list[str]) -> subprocess.CompletedProcess[str]:
        if "import natten" in " ".join(command):
            return subprocess.CompletedProcess(command, 1, "", "ModuleNotFoundError")
        return subprocess.CompletedProcess(command, 1, "", "")

    results = by_name(run_doctor(root, runner=run))
    assert results["natten"].level == "warn"
    assert "softer" in results["natten"].message


def test_doctor_never_raises_on_a_broken_runner(tmp_path: Path) -> None:
    root = healthy_repo(tmp_path)

    def exploding(command: list[str]) -> subprocess.CompletedProcess[str]:
        raise OSError("nvidia-smi not found")

    results = run_doctor(root, runner=exploding)
    assert results, "doctor must still produce verdicts"
    assert any(r.level == "fail" for r in results)