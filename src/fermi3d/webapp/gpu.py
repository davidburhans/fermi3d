"""Free-VRAM probe: the port and the nvidia-smi adapter.

Thresholds are the MEASURED peaks from run_pixal3d.sh plus headroom, not upstream
documented figures: standard measured 24,730 MiB (gate 27,000), low-VRAM measured
6,844 MiB (gate 9,000). The old 20,000 figure came from upstream's "~18 GB" claim
and would have let a run start that then died partway through mesh extraction.

The port exists so the service is testable with a fake probe and no GPU.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from typing import Protocol


class GpuVramProbe(Protocol):
    """Driven port: how much free VRAM the GPU has right now, in MiB."""

    def free_mib(self) -> int:
        """Return free VRAM in MiB, or raise when the GPU cannot be queried."""


@dataclass(frozen=True)
class VramGate:
    """Decide whether a job fits, using measured peaks plus headroom.

    The standard figure is NOT the calibration peak (24,730 MiB) plus a round
    number. The 1536 cascade's footprint scales with the input's active-voxel
    count, and the observed spread is wide: 24,730 MiB on the README photo versus
    >=28,876 MiB on a 1024x1024 PNG that died in the sparse-structure decoder
    (2026-12-11). 29,500 MiB clears the worst input seen, at the cost of rejecting
    standard-mode runs whenever more than ~3 GiB of the card is already taken —
    a clear refusal beats a 2.5-minute run that OOMs near the end.
    """

    standard_needed_mib: int = 29_500
    #: PROVISIONAL AND PROBABLY TOO LOW — see below.
    #:
    #: 9,000 was measured against a 1024 cascade (6,844 MiB peak). Both modes now
    #: run the 1536 cascade (CASCADE_RESOLUTION), so that measurement no longer
    #: describes what low-VRAM mode does. The new peak is strictly greater than
    #: 6,844 (activations grow with the decode grid, 64^3 -> 96^3) and strictly
    #: less than 24,730 (models are still offloaded). No measurement falls inside
    #: that interval, so any replacement number here would be invented rather than
    #: derived — it is deliberately left at the stale value with this warning
    #: attached instead.
    #:
    #: RECALIBRATE FROM THE FIRST REAL RUN: the job records vram_free_mib at start,
    #: so a low-VRAM run that OOMs says exactly how far short it fell.
    low_vram_needed_mib: int = 9_000

    def needed_mib(self, low_vram: bool) -> int:
        return self.low_vram_needed_mib if low_vram else self.standard_needed_mib

    def check(self, probe: GpuVramProbe, low_vram: bool) -> tuple[bool, str]:
        """Return (fits, human-readable reason). The reason names the numbers.

        A probe failure is reported as "does not fit" with the error quoted, so
        an unqueryable GPU degrades to a clear rejection, never a guess.
        """
        needed = self.needed_mib(low_vram)
        try:
            free = probe.free_mib()
        except Exception as exc:  # noqa: BLE001 — any probe failure is a rejection
            return False, f"cannot query GPU ({type(exc).__name__}: {exc}); not attempting a run"
        if free < needed:
            return False, (
                f"not enough free VRAM: {free} MiB free, ~{needed // 1000} GB needed "
                f"({'low-VRAM' if low_vram else 'standard'} mode). "
                "Check what holds the GPU: nvidia-smi --query-compute-apps=pid,used_memory "
                "--format=csv"
            )
        return True, f"{free} MiB free, ~{needed // 1000} GB needed: OK"


class NvidiaSmiProbe:
    """Adapter: reads memory.free from nvidia-smi, in MiB."""

    def __init__(self, timeout_seconds: float = 5.0) -> None:
        self._timeout = timeout_seconds

    def free_mib(self) -> int:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=self._timeout, check=True,
        )
        first = result.stdout.strip().splitlines()[0].strip()
        return int(first)
