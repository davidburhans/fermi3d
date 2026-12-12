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
    #: Measured 2026-12-11 on the 5090 with models offloaded on demand: 8,602 MiB
    #: peak for a 12.5 Mpx photo at the 1536 cascade (114 s), against 7,299 MiB for
    #: the same photo at 1024 (83 s). Both modes now run 1536, so the figure that
    #: used to sit here — 9,000, derived from upstream's 6,844 MiB at 1024 — was
    #: measuring a configuration nothing runs any more.
    #:
    #: 11,000 is the measured peak plus headroom for the CUDA context and
    #: fragmentation. It is deliberately not the peak itself: the token-budget loop
    #: can step the cascade down on a voxel-heavy scene, but it can also hold at
    #: 1536 on one that is not, and a scene denser than the probe photo would push
    #: activations past this measurement.
    low_vram_needed_mib: int = 11_000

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
