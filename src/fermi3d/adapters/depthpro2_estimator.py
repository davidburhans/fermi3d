"""Depth Pro 2 metric depth, behind the :class:`~fermi3d.ports.DepthEstimator` port.

Depth Pro 2 returns *metric* Z depth, so the point cloud this feeds is in real metres. It needs
the shared focal estimator whenever a photo lacks a 35mm-equivalent EXIF tag — most phone shots
have one, but a stripped screenshot would not.

Example:
    >>> estimator = DepthPro2Estimator(weights_dir=Path("weights"), preset="depthpro2-b")
    >>> estimate = estimator.estimate(photo)
    >>> estimate.depth.shape == (photo.height, photo.width)
    True
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from ..config import DepthPreset
from ..imaging import Photo
from ..ports import DepthEstimate


class DepthPro2Estimator:
    """Adapts a Depth Pro 2 checkpoint to the depth port.

    Attributes:
        weights_dir: Root containing ``DepthPro2-<SIZE>`` and ``DepthPro2-focal``.
        preset: Model size; larger is sharper and hungrier.
        device: Torch device string.
    """

    def __init__(
        self,
        weights_dir: Path,
        preset: DepthPreset = "depthpro2-b",
        device: str = "cuda",
    ) -> None:
        self.weights_dir = weights_dir
        self.preset = preset
        self.device = device
        self._model: Any = None
        self._transform: Any = None

    def _resolve_paths(self) -> tuple[Path, Path]:
        """Locate the size-specific checkpoint and the shared focal estimator."""
        size = self.preset.removeprefix("depthpro2-").upper()
        model_dir = self.weights_dir / f"DepthPro2-{size}"
        focal_file = self.weights_dir / "DepthPro2-focal" / "model.safetensors"

        if not model_dir.is_dir():
            raise FileNotFoundError(
                f"Depth Pro 2 weights missing for preset {self.preset!r}; expected a directory at "
                f"{model_dir}. Run `hf download apple/DepthPro2-{size} --local-dir {model_dir}`."
            )
        if not focal_file.exists():
            raise FileNotFoundError(
                f"focal estimator missing at {focal_file}; run `hf download apple/DepthPro2-focal "
                f"--local-dir {focal_file.parent}`."
            )
        return model_dir, focal_file

    def _ensure_loaded(self) -> tuple[Any, Any]:
        """Load weights on first use so import time stays free of VRAM."""
        if self._model is not None:
            return self._model, self._transform

        from depth_pro_2 import DepthPro2
        from depth_pro_2.model import to_normalized_tensor
        from depth_pro_2.network.fov import FOVEstimator
        from safetensors.torch import load_file

        model_dir, focal_file = self._resolve_paths()
        precision = torch.bfloat16 if self.device == "cuda" else torch.float32
        device = torch.device(self.device)

        model = DepthPro2.from_pretrained(str(model_dir), precision=precision)
        model.fov = FOVEstimator(precision)
        model.fov.load_state_dict(load_file(str(focal_file)))
        model = model.to(device).eval()

        self._model = model
        self._transform = to_normalized_tensor
        return model, self._transform

    def unload(self) -> None:
        """Free GPU memory for the next stage."""
        self._model = None
        self._transform = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def estimate(self, photo: Photo) -> DepthEstimate:
        """Predict metric depth for ``photo`` at its native (already capped) resolution.

        Example:
            >>> estimate = DepthPro2Estimator(Path("weights")).estimate(photo)
            >>> estimate.focal_px > 0
            True
        """
        model, transform = self._ensure_loaded()

        if photo.focal_px is not None:
            tensor = transform(photo.array, device=torch.device(self.device))
            prediction = model.infer(tensor, f_px=photo.focal_px)
            focal_source = "EXIF"
        else:
            tensor = transform(photo.array, device=torch.device(self.device))
            prediction = model.infer(tensor, f_px=None)
            focal_source = "estimated by DepthPro2 FOV head"

        depth = prediction["depth"]
        focal_px = prediction["focallength_px"]
        if depth is None or focal_px is None:
            raise RuntimeError(
                f"Depth Pro 2 returned no depth for {photo.source.name}; depth requires a focal "
                "length and neither EXIF nor the FOV head produced one."
            )

        depth_np = depth.detach().float().cpu().numpy()
        if depth_np.shape != (photo.height, photo.width):
            raise RuntimeError(
                f"depth {depth_np.shape} does not match input {(photo.height, photo.width)} for "
                f"{photo.source.name}"
            )
        return DepthEstimate(depth=depth_np, focal_px=float(focal_px), focal_source=focal_source)
