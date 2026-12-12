"""BEN3 background removal, behind the :class:`~fermi3d.ports.ForegroundSegmenter` port.

BEN3 ships its own DINOv3 ViT-B encoder inside ``ben3.safetensors`` and does not fetch Meta's
backbone separately, so unlike idol this stage needs no gated model access.

Example:
    >>> segmenter = Ben3Segmenter(Path("weights/BEN3/ben3.safetensors"))
    >>> segmentation = segmenter.segment(photo)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from PIL import Image

from ..imaging import Photo
from ..ports import Segmentation

Uint8Array = npt.NDArray[np.uint8]


def _patch_ben3_rope_move() -> None:
    """Make BEN3's FP32-rope-preservation step tolerate newer transformers.

    BEN3's ``_move_model`` reads ``encoder.rope_embeddings.inv_freq`` so rotary frequencies stay
    in FP32 while the backbone drops to FP16. transformers renamed ``dinov3`` to ``dinov3_vit``
    and then removed ``rope_embeddings`` outright (still present at 5.0.0, gone by 5.27.1), which
    made every BEN3 load raise ``AttributeError: 'DINOv3ViTModel' object has no attribute
    'rope_embeddings'``. When the attribute is absent there is no rope buffer to preserve, so the
    whole step is correctly a no-op and the surrounding ``to()`` still moves the model.
    """
    from ben3.model import BEN3 as _BEN3

    original = _BEN3._move_model
    if getattr(original, "_fermi3d_patched", False):
        return

    def _move_model_tolerant(self: Any) -> None:
        encoder = getattr(self.model, "encoder", None)
        if encoder is None or not hasattr(encoder, "rope_embeddings"):
            self.model.to(device=self.device, dtype=self.fp)
            return
        original(self)

    _move_model_tolerant._fermi3d_patched = True  # type: ignore[attr-defined]
    _BEN3._move_model = _move_model_tolerant


class Ben3Segmenter:
    """Adapts the BEN3 checkpoint to the segmentation port.

    Attributes:
        checkpoint: Path to ``ben3.safetensors``.
        image_size: Side length BEN3 resizes to internally; 1024 is its trained default.
        device: Torch device string.
        use_fp16: Run in half precision to halve VRAM on a shared GPU.
    """

    def __init__(
        self,
        checkpoint: Path,
        device: str = "cuda",
        image_size: int = 1024,
        use_fp16: bool = True,
    ) -> None:
        if not checkpoint.exists():
            raise FileNotFoundError(f"BEN3 checkpoint not found: {checkpoint}")

        self.checkpoint = checkpoint
        self.device = device
        self.image_size = image_size
        self.use_fp16 = use_fp16
        self._model: Any = None

    def _ensure_loaded(self) -> Any:
        """Lazily construct the model so importing this module costs no VRAM."""
        if self._model is None:
            from ben3 import BEN3

            _patch_ben3_rope_move()
            self._model = BEN3(
                checkpoint_path=str(self.checkpoint),
                image_size=self.image_size,
                device=self.device,
                use_fp16=self.use_fp16,
            )
        return self._model

    def unload(self) -> None:
        """Release GPU memory, so a later stage can use the whole card."""
        if self._model is not None:
            del self._model
            self._model = None

    def segment(self, photo: Photo) -> Segmentation:
        """Cut the subject out of ``photo``.

        Example:
            >>> segmentation = Ben3Segmenter(ckpt).segment(photo)
            >>> segmentation.rgba.shape == (*photo.array.shape[:2], 4)
            True
        """
        model = self._ensure_loaded()
        foreground, mask = model.inference(Image.fromarray(photo.array))

        rgba = _as_uint8_array(foreground)
        mask_array = _as_uint8_array(mask)
        if rgba.shape[:2] != photo.array.shape[:2]:
            rgba = _resize_to(rgba, photo.array.shape[:2])
            mask_array = _resize_to(mask_array, (*photo.array.shape[:2], 1))[:, :, 0]

        return Segmentation(
            rgba=rgba,
            mask=mask_array,
            foreground=mask_array > 127,
        )


def _as_uint8_array(image: Any) -> Uint8Array:
    """Coerce a PIL image or torch tensor into a contiguous uint8 numpy array."""
    if hasattr(image, "detach"):
        array = image.detach().float().cpu().numpy()
        if array.ndim == 3 and array.shape[0] in (1, 3, 4):
            array = np.transpose(array, (1, 2, 0))
        if array.dtype.kind == "f":
            array = np.clip(array * 255.0, 0, 255)
        return np.ascontiguousarray(array.astype(np.uint8))
    if isinstance(image, Image.Image):
        return np.ascontiguousarray(np.asarray(image.convert("RGBA" if image.mode == "RGBA" else "L")))
    raise TypeError(f"expected a PIL image or torch tensor, got {type(image).__name__}")


def _resize_to(array: npt.NDArray[Any], shape: tuple[int, ...]) -> npt.NDArray[Any]:
    """Resize ``array`` to the given ``(H, W, ...)`` shape with PIL."""
    height, width = shape[0], shape[1]
    channels = array.shape[2] if array.ndim == 3 else 1
    mode = "L" if channels == 1 else ("RGBA" if channels == 4 else "RGB")
    resized = Image.fromarray(array, mode=mode).resize((width, height), Image.Resampling.BILINEAR)
    return np.asarray(resized)
