"""Rewrite Pixal3D GLBs so ordinary viewers can open them.

Pixal3D ships both textures as WebP delivered through ``EXT_texture_webp``, and marks that
extension **required**. Per the glTF 2.0 spec a viewer that does not implement a required
extension must refuse the file rather than drop the texture, so every viewer without WebP
support rejects the model outright. Blender and three.js implement it; most desktop and online
viewers do not.

This module re-encodes the textures into the two formats glTF treats as core — ``image/jpeg``
and ``image/png`` — and strips the extension, leaving a file that needs no extensions at all.

Base colour goes to JPEG because it is an opaque photographic texture and lossless PNG would
tripple the file (29 MB against 6 MB for one 4096² image). The metallic-roughness map goes to
PNG because it is data, not imagery: it is nearly constant and costs 67 KB lossless, where JPEG
would both grow it and smear the channel boundaries that roughness sampling depends on.

Example:
    >>> out = retexture_to_core_formats("out/pixal3d/dog.glb")
    >>> has_webp_extension(out)
    False
"""

from __future__ import annotations

import io
import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

#: glTF binary container magic, then version and total length.
GLB_MAGIC = b"glTF"
JSON_CHUNK = b"JSON"
BIN_CHUNK = b"BIN\x00"

#: Accessors and buffer views are padded to this boundary; the spec requires 4-byte alignment
#: for the common component types, and unaligned views make strict readers fail.
ALIGNMENT = 4

#: Base colour is photographic and opaque, so lossy JPEG is the right trade.
BASE_COLOR_JPEG_QUALITY = 95

#: Material slot -> the conversion rule name used for the texture feeding it.
TEXTURE_ROLES: tuple[tuple[str, str], ...] = (
    ("baseColorTexture", "baseColor"),
    ("metallicRoughnessTexture", "metallicRoughness"),
    ("emissiveTexture", "emissive"),
)


@dataclass(frozen=True)
class GlbChunks:
    """The parsed GLB container: header plus the two chunks it must contain."""

    version: int
    gltf: dict[str, Any]
    binary: bytes


@dataclass(frozen=True)
class TexturePlan:
    """What one image becomes: new bytes, new MIME type, and whether alpha survived."""

    image_index: int
    buffer_view: int
    payload: bytes
    mime_type: str
    kept_alpha: bool


def read_glb(path: Path | str) -> GlbChunks:
    """Parse a GLB into its JSON and binary chunks.

    Raises ValueError when the file is not a GLB or its declared length disagrees with the
    file size, which is how a truncated download announces itself.
    """
    blob = Path(path).read_bytes()
    if blob[:4] != GLB_MAGIC:
        raise ValueError(f"{path}: not a GLB, starts with {blob[:4]!r}, expected {GLB_MAGIC!r}")
    version, declared = struct.unpack("<II", blob[4:12])
    if declared != len(blob):
        raise ValueError(
            f"{path}: header declares {declared} bytes but the file holds {len(blob)}"
        )

    offset = 12
    gltf: dict[str, Any] | None = None
    binary: bytes | None = None
    while offset + 8 <= len(blob):
        chunk_len, chunk_type = struct.unpack("<I4s", blob[offset : offset + 8])
        body = blob[offset + 8 : offset + 8 + chunk_len]
        if chunk_type == JSON_CHUNK:
            gltf = json.loads(body)
        elif chunk_type == BIN_CHUNK:
            binary = body
        offset += 8 + chunk_len

    if gltf is None or binary is None:
        missing = [name for name, seen in (("JSON", gltf), ("BIN", binary)) if seen is None]
        raise ValueError(f"{path}: missing {' and '.join(missing)} chunk")
    return GlbChunks(version=version, gltf=gltf, binary=binary)


def _buffer_view_slice(binary: bytes, view: dict[str, Any]) -> bytes:
    """Extract one buffer view's bytes from the binary chunk."""
    start = int(view.get("byteOffset", 0))
    length = int(view["byteLength"])
    return binary[start : start + length]


def _encode_image(image: Image.Image, mime_type: str) -> tuple[bytes, bool]:
    """Re-encode a decoded image, returning bytes and whether an alpha channel was kept."""
    if mime_type == "image/jpeg":
        # glTF samples base colour as RGB; alphaMode OPAQUE means no viewer reads the alpha,
        # so dropping it loses nothing a conformant viewer would have shown.
        rgb = image.convert("RGB")
        buf = io.BytesIO()
        rgb.save(buf, "JPEG", quality=BASE_COLOR_JPEG_QUALITY, optimize=True)
        return buf.getvalue(), False
    if mime_type == "image/png":
        buf = io.BytesIO()
        image.save(buf, "PNG", optimize=True)
        return buf.getvalue(), image.mode in ("RGBA", "LA", "PA")
    raise ValueError(
        f"unsupported target MIME type {mime_type!r}; expected image/jpeg or image/png"
    )


def target_mime_for(role: str) -> str:
    """Pick the core-format MIME type for one texture role.

    ``role`` comes from TEXTURE_ROLES; anything unrecognised stays lossless PNG rather than
    risking a destructive conversion of an unfamiliar map.
    """
    if role == "baseColor":
        return "image/jpeg"
    if role == "metallicRoughness":
        return "image/png"
    if role == "emissive":
        return "image/png"
    return "image/png"


def _role_by_image(gltf: dict[str, Any]) -> dict[int, str]:
    """Map image index -> material role, walking materials through their textures."""
    textures = gltf.get("textures", [])
    role_by_image: dict[int, str] = {}
    for material in gltf.get("materials", []):
        pbr = material.get("pbrMetallicRoughness", {})
        for slot, role in TEXTURE_ROLES:
            entry = pbr.get(slot)
            if entry is None:
                continue
            texture = textures[int(entry["index"])]
            source = texture.get("extensions", {}).get("EXT_texture_webp", {}).get("source")
            if source is None:
                source = texture.get("source")
            role_by_image[int(source)] = role
    return role_by_image


def plan_textures(chunks: GlbChunks) -> list[TexturePlan]:
    """Decide the replacement bytes and MIME type for every image in the file."""
    gltf = chunks.gltf
    roles = _role_by_image(gltf)
    plans: list[TexturePlan] = []
    for index, image in enumerate(gltf.get("images", [])):
        view_index = int(image["bufferView"])
        raw = _buffer_view_slice(chunks.binary, gltf["bufferViews"][view_index])
        decoded = Image.open(io.BytesIO(raw))
        decoded.load()
        mime = target_mime_for(roles.get(index, "unknown"))
        payload, kept_alpha = _encode_image(decoded, mime)
        plans.append(
            TexturePlan(
                image_index=index,
                buffer_view=view_index,
                payload=payload,
                mime_type=mime,
                kept_alpha=kept_alpha,
            )
        )
    return plans


def _align(length: int) -> int:
    """Round a byte count up to the container alignment."""
    return -(-length // ALIGNMENT) * ALIGNMENT


def _drop_webp_extension(gltf: dict[str, Any]) -> None:
    """Rewrite texture entries to plain sources and remove the extension declaration."""
    for texture in gltf.get("textures", []):
        webp = texture.get("extensions", {}).get("EXT_texture_webp")
        if webp is None:
            continue
        texture["source"] = int(webp["source"])
        texture.pop("extensions", None)
    for key in ("extensionsUsed", "extensionsRequired"):
        entries = gltf.get(key)
        if not entries:
            continue
        remaining = [name for name in entries if name != "EXT_texture_webp"]
        if remaining:
            gltf[key] = remaining
        else:
            gltf.pop(key, None)


def rebuild(chunks: GlbChunks, plans: list[TexturePlan]) -> bytes:
    """Assemble a new GLB with the re-encoded textures and no extension requirement.

    Every buffer view is copied in order and its offset rewritten, because swapping texture
    payloads changes their sizes and every later view would otherwise point at the wrong bytes.
    """
    gltf = json.loads(json.dumps(chunks.gltf))  # deep copy; the input stays usable
    plan_by_view = {plan.buffer_view: plan for plan in plans}

    new_binary = bytearray()
    for view_index, view in enumerate(gltf.get("bufferViews", [])):
        plan = plan_by_view.get(view_index)
        data = plan.payload if plan is not None else _buffer_view_slice(chunks.binary, view)

        view["byteOffset"] = len(new_binary)
        view["byteLength"] = len(data)
        new_binary += data
        padding = _align(len(new_binary)) - len(new_binary)
        if padding:
            new_binary += b"\x00" * padding

    for image in gltf.get("images", []):
        plan = plan_by_view.get(int(image["bufferView"]))
        if plan is not None:
            image["mimeType"] = plan.mime_type
            image.pop("uri", None)

    _drop_webp_extension(gltf)
    gltf["buffers"] = [{"byteLength": len(new_binary)}]

    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    json_bytes += b" " * (-len(json_bytes) % 4)

    out = bytearray()
    out += GLB_MAGIC
    # 12-byte container header, then one 8-byte chunk header per chunk.
    total = 12 + 8 + len(json_bytes) + 8 + len(new_binary)
    out += struct.pack("<II", 2, total)
    out += struct.pack("<I4s", len(json_bytes), JSON_CHUNK)
    out += json_bytes
    out += struct.pack("<I4s", len(new_binary), BIN_CHUNK)
    out += new_binary
    return bytes(out)


def has_webp_extension(path: Path | str) -> bool:
    """True when the file still depends on EXT_texture_webp."""
    chunks = read_glb(path)
    declared = set(chunks.gltf.get("extensionsUsed", [])) | set(
        chunks.gltf.get("extensionsRequired", [])
    )
    return "EXT_texture_webp" in declared


def retexture_to_core_formats(source: Path | str, destination: Path | str | None = None) -> Path:
    """Convert one GLB to core-only textures and write it beside the original by default.

    Returns the path written. The original is never modified.
    """
    src = Path(source)
    chunks = read_glb(src)
    blob = rebuild(chunks, plan_textures(chunks))
    out = Path(destination) if destination else src.with_name(f"{src.stem}_core.glb")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(blob)
    return out
