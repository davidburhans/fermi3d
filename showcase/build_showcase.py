#!/usr/bin/env python3
"""Build the Fermi model showcase assets from the generated GLBs and source photos.

Writes three things into showcase/: manifest.json (real per-model statistics read back
from the binaries), thumbs/ (downscaled source photos for the gallery grid), and models/
(meshopt-compressed GLBs, produced separately by gltf-transform).

Usage:
    .venv/bin/python showcase/build_showcase.py
"""

from __future__ import annotations

import json
import struct
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
SOURCE_PHOTOS = ROOT.parent / "fermi"
FULL_GLB_DIR = ROOT / "out" / "pixal3d"
COMPRESSED_GLB_DIR = ROOT / "showcase" / "models"
#: Viewer-friendly copies whose textures are JPEG/PNG instead of EXT_texture_webp. Pixal3D marks
#: that extension required, so viewers without WebP support reject the originals outright.
CORE_GLB_DIR = ROOT / "out" / "core"
SHOWCASE_CORE_DIR = ROOT / "showcase" / "core"
THUMB_DIR = ROOT / "showcase" / "thumbs"
SOURCE_DIR = ROOT / "showcase" / "source"
MANIFEST_PATH = ROOT / "showcase" / "manifest.json"

THUMB_WIDTH = 520
THUMB_QUALITY = 82


@dataclass(frozen=True)
class GlbStats:
    """Geometry facts read back out of a binary glTF file."""

    vertices: int
    triangles: int
    has_uv: bool
    has_normal: bool
    has_texture: bool
    bbox_extent: tuple[float, float, float]
    bbox_centre: tuple[float, float, float]
    extensions: tuple[str, ...]


def _read_glb(data: bytes) -> tuple[dict[str, Any], int]:
    """Split a binary glTF into its JSON document and the byte offset of the BIN chunk.

    Example: _read_glb(open('a.glb','rb').read()) -> (doc, 20 + json_chunk_size)
    """
    magic, _version, _length = struct.unpack("<4sII", data[:12])
    if magic != b"glTF":
        raise ValueError(f"not a GLB (magic={magic!r}, expected b'glTF')")
    json_len, json_kind = struct.unpack("<I4s", data[12:20])
    if json_kind != b"JSON":
        raise ValueError(f"first chunk is {json_kind!r}, expected b'JSON'")
    doc = json.loads(data[20 : 20 + json_len])
    binary_offset = 20 + json_len + 8
    if binary_offset + 8 > len(data):
        raise ValueError(f"GLB has no BIN chunk (offset {binary_offset} beyond {len(data)})")
    return doc, binary_offset


def _read_positions(data: bytes, doc: dict[str, Any], binary_offset: int) -> list[list[float]]:
    """Decode the POSITION accessor of the first primitive as raw little-endian f32."""
    primitive = doc["meshes"][0]["primitives"][0]
    accessor = doc["accessors"][primitive["attributes"]["POSITION"]]
    buffer_view = doc["bufferViews"][accessor["bufferView"]]
    offset = binary_offset + buffer_view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    count = accessor["count"] * 3
    flat = struct.unpack(f"<{count}f", data[offset : offset + count * 4])
    return [list(flat[i : i + 3]) for i in range(0, count, 3)]


def summarise_glb(path: Path) -> GlbStats:
    """Extract vertex/triangle counts, attribute flags and bounding box from a GLB."""
    data = path.read_bytes()
    doc, binary_offset = _read_glb(data)
    primitive = doc["meshes"][0]["primitives"][0]
    attributes = primitive["attributes"]
    positions = _read_positions(data, doc, binary_offset)
    axis_min = [min(p[a] for p in positions) for a in range(3)]
    axis_max = [max(p[a] for p in positions) for a in range(3)]
    extent = tuple(round(axis_max[a] - axis_min[a], 4) for a in range(3))
    centre = tuple(round((axis_max[a] + axis_min[a]) / 2, 4) for a in range(3))
    return GlbStats(
        vertices=doc["accessors"][attributes["POSITION"]]["count"],
        triangles=doc["accessors"][primitive["indices"]]["count"] // 3,
        has_uv="TEXCOORD_0" in attributes,
        has_normal="NORMAL" in attributes,
        has_texture=bool(doc.get("textures")),
        bbox_extent=extent,
        bbox_centre=centre,
        extensions=tuple(doc.get("extensionsUsed", ())),
    )


def make_thumbnail(photo: Path, destination: Path) -> Path:
    """Downscale a source photo for the gallery grid using Pillow if present."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        from PIL import Image
    except ImportError:
        destination.write_bytes(photo.read_bytes())
        return destination
    with Image.open(photo) as image:
        image = image.convert("RGB")
        ratio = THUMB_WIDTH / image.width
        image = image.resize((THUMB_WIDTH, max(1, int(image.height * ratio))))
        image.save(destination, "JPEG", quality=THUMB_QUALITY, optimize=True)
    return destination


def compress_glb(source: Path, destination: Path) -> Path:
    """Produce a meshopt-compressed copy via gltf-transform, skipping if already newer."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_mtime >= source.stat().st_mtime:
        return destination
    subprocess.run(
        [
            "npx", "--yes", "@gltf-transform/cli@4", "optimize",
            str(source), str(destination), "--compress", "meshopt", "--simplify", "false",
        ],
        check=True, capture_output=True, text=True,
    )
    return destination


def copy_source_photo(stem: str) -> Path | None:
    """Copy the original photo into the showcase tree so the server can reach it.

    The photos live in ../fermi, outside the directory being served, so a relative link
    would escape the document root.
    """
    photo = SOURCE_PHOTOS / f"{stem}.jpg"
    if not photo.exists():
        return None
    destination = SOURCE_DIR / photo.name
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.exists():
        destination.write_bytes(photo.read_bytes())
    return destination


def build_entry(full_glb: Path, stats: GlbStats) -> dict[str, Any]:
    """Assemble one manifest record for the viewer."""
    stem = full_glb.stem
    photo = copy_source_photo(stem)
    thumb = THUMB_DIR / f"{stem}.jpg"
    if photo is not None:
        make_thumbnail(photo, thumb)
    compressed = COMPRESSED_GLB_DIR / full_glb.name
    core = SHOWCASE_CORE_DIR / full_glb.name
    return {
        "id": stem,
        "title": stem.replace("_", " "),
        "model": f"models/{compressed.name}",
        "fullModel": f"full/{full_glb.name}",
        "coreModel": f"core/{core.name}" if core.exists() else None,
        "coreBytes": core.stat().st_size if core.exists() else None,
        "thumb": f"thumbs/{thumb.name}" if thumb.exists() else None,
        "sourcePhoto": f"source/{photo.name}" if photo is not None else None,
        "bytes": compressed.stat().st_size if compressed.exists() else full_glb.stat().st_size,
        "fullBytes": full_glb.stat().st_size,
        "vertices": stats.vertices,
        "triangles": stats.triangles,
        "hasUv": stats.has_uv,
        "hasNormal": stats.has_normal,
        "hasTexture": stats.has_texture,
        "bboxExtent": list(stats.bbox_extent),
        "bboxCentre": list(stats.bbox_centre),
        "extensions": list(stats.extensions),
    }


def main() -> int:
    """Build the manifest for every GLB in out/pixal3d."""
    full_glbs = sorted(FULL_GLB_DIR.glob("*.glb"))
    if not full_glbs:
        raise SystemExit(f"no GLBs found in {FULL_GLB_DIR}; run ./run_pixal3d.sh first")
    entries = []
    # Copy the extension-free variants before building entries: build_entry probes for the file
    # to decide whether to advertise a coreModel, so copying after would leave every entry null.
    SHOWCASE_CORE_DIR.mkdir(parents=True, exist_ok=True)
    for full_glb in full_glbs:
        source = CORE_GLB_DIR / full_glb.name
        target = SHOWCASE_CORE_DIR / full_glb.name
        if source.exists() and not target.exists():
            target.write_bytes(source.read_bytes())

    for full_glb in full_glbs:
        compress_glb(full_glb, COMPRESSED_GLB_DIR / full_glb.name)
        entries.append(build_entry(full_glb, summarise_glb(full_glb)))
    manifest = {
        "subject": "Fermi",
        "generated": "models generated by Pixal3D (MIT) from single photos",
        "count": len(entries),
        "models": entries,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2))
    print(f"wrote {MANIFEST_PATH} with {len(entries)} models")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())