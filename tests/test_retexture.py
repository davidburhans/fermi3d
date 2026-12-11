"""Tests for the WebP -> core-format GLB rewriter.

Fixtures are built in memory rather than read from out/, so the suite stays fast and does not
depend on a generation run having happened.
"""

from __future__ import annotations

import io
import json
import struct

import numpy as np
import pytest
from PIL import Image

from fermi3d.retexture import (
    ALIGNMENT,
    GLB_MAGIC,
    GlbChunks,
    has_webp_extension,
    plan_textures,
    read_glb,
    rebuild,
    retexture_to_core_formats,
    target_mime_for,
)


def _webp_image(width: int, height: int, colour: tuple[int, int, int]) -> bytes:
    """Encode a solid-colour WebP, standing in for a Pixal3D texture."""
    buf = io.BytesIO()
    Image.new("RGB", (width, height), colour).save(buf, "WEBP")
    return buf.getvalue()


def _build_webp_glb() -> bytes:
    """A minimal but structurally valid GLB using EXT_texture_webp for both textures.

    One triangle, one vertex attribute set, two WebP textures, extension marked required —
    the exact shape Pixal3D emits and the reason viewers reject the file.
    """
    positions = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype="<f4")
    normals = np.array([[0, 0, 1]] * 3, dtype="<f4")
    uvs = np.array([[0, 0], [1, 0], [0, 1]], dtype="<f4")
    indices = np.array([0, 1, 2], dtype="<u4")

    blob = bytearray()
    views: list[dict[str, int]] = []

    def add(data: bytes, target: int | None = None) -> int:
        nonlocal blob
        pad = (-len(blob)) % ALIGNMENT
        blob += b"\x00" * pad
        view = {"bufferView": len(views), "byteOffset": len(blob), "byteLength": len(data)}
        if target is not None:
            view["target"] = target
        views.append(view)
        blob += data
        return len(views) - 1

    pos_view = add(positions.tobytes(), 34962)
    nrm_view = add(normals.tobytes(), 34962)
    uv_view = add(uvs.tobytes(), 34962)
    idx_view = add(indices.tobytes(), 34963)
    base_view = add(_webp_image(4, 4, (200, 30, 30)))
    rough_view = add(_webp_image(4, 4, (0, 255, 0)))

    gltf = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [
            {
                "primitives": [
                    {
                        "attributes": {
                            "POSITION": 0,
                            "NORMAL": 1,
                            "TEXCOORD_0": 2,
                        },
                        "indices": 3,
                        "material": 0,
                    }
                ]
            }
        ],
        "accessors": [
            {"bufferView": pos_view, "componentType": 5126, "count": 3, "type": "VEC3",
             "min": [0, 0, 0], "max": [1, 1, 0]},
            {"bufferView": nrm_view, "componentType": 5126, "count": 3, "type": "VEC3"},
            {"bufferView": uv_view, "componentType": 5126, "count": 3, "type": "VEC2"},
            {"bufferView": idx_view, "componentType": 5125, "count": 3, "type": "SCALAR"},
        ],
        "bufferViews": views,
        "buffers": [{"byteLength": len(blob)}],
        "bufferViews": views,
        "images": [
            {"bufferView": base_view, "mimeType": "image/webp"},
            {"bufferView": rough_view, "mimeType": "image/webp"},
        ],
        "textures": [
            {"extensions": {"EXT_texture_webp": {"source": 0}}},
            {"extensions": {"EXT_texture_webp": {"source": 1}}},
        ],
        "materials": [
            {
                "pbrMetallicRoughness": {
                    "baseColorTexture": {"index": 0},
                    "metallicRoughnessTexture": {"index": 1},
                },
                "alphaMode": "OPAQUE",
            }
        ],
        "extensionsUsed": ["EXT_texture_webp"],
        "extensionsRequired": ["EXT_texture_webp"],
    }

    json_bytes = json.dumps(gltf).encode()
    json_bytes += b" " * (-len(json_bytes) % 4)
    out = bytearray()
    out += GLB_MAGIC
    out += struct.pack("<II", 2, 12 + 8 + len(json_bytes) + 8 + len(blob))
    out += struct.pack("<I4s", len(json_bytes), b"JSON")
    out += json_bytes
    out += struct.pack("<I4s", len(blob), b"BIN\x00")
    out += blob
    return bytes(out)


@pytest.fixture
def webp_glb(tmp_path):
    path = tmp_path / "webp.glb"
    path.write_bytes(_build_webp_glb())
    return path


def test_read_glb_rejects_non_glb(tmp_path):
    bad = tmp_path / "x.glb"
    bad.write_bytes(b"not a glb file at all")
    with pytest.raises(ValueError, match="not a GLB"):
        read_glb(bad)


def test_read_glb_rejects_length_mismatch(tmp_path):
    blob = bytearray(_build_webp_glb())
    struct.pack_into("<I", blob, 8, len(blob) - 4)
    path = tmp_path / "truncated.glb"
    path.write_bytes(bytes(blob))
    with pytest.raises(ValueError, match="declares"):
        read_glb(path)


def test_source_file_declares_webp_as_required(webp_glb):
    assert has_webp_extension(webp_glb)
    chunks = read_glb(webp_glb)
    assert chunks.gltf["extensionsRequired"] == ["EXT_texture_webp"]


def test_plan_picks_jpeg_for_base_colour_and_png_for_roughness(webp_glb):
    plans = plan_textures(read_glb(webp_glb))
    assert [p.mime_type for p in plans] == ["image/jpeg", "image/png"]
    assert not any(p.kept_alpha for p in plans)


def test_target_mime_for_unknown_role_stays_lossless():
    assert target_mime_for("baseColor") == "image/jpeg"
    assert target_mime_for("metallicRoughness") == "image/png"
    assert target_mime_for("emissive") == "image/png"
    assert target_mime_for("something-new") == "image/png"


def test_converted_file_drops_the_extension(webp_glb):
    out = retexture_to_core_formats(webp_glb)
    assert not has_webp_extension(out)
    chunks = read_glb(out)
    assert "extensionsUsed" not in chunks.gltf
    assert "extensionsRequired" not in chunks.gltf
    assert [i["mimeType"] for i in chunks.gltf["images"]] == ["image/jpeg", "image/png"]


def test_converted_textures_reference_sources_directly(webp_glb):
    chunks = read_glb(retexture_to_core_formats(webp_glb))
    assert chunks.gltf["textures"] == [{"source": 0}, {"source": 1}]


def test_geometry_survives_conversion_byte_identically(webp_glb):
    before = read_glb(webp_glb)
    after = read_glb(retexture_to_core_formats(webp_glb))
    acc = before.gltf["meshes"][0]["primitives"][0]["attributes"]["POSITION"]
    assert before.gltf["accessors"][acc] == after.gltf["accessors"][acc]
    bv = before.gltf["bufferViews"][before.gltf["accessors"][acc]["bufferView"]]
    raw_before = before.binary[bv["byteOffset"] : bv["byteOffset"] + bv["byteLength"]]
    bv2 = after.gltf["bufferViews"][after.gltf["accessors"][acc]["bufferView"]]
    raw_after = after.binary[bv2["byteOffset"] : bv2["byteOffset"] + bv2["byteLength"]]
    assert raw_before == raw_after


def test_buffer_view_offsets_are_rewritten_and_aligned(webp_glb):
    chunks = read_glb(retexture_to_core_formats(webp_glb))
    seen = 0
    for view in chunks.gltf["bufferViews"]:
        assert view["byteOffset"] % ALIGNMENT == 0, f"unaligned view at {view['byteOffset']}"
        assert view["byteOffset"] >= seen
        seen = view["byteOffset"] + view["byteLength"]
    assert chunks.gltf["buffers"][0]["byteLength"] == len(chunks.binary)


def test_rebuild_leaves_the_input_unchanged(webp_glb):
    chunks = read_glb(webp_glb)
    snapshot = json.dumps(chunks.gltf, sort_keys=True)
    rebuild(chunks, plan_textures(chunks))
    assert json.dumps(chunks.gltf, sort_keys=True) == snapshot


def test_converted_base_colour_round_trips_to_the_same_pixels(webp_glb):
    chunks = read_glb(retexture_to_core_formats(webp_glb))
    view = chunks.gltf["bufferViews"][chunks.gltf["images"][0]["bufferView"]]
    raw = chunks.binary[view["byteOffset"] : view["byteOffset"] + view["byteLength"]]
    decoded = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))
    assert decoded.shape == (4, 4, 3)
    assert np.abs(decoded.astype(int) - np.array([200, 30, 30])).max() <= 2


def test_roughness_map_is_bit_exact_through_png(webp_glb):
    """PNG must not change a single pixel relative to the decoded source.

    The reference is the *decoded WebP*, not the colour it was encoded from: WebP is itself
    lossy, so the source already reads back as (0, 255, 1) rather than the requested green.
    That pre-existing offset is why the shipped metallic-roughness maps show a blue mean of 1
    instead of 0. The invariant under test is that re-encoding adds nothing on top of it.
    """
    source = read_glb(webp_glb)
    src_view = source.gltf["bufferViews"][source.gltf["images"][1]["bufferView"]]
    src_raw = source.binary[src_view["byteOffset"] : src_view["byteOffset"] + src_view["byteLength"]]
    reference = np.asarray(Image.open(io.BytesIO(src_raw)).convert("RGB"))

    chunks = read_glb(retexture_to_core_formats(webp_glb))
    view = chunks.gltf["bufferViews"][chunks.gltf["images"][1]["bufferView"]]
    raw = chunks.binary[view["byteOffset"] : view["byteOffset"] + view["byteLength"]]
    decoded = np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))
    assert np.array_equal(decoded, reference)


def test_default_destination_sits_beside_the_source(webp_glb):
    out = retexture_to_core_formats(webp_glb)
    assert out.name == "webp_core.glb"
    assert out.parent == webp_glb.parent


def test_original_is_never_overwritten(webp_glb):
    before = webp_glb.read_bytes()
    retexture_to_core_formats(webp_glb)
    assert webp_glb.read_bytes() == before