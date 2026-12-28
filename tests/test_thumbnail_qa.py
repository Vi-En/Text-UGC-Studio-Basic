from __future__ import annotations

from io import BytesIO
import numpy as np
from PIL import Image, ImageDraw
import pytest
import trimesh
from fastapi.testclient import TestClient

from backend.app import app
from backend.geometry.bg_remove import remove_background, voronoi_dilate_rgba
from backend.geometry.mesh_utils import audit_mesh_health
from backend.geometry.models import AccessoryConfig, BubbleItemConfig, CutoutConfig
from backend.geometry.pipeline import build_accessory
from _qa_preview import evaluate_thumbnail_metrics, render_accessory_preview
from backend.geometry.thumbnail import compute_thumbnail_framing, generate_studio_thumbnail_luau


def _make_padded_rgba_png() -> bytes:
    """Create a 1600x1000 transparent PNG with a crisp 900x600 character-like graphic."""
    img = Image.new("RGBA", (1600, 1000), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)
    draw.ellipse([350, 200, 1250, 800], fill=(224, 130, 165, 255))
    draw.ellipse([520, 320, 1080, 680], fill=(245, 205, 195, 255))
    draw.ellipse([660, 440, 740, 520], fill=(30, 30, 45, 255))
    draw.ellipse([860, 440, 940, 520], fill=(30, 30, 45, 255))
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_bg_remove_crops_before_resize_preserving_native_pixels():
    png = _make_padded_rgba_png()
    out, engine = remove_background(png, mode="auto", sensitivity=0.35)
    assert engine == "keep_alpha"
    # Native opaque box is ~901x601 (+1px pad -> ~903x603), NOT pre-shrunk
    assert out.size[0] >= 895 and out.size[0] <= 910
    assert out.size[1] >= 595 and out.size[1] <= 610


def test_voronoi_dilation_preserves_opaque_pixels_and_eliminates_white_halo():
    img = Image.new("RGBA", (64, 64), (255, 255, 255, 0))
    arr = np.asarray(img, dtype=np.uint8).copy()
    arr[20:44, 20:44] = (200, 80, 120, 255)
    dilated = np.asarray(voronoi_dilate_rgba(Image.fromarray(arr, mode="RGBA")))
    # Exact RGB preserved inside opaque mask
    assert np.all(dilated[20:44, 20:44] == np.array([200, 80, 120], dtype=np.uint8))
    # Even far corners (0,0) inherit nearest opaque edge color, NOT white (255,255,255)
    assert tuple(int(c) for c in dilated[0, 0]) == (200, 80, 120)
    assert tuple(int(c) for c in dilated[63, 63]) == (200, 80, 120)


def test_textured_vs_flush_vs_extruded_watertight_zero_zfight_and_aa_gain():
    client = TestClient(app)
    cut_id = client.post(
        "/api/upload-cutout",
        files={"file": ("art.png", _make_padded_rgba_png(), "image/png")},
        data={"mode": "auto", "sensitivity": "0.35"},
    ).json()["cutout_id"]

    results = {}
    for style in ("textured", "flush", "extruded"):
        cfg = AccessoryConfig(
            slot="hat",
            tail_side="bottom",
            atlas_size=2048,
            bubble_1=BubbleItemConfig(
                text="darling darling darling",
                text_style=style,  # type: ignore[arg-type]
                inner_color="#f6cee0",
                border_color="#111827",
                text_color="#111827",
                bubble_depth=0.048,
            ),
            # Deliberately set cutout thickness EQUAL to bubble_depth to test z-fighting protection!
            cutout=CutoutConfig(enabled=True, cutout_id=cut_id, anchor="top", scale=0.65, thickness=0.048),
        )
        res = build_accessory(cfg)
        health = audit_mesh_health(res.mesh)
        assert res.stats.is_upload_ready is True
        assert health["degenerate_faces"] == 0, f"{style} degenerate faces: {health}"
        assert health["boundary_edges"] == 0, f"{style} boundary edges: {health}"
        assert health["non_manifold_edges"] == 0, f"{style} non-manifold edges: {health}"
        assert health["coplanar_z_overlap_planes"] == 0, f"{style} coplanar overlaps: {health}"

        welded = trimesh.Trimesh(vertices=res.mesh.vertices, faces=res.mesh.faces, process=True)
        assert welded.is_watertight, f"{style} mesh is not watertight"

        results[style] = res

    # Identical accessory dimensions & placement preserved across all 3 modes
    for style in ("flush", "extruded"):
        assert results["textured"].stats.width == pytest.approx(results[style].stats.width, abs=1e-3)
        assert results["textured"].stats.height == pytest.approx(results[style].stats.height, abs=1e-3)
        assert results["textured"].stats.placement_offset == pytest.approx(
            results[style].stats.placement_offset, abs=1e-3
        )

    # Textured mode keeps silky 32-seg pill + smooth cutout while STILL using far fewer triangles
    assert results["textured"].stats.triangles < results["flush"].stats.triangles * 0.78
    assert results["flush"].stats.triangles < results["extruded"].stats.triangles

    # On the bubble+text alone (no cutout), textured cuts triangles by >50% vs flush
    b_tex = build_accessory(AccessoryConfig(slot="hat", bubble_1=BubbleItemConfig(text="darling darling darling", text_style="textured")))
    b_flu = build_accessory(AccessoryConfig(slot="hat", bubble_1=BubbleItemConfig(text="darling darling darling", text_style="flush")))
    assert b_tex.stats.triangles < b_flu.stats.triangles * 0.50

    # At 150x150 with 0x MSAA (simulating Roblox Studio Thumbnail Maker), textured text is anti-aliased
    # while mesh-based flush text produces harsh zero-AA stair-steps.
    r_tex_150 = render_accessory_preview(results["textured"].mesh, results["textured"].atlas_image, 150, occupancy=0.935, msaa=1)
    r_flu_150 = render_accessory_preview(results["flush"].mesh, results["flush"].atlas_image, 150, occupancy=0.935, msaa=1)
    m_tex = evaluate_thumbnail_metrics(r_tex_150, (246, 206, 224), (17, 24, 39))
    m_flu = evaluate_thumbnail_metrics(r_flu_150, (246, 206, 224), (17, 24, 39))
    assert m_tex["aa_transition_px"] > 500, f"Expected crisp AA transitions on textured 150px, got {m_tex}"
    assert m_flu["aa_transition_px"] < 80, f"Expected near-zero AA on 0x-MSAA mesh text, got {m_flu}"
    assert 90.0 <= m_tex["width_occupancy_pct"] <= 96.5, f"Unexpected width occupancy: {m_tex}"


@pytest.mark.parametrize("atlas_size", [1024, 2048])
def test_atlas_supports_1024_and_2048_with_high_text_texels(atlas_size: int):
    cfg = AccessoryConfig(
        slot="hat",
        atlas_size=atlas_size,  # type: ignore[arg-type]
        bubble_1=BubbleItemConfig(text="darling darling darling", text_style="textured"),
    )
    res = build_accessory(cfg)
    assert res.atlas_image.size == (atlas_size, atlas_size)
    assert res.stats.atlas_size == atlas_size
    assert res.stats.uv_utilization_pct > 15.0
    min_texel = 80 if atlas_size == 1024 else 160
    assert res.stats.text_texel_height >= min_texel, (
        f"Expected >={min_texel}px text height in {atlas_size} atlas, got {res.stats.text_texel_height}"
    )


def test_complete_bbox_thumbnail_framing_and_luau_endpoint():
    framing = compute_thumbnail_framing([-1.5, -0.6, -0.024], [1.5, 0.8, 0.024], occupancy=0.935, preview_fov=25.0, roblox_fov=70.0)
    assert framing["occupancy_pct"] == 93.5
    assert framing["bbox_center"] == [0.0, 0.1, 0.0]
    assert framing["preview_camera"]["distance"] > framing["roblox_thumbnail_config"]["distance"]

    luau = generate_studio_thumbnail_luau("Scream [HAT]", framing)
    assert "ThumbnailConfiguration" in luau
    assert "ThumbnailCameraTarget" in luau
    assert "ThumbnailCameraValue" in luau
    assert "GetBoundingBox()" in luau

    client = TestClient(app)
    r = client.post("/api/thumbnail-script", json={"slot": "hat", "bubble_1": {"text": "Hello!"}})
    assert r.status_code == 200
    data = r.json()
    assert "framing" in data and "luau_script" in data
    assert data["framing"]["occupancy_pct"] == 93.5
