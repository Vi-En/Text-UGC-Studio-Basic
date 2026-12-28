from __future__ import annotations

from pathlib import Path

import pytest
from shapely.geometry import MultiPolygon, Point

from backend.config import BUNDLED_FONTS_DIR, FONTS_DIR, discover_fonts, resolve_font_path
from backend.geometry.bubble import build_bubbles, build_procedural_bubble, inspect_obj_template
from backend.geometry.models import BubbleItemConfig
from backend.geometry.text3d import build_text_layout


def _write_sample_obj(path: Path) -> None:
    lines = [
        "# Sample Bubble Template",
        "v -1.0 -0.5  0.1",
        "v  1.0 -0.5  0.1",
        "v  1.0  0.5  0.1",
        "v -1.0  0.5  0.1",
        "v -1.0 -0.5 -0.1",
        "v  1.0 -0.5 -0.1",
        "v  1.0  0.5 -0.1",
        "v -1.0  0.5 -0.1",
        "g inner",
        "f 1 2 3 4",
        "f 8 7 6 5",
        "g border",
        "f 1 5 6 2",
        "f 2 6 7 3",
        "f 3 7 8 4",
        "f 4 8 5 1",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_impact_is_default_font():
    fonts = discover_fonts()
    assert len(fonts) >= 1
    assert resolve_font_path(None).exists()
    has_impact = any(
        (d / name).exists()
        for d in (FONTS_DIR, BUNDLED_FONTS_DIR)
        for name in ("Impact.ttf", "impact.ttf")
    )
    if has_impact:
        assert fonts[0]["id"].lower() == "impact"
        assert "impact" in fonts[0]["name"].lower()
        assert resolve_font_path(None).name.lower() == "impact.ttf"


def test_imessage_bubble_watertight_borderless_and_custom_thickness():
    # Standard border (left side tail)
    parts, outer_poly, front_z, z_c, tail_tip_y = build_procedural_bubble(
        target_width=2.0,
        target_height=0.9,
        depth=0.06,
        border_thickness=0.04,
        tail_side="left",
        border_key="b1_border",
        inner_key="b1_inner",
        corner_roundness=0.88,
    )
    assert {p.material_key for p in parts} == {"b1_border", "b1_inner"}
    assert outer_poly.bounds[0] < -1.05
    assert front_z > 0
    assert abs(z_c) < 1e-6
    assert tail_tip_y >= -0.45
    for p in parts:
        assert p.mesh.is_watertight
        assert p.mesh.volume > 0

    # Borderless authentic iMessage mode (right side tail)
    parts_bl, poly_bl, _, _, _ = build_procedural_bubble(
        target_width=2.0,
        target_height=0.9,
        depth=0.06,
        border_thickness=0.0,
        tail_side="right",
        border_key="b1_border",
        inner_key="b1_inner",
        corner_roundness=0.88,
    )
    assert {p.material_key for p in parts_bl} == {"b1_inner"}
    assert poly_bl.bounds[2] > 1.05
    assert parts_bl[0].mesh.is_watertight
    assert parts_bl[0].mesh.volume > 0

    # Downward Hat iMessage swoop tail (both borderless and bordered, including narrow 1-char width)
    for bt in (0.0, 0.04):
        for w in (0.62, 1.8):
            parts_dn, poly_dn, _, _, tip_y = build_procedural_bubble(
                target_width=w,
                target_height=0.45,
                depth=0.06,
                border_thickness=bt,
                tail_side="bottom",
                border_key="b1_border",
                inner_key="b1_inner",
                corner_roundness=0.88,
            )
            assert poly_dn.bounds[1] < -0.225 - 0.04, "Downward Hat tail must extend below body baseline"
            assert abs(tip_y - poly_dn.bounds[1]) < 1e-4
            for p in parts_dn:
                assert p.mesh.is_watertight
                assert p.mesh.volume > 0

    # Thick border mode (0.14)
    parts_tk, _, _, _, _ = build_procedural_bubble(
        target_width=2.2,
        target_height=1.0,
        depth=0.08,
        border_thickness=0.14,
        tail_side="left",
        border_key="b1_border",
        inner_key="b1_inner",
    )
    assert {p.material_key for p in parts_tk} == {"b1_border", "b1_inner"}
    for p in parts_tk:
        assert p.mesh.is_watertight
        assert p.mesh.volume > 0


def test_bubble_widens_with_longer_text():
    font_path = resolve_font_path(None)
    short_layout = build_text_layout("Hi", font_path, font_size=0.42)
    long_layout = build_text_layout("Hello Roblox World", font_path, font_size=0.42)

    cfg = BubbleItemConfig()
    short_res = build_bubbles(
        b1_cfg=cfg,
        b1_text_size=(short_layout.width, short_layout.height),
        b2_cfg=None,
        b2_text_size=None,
        double_bubble=False,
        double_layout="align_tail",
        tail_side="left",
    )
    long_res = build_bubbles(
        b1_cfg=cfg,
        b1_text_size=(long_layout.width, long_layout.height),
        b2_cfg=None,
        b2_text_size=None,
        double_bubble=False,
        double_layout="align_tail",
        tail_side="left",
    )

    sw = short_res.poly_overall.bounds[2] - short_res.poly_overall.bounds[0]
    lw = long_res.poly_overall.bounds[2] - long_res.poly_overall.bounds[0]
    assert lw > sw + 1.0


def test_double_bubble_gap_spacing_and_alignment():
    cfg1 = BubbleItemConfig(text="Top!")
    cfg2 = BubbleItemConfig(text="Bottom!")

    # Fused (negative gap)
    for layout in ("align_tail", "stacked", "staggered"):
        res = build_bubbles(
            b1_cfg=cfg1,
            b1_text_size=(0.8, 0.42),
            b2_cfg=cfg2,
            b2_text_size=(1.6, 0.42),
            double_bubble=True,
            double_layout=layout,
            tail_side="right",
            double_gap_y=-0.12,
        )
        assert res.poly_b2 is not None
        assert res.poly_b1.intersects(res.poly_b2), f"{layout} with negative gap must overlap"

    # Positive iMessage gap creates disjoint MultiPolygon with exact spacing
    res_gap = build_bubbles(
        b1_cfg=cfg1,
        b1_text_size=(0.8, 0.42),
        b2_cfg=cfg2,
        b2_text_size=(1.6, 0.42),
        double_bubble=True,
        double_layout="align_tail",
        tail_side="right",
        double_gap_y=0.22,
    )
    assert isinstance(res_gap.poly_overall, MultiPolygon)
    actual_gap = res_gap.poly_b1.bounds[1] - res_gap.poly_b2.bounds[3]
    assert abs(actual_gap - 0.22) < 1e-4

    # Horizontal offset shifts Bubble 1 & Bubble 2 apart horizontally
    res_off = build_bubbles(
        b1_cfg=cfg1,
        b1_text_size=(1.0, 0.42),
        b2_cfg=cfg2,
        b2_text_size=(1.0, 0.42),
        double_bubble=True,
        double_layout="stacked",
        tail_side="left",
        double_offset_x=0.50,
    )
    assert abs((res_off.b1_center[0] - res_off.b2_center[0]) - 0.50) < 1e-4


def test_custom_obj_template_import_and_3slice_stretch(tmp_path: Path):
    obj_path = tmp_path / "custom_bubble.obj"
    _write_sample_obj(obj_path)
    info = inspect_obj_template(obj_path)
    assert info["triangles"] == 12
    assert any("inner" in g for g in info["groups"])
    assert any("border" in g for g in info["groups"])

    cfg = BubbleItemConfig()
    short_res = build_bubbles(
        b1_cfg=cfg,
        b1_text_size=(0.6, 0.4),
        b2_cfg=None,
        b2_text_size=None,
        double_bubble=False,
        double_layout="stacked",
        tail_side="left",
        template_path=obj_path,
    )
    wide_res = build_bubbles(
        b1_cfg=cfg,
        b1_text_size=(3.2, 0.4),
        b2_cfg=None,
        b2_text_size=None,
        double_bubble=False,
        double_layout="stacked",
        tail_side="left",
        template_path=obj_path,
    )
    sw = short_res.poly_overall.bounds[2] - short_res.poly_overall.bounds[0]
    ww = wide_res.poly_overall.bounds[2] - wide_res.poly_overall.bounds[0]
    assert ww > sw + 1.5
    assert {"b1_border", "b1_inner"}.issubset({p.material_key for p in wide_res.parts})


def test_full_pill_imessage_roundness_has_semicircle_ends():
    cases = [
        ("bottom", 2.4, 0.54),
        ("left", 1.6, 0.50),
        ("right", 1.6, 0.50),
    ]
    for tail_side, w, h in cases:
        parts, outer_poly, _, _, _ = build_procedural_bubble(
            target_width=w,
            target_height=h,
            depth=0.06,
            border_thickness=0.04,
            tail_side=tail_side,  # type: ignore[arg-type]
            border_key="b1_border",
            inner_key="b1_inner",
            corner_roundness=1.0,
            corner_segments=20,
        )
        assert outer_poly.is_valid
        for p in parts:
            assert p.mesh.is_watertight
            assert p.mesh.volume > 0

        hw, hh = w * 0.5, h * 0.5
        if tail_side == "right":
            # Non-tail end is on the left (-hw)
            assert not outer_poly.contains(Point(-hw + 0.02, hh * 0.60))
            assert outer_poly.contains(Point(-hw + 0.02, 0.0))
        else:
            # Non-tail end is on the right (+hw)
            assert not outer_poly.contains(Point(hw - 0.02, hh * 0.60))
            assert outer_poly.contains(Point(hw - 0.02, 0.0))


def test_text_fills_generous_share_of_bubble_space():
    import math

    cfg = BubbleItemConfig(text="darling darling darling")
    fp = resolve_font_path(None)
    lay = build_text_layout(cfg.text, fp, font_size=cfg.font_size)
    tw, th = lay.width, lay.height
    iw, ih = tw + 2.0 * cfg.padding_x, th + 2.0 * cfg.padding_y
    ir = ih * 0.5
    inner_area = max(0.0, iw - ih) * ih + math.pi * ir * ir
    text_area = tw * th
    dx_semi = ir - math.sqrt(max(0.0, ir * ir - (th * 0.5) ** 2))
    corner_gap = cfg.padding_x - dx_semi

    assert 0.45 <= th / ih <= 0.68, f"Expected iMessage height ratio 45-68%, got {100 * th / ih:.1f}%"
    assert 1.45 <= cfg.padding_x / cfg.padding_y <= 2.10, (
        f"Expected iMessage X/Y pad ratio 1.45-2.10, got {cfg.padding_x / cfg.padding_y:.2f}"
    )
    assert corner_gap >= 0.10, f"Expected >=0.10 curved corner clearance, got {corner_gap:.3f}"


def test_precise_bubble_xy_resizing():
    def _build(sx: float, sy: float):
        cfg = BubbleItemConfig(text="Hello!", bubble_scale_x=sx, bubble_scale_y=sy)
        return build_bubbles(
            b1_cfg=cfg,
            b1_text_size=(1.0, 0.30),
            b2_cfg=None,
            b2_text_size=None,
            double_bubble=False,
            double_layout="stacked",
            tail_side="bottom",
        )

    base = _build(1.0, 1.0)
    wide = _build(1.35, 1.0)
    tall = _build(1.0, 1.35)
    tiny = _build(0.50, 0.50)

    bw = base.poly_overall.bounds[2] - base.poly_overall.bounds[0]
    ww = wide.poly_overall.bounds[2] - wide.poly_overall.bounds[0]
    bh = base.poly_b1.bounds[3] - base.poly_b1.bounds[1]
    th = tall.poly_b1.bounds[3] - tall.poly_b1.bounds[1]
    tw_w = tall.poly_overall.bounds[2] - tall.poly_overall.bounds[0]

    assert ww == pytest.approx(bw * 1.35, rel=0.02)
    assert tw_w == pytest.approx(bw, rel=0.02)
    assert th > bh * 1.25

    # Clamping prevents shrinking smaller than text + border + safety margin
    tiny_w = tiny.poly_overall.bounds[2] - tiny.poly_overall.bounds[0]
    assert tiny_w >= 1.0 + 0.08 + 0.05
    for p in tiny.parts:
        assert p.mesh.is_watertight and p.mesh.volume > 0


def test_bubble_back_faces_use_border_color_across_all_styles():
    import numpy as np
    import trimesh
    from backend.geometry.mesh_utils import audit_mesh_health

    fp = resolve_font_path(None)
    layout = build_text_layout("Hello!", fp, font_size=0.40)

    for style in ("textured", "flush", "extruded"):
        cfg = BubbleItemConfig(text="Hello!", text_style=style, border_thickness=0.04)  # type: ignore[arg-type]
        res = build_bubbles(
            b1_cfg=cfg,
            b1_text_size=(layout.width, layout.height),
            b2_cfg=None,
            b2_text_size=None,
            double_bubble=False,
            double_layout="stacked",
            tail_side="bottom",
            b1_text_polys=layout.polygons,
        )
        border_back = 0
        non_border_back = 0
        all_meshes = []
        for p in res.parts:
            all_meshes.append(p.mesh)
            # Check all exterior back-facing triangles (z <= 0); in extruded mode the
            # separate watertight inner slab's bottom cap is hidden inside the +Z cup pocket (z > 0).
            back_mask = p.mesh.face_normals[:, 2] < -0.7
            ext_back_mask = back_mask & (p.mesh.triangles_center[:, 2] <= 0.0)
            if p.material_key == "b1_border":
                border_back += int(np.sum(ext_back_mask))
            else:
                if style != "extruded":
                    non_border_back += int(np.sum(back_mask))
                else:
                    non_border_back += int(np.sum(ext_back_mask))

        assert border_back > 0, f"{style}: expected border back faces"
        assert non_border_back == 0, f"{style}: expected 0 non-border exterior back faces, got {non_border_back}"

        welded = trimesh.Trimesh(
            vertices=trimesh.util.concatenate(all_meshes).vertices,
            faces=trimesh.util.concatenate(all_meshes).faces,
            process=True,
        )
        assert welded.is_watertight, f"{style}: welded bubble is not watertight"
        health = audit_mesh_health(welded)
        assert health["coplanar_z_overlap_planes"] == 0, f"{style}: coplanar overlap {health}"

    # Borderless mode keeps inner color cleanly on the back
    cfg_bl = BubbleItemConfig(text="Hello!", text_style="textured", border_thickness=0.0)
    res_bl = build_bubbles(
        b1_cfg=cfg_bl,
        b1_text_size=(layout.width, layout.height),
        b2_cfg=None,
        b2_text_size=None,
        double_bubble=False,
        double_layout="stacked",
        tail_side="bottom",
        b1_text_polys=layout.polygons,
    )
    assert {p.material_key for p in res_bl.parts} == {"b1_front_tex", "b1_inner"}
    inner_part = next(p for p in res_bl.parts if p.material_key == "b1_inner")
    assert int(np.sum(inner_part.mesh.face_normals[:, 2] < -0.7)) > 0


def test_bundled_chat_fonts_discover_and_render():
    fonts = discover_fonts()
    ids = {f["id"] for f in fonts}
    expected = {
        "Anton-Regular",
        "Inter-Bold",
        "Inter-SemiBold",
        "Roboto-Bold",
        "Roboto-Medium",
        "PlusJakartaSans-Bold",
    }
    missing = expected - ids
    assert not missing, f"Missing bundled chat fonts: {missing}"
    for fid in sorted(expected):
        fp = resolve_font_path(fid)
        lay = build_text_layout("Hello!", fp, font_size=0.44)
        assert lay.polygons and len(lay.polygons) >= 4, f"{fid} rendered empty layout"
        assert lay.width > 0.5 and lay.height > 0.1


def test_font_upload_validation_and_delete():
    from fastapi.testclient import TestClient
    from backend.app import app

    client = TestClient(app)

    # Reject corrupted bytes
    r_bad = client.post(
        "/api/upload-font",
        files={"file": ("broken.ttf", b"not a real font file", "font/ttf")},
    )
    assert r_bad.status_code == 400

    # Accept valid TTF (copy of bundled Anton)
    valid_ttf = (BUNDLED_FONTS_DIR / "Anton-Regular.ttf").read_bytes()
    r_ok = client.post(
        "/api/upload-font",
        files={"file": ("MyTestFont.ttf", valid_ttf, "font/ttf")},
    )
    assert r_ok.status_code == 200
    data = r_ok.json()
    fid = data["font_id"]
    assert data["source"] == "uploaded"
    assert "(Imported)" in data["name"]

    # Appears in /api/config
    cfg_fonts = client.get("/api/config").json()["fonts"]
    assert any(f["id"] == fid and f["source"] == "uploaded" for f in cfg_fonts)

    # Bundled fonts cannot be deleted
    assert client.delete("/api/fonts/Anton-Regular").status_code == 404

    # Path traversal rejected (FastAPI may normalize .. or reject with 400/404)
    assert client.delete("/api/fonts/..%2Fsecret").status_code in (400, 404)

    # Imported font can be deleted cleanly
    r_del = client.delete(f"/api/fonts/{fid}")
    assert r_del.status_code == 200
    assert r_del.json()["deleted"] == fid
    cfg_after = client.get("/api/config").json()["fonts"]
    assert not any(f["id"] == fid for f in cfg_after)


def test_overlapping_glyph_contours_merge_cleanly():
    for fid in ("Inter-Bold", "Roboto-Bold"):
        fp = resolve_font_path(fid)
        lay_tf = build_text_layout("tf", fp, font_size=0.38)
        assert len(lay_tf.polygons) == 2, f"{fid} 'tf' should merge overlapping crossbars into 2 polys, got {len(lay_tf.polygons)}"
        assert all(len(p.interiors) == 0 for p in lay_tf.polygons), f"{fid} 'tf' punched unexpected holes"

        lay_o = build_text_layout("o", fp, font_size=0.38)
        assert len(lay_o.polygons) == 1 and len(lay_o.polygons[0].interiors) == 1, f"{fid} 'o' lost counter hole"
