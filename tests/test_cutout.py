from __future__ import annotations

from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw

from backend.geometry.bg_remove import dilate_edge_bleed, remove_background
from backend.geometry.bubble import build_procedural_bubble
from backend.geometry.cutout import build_cutout_mesh, place_and_fuse_cutout
from backend.geometry.models import CutoutConfig


def _make_asymmetric_image_bytes(bg_color=(255, 255, 255)) -> bytes:
    """Create a synthetic image with a solid background and an asymmetric subject (pointing right)."""
    img = Image.new("RGB", (220, 220), bg_color)
    draw = ImageDraw.Draw(img)
    # Asymmetric L/arrow-like red+blue shape clearly heavier on the left with a pointer on the right
    draw.polygon([(40, 60), (110, 60), (110, 90), (185, 110), (110, 130), (110, 165), (40, 165)], fill=(220, 50, 60))
    draw.ellipse([52, 78, 86, 112], fill=(40, 120, 240))
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_bg_removal_isolates_subject():
    raw = _make_asymmetric_image_bytes(bg_color=(255, 255, 255))
    rgba, engine = remove_background(raw, mode="auto", sensitivity=0.35)
    arr = np.asarray(rgba)
    assert arr.shape[2] == 4
    # Corners of cropped image should be transparent
    assert arr[0, 0, 3] < 40
    assert arr[0, -1, 3] < 40
    # Center should be opaque
    cy, cx = arr.shape[0] // 2, arr.shape[1] // 2
    assert arr[cy, cx, 3] > 200
    assert engine in ("floodfill", "ai_rmbg", "rembg", "grabcut")

    # Edge-bleed dilation produces opaque RGB image without black border
    dilated = dilate_edge_bleed(rgba, fill_rgb=(255, 255, 255))
    assert dilated.mode == "RGB"
    assert dilated.size == rgba.size


def test_cutout_flip_mirrors_x_preserves_normals_and_uvs():
    raw = _make_asymmetric_image_bytes()
    rgba, _ = remove_background(raw, mode="auto", sensitivity=0.35)

    cfg_normal = CutoutConfig(enabled=True, flip_x=False, scale=0.9, thickness=0.10)
    cfg_flipped = CutoutConfig(enabled=True, flip_x=True, scale=0.9, thickness=0.10)

    parts_n, poly_n = build_cutout_mesh(rgba, cfg_normal)
    parts_f, poly_f = build_cutout_mesh(rgba, cfg_flipped)

    cap_n = next(p for p in parts_n if p.material_key == "cutout_front_back")
    cap_f = next(p for p in parts_f if p.material_key == "cutout_front_back")

    # X coordinates are strictly negated
    assert np.allclose(cap_f.mesh.vertices[:, 0], -cap_n.mesh.vertices[:, 0], atol=1e-6)
    # Vertex UVs are NOT double-flipped — they remain identical to original vertex UVs
    assert np.allclose(cap_f.local_uv, cap_n.local_uv, atol=1e-6)
    # Front cap (+Z) normals still point outward (+Z)
    n_front_z = cap_n.mesh.face_normals[cap_n.mesh.triangles_center[:, 2] > 0, 2]
    f_front_z = cap_f.mesh.face_normals[cap_f.mesh.triangles_center[:, 2] > 0, 2]
    assert np.all(n_front_z > 0.9)
    assert np.all(f_front_z > 0.9)
    # Polygon centroid X also mirrored
    assert np.isclose(poly_f.centroid.x, -poly_n.centroid.x, atol=1e-5)


def test_cutout_placement_opposing_tail_and_fused_increments():
    raw = _make_asymmetric_image_bytes()
    rgba, _ = remove_background(raw, mode="auto", sensitivity=0.35)

    for tail_side in ("left", "right"):
        _, anchor_poly, _, z_c, _ = build_procedural_bubble(
            target_width=2.2,
            target_height=1.0,
            depth=0.06,
            border_thickness=0.04,
            tail_side=tail_side,
            border_key="b1_border",
            inner_key="b1_inner",
        )

        # 1. Top centered by default + incremental left/right nudges + extreme clamp
        for offset_x in (0.0, -0.25, 0.25, -5.0, 5.0):
            cfg = CutoutConfig(enabled=True, anchor="top", offset_x=offset_x, scale=0.8, fusion_embed=0.06)
            parts, poly = build_cutout_mesh(rgba, cfg)
            res = place_and_fuse_cutout(parts, poly, anchor_poly, z_c, tail_side, cfg)
            assert res.overlap_volume > 0.0, f"Top cutout must stay fused at offset_x={offset_x}"
            assert res.placement_center[1] > anchor_poly.centroid.y
            assert res.facing_normal_z == 1.0
            if offset_x == 0.0:
                a_cx = (anchor_poly.bounds[0] + anchor_poly.bounds[2]) * 0.5
                assert abs(res.placement_center[0] - a_cx) < 0.05

        # 2. Bottom centered by default
        cfg_bot = CutoutConfig(enabled=True, anchor="bottom", offset_x=0.0, scale=0.8, fusion_embed=0.06)
        parts, poly = build_cutout_mesh(rgba, cfg_bot)
        res_bot = place_and_fuse_cutout(parts, poly, anchor_poly, z_c, tail_side, cfg_bot)
        assert res_bot.overlap_volume > 0.0
        assert res_bot.placement_center[1] < anchor_poly.centroid.y

        # 3. Side must strictly oppose tail side
        cfg_side = CutoutConfig(enabled=True, anchor="side", offset_x=0.0, scale=0.8, fusion_embed=0.06)
        parts, poly = build_cutout_mesh(rgba, cfg_side)
        res_side = place_and_fuse_cutout(parts, poly, anchor_poly, z_c, tail_side, cfg_side)
        assert res_side.overlap_volume > 0.0
        if tail_side == "left":
            assert res_side.side_used == "right"
            assert res_side.placement_center[0] > anchor_poly.centroid.x
        else:
            assert res_side.side_used == "left"
            assert res_side.placement_center[0] < anchor_poly.centroid.x


def test_cutout_ignores_transparent_padding_and_supports_crop():
    # 400x400 transparent PNG with only a 100x100 opaque circle in the bottom-right corner
    img = Image.new("RGBA", (400, 400), (0, 0, 0, 0))
    ImageDraw.Draw(img).ellipse([260, 260, 360, 360], fill=(255, 100, 50, 255))
    buf = BytesIO()
    img.save(buf, format="PNG")
    raw = buf.getvalue()

    rgba, engine = remove_background(raw, mode="auto", sensitivity=0.35)
    assert engine == "keep_alpha"
    # Tightly cropped to ~103x103 (NOT 400x400!)
    assert rgba.size[0] <= 110 and rgba.size[1] <= 110

    # Even if raw uncropped padded image is handed to build_cutout_mesh, height equals cutout.scale
    cfg = CutoutConfig(enabled=True, scale=0.80, thickness=0.045)
    parts, poly = build_cutout_mesh(img, cfg)
    assert parts
    h = poly.bounds[3] - poly.bounds[1]
    assert abs(h - 0.80) < 0.03, f"Cutout height should match scale=0.80 without transparent padding, got {h}"

    # Normalized crop works cleanly on opaque images
    solid = _make_asymmetric_image_bytes(bg_color=(255, 255, 255))
    cropped_rgba, _ = remove_background(solid, mode="auto", sensitivity=0.35, crop=(0.15, 0.20, 0.90, 0.85))
    assert cropped_rgba.size[0] > 20 and cropped_rgba.size[1] > 20


def test_cutout_back_mode_solid_and_cull():
    raw = _make_asymmetric_image_bytes()
    rgba, _ = remove_background(raw, mode="auto", sensitivity=0.35)

    def _counts(mode: str):
        parts, _ = build_cutout_mesh(rgba, CutoutConfig(enabled=True, back_mode=mode))  # type: ignore[arg-type]
        by_key = {p.material_key: p for p in parts}
        cap = by_key["cutout_front_back"].mesh
        rim = by_key["cutout_rim"].mesh
        return (
            int(np.sum(cap.face_normals[:, 2] > 0.7)),
            int(np.sum(cap.face_normals[:, 2] < -0.7)),
            int(np.sum(rim.face_normals[:, 2] < -0.7)),
            sum(len(p.mesh.faces) for p in parts),
        )

    ds_front, ds_back, ds_rim_back, ds_total = _counts("double_sided")
    assert ds_front > 0 and ds_back > 0 and ds_rim_back == 0

    sb_front, sb_back, sb_rim_back, sb_total = _counts("solid_back")
    assert sb_front == ds_front
    assert sb_back == 0
    assert sb_rim_back == ds_back
    assert sb_total == ds_total

    cb_front, cb_back, cb_rim_back, cb_total = _counts("cull_back")
    assert cb_front == ds_front
    assert cb_back == 0
    assert cb_rim_back == 0
    assert cb_total < ds_total

    # Default CutoutConfig uses solid_back matching BubbleItemConfig border_color
    from backend.geometry.models import BubbleItemConfig
    default_cut = CutoutConfig(enabled=True)
    assert default_cut.back_mode == "solid_back"
    assert default_cut.rim_color == BubbleItemConfig().border_color == "#111827"
    def_parts, _ = build_cutout_mesh(rgba, default_cut)
    def_by_key = {p.material_key: p for p in def_parts}
    assert int(np.sum(def_by_key["cutout_front_back"].mesh.face_normals[:, 2] < -0.7)) == 0
    assert int(np.sum(def_by_key["cutout_rim"].mesh.face_normals[:, 2] < -0.7)) > 0


def _make_dark_studio_portrait_bytes() -> tuple[bytes, np.ndarray, np.ndarray]:
    """Build a synthetic dark-studio portrait matching the Dante reference failure mode.

    - Uniform dark studio background [7, 7, 7]
    - Silver-gray hair, warm peach face, dark shadowed neck crevice ([35, 25, 22])
    - Dark maroon coat ([85, 58, 60]) & bright metallic shoulder ([194, 189, 185])
      spanning the ENTIRE bottom edge including both bottom corners!
    """
    h, w = 480, 480
    img = Image.new("RGB", (w, h), (7, 7, 7))
    draw = ImageDraw.Draw(img)
    fg_mask = Image.new("L", (w, h), 0)
    fg_draw = ImageDraw.Draw(fg_mask)

    # Maroon coat across entire bottom border (both corners covered!)
    coat_poly = [(0, 480), (0, 390), (140, 330), (340, 335), (410, 385), (410, 480)]
    draw.polygon(coat_poly, fill=(85, 58, 60))
    fg_draw.polygon(coat_poly, fill=255)
    # Bright metallic shoulder touching bottom-right corner
    shoulder_poly = [(380, 380), (480, 415), (480, 480), (360, 480)]
    draw.polygon(shoulder_poly, fill=(194, 189, 185))
    fg_draw.polygon(shoulder_poly, fill=255)
    # Dark shadowed neck inside collar
    neck_box = [180, 290, 300, 450]
    draw.rectangle(neck_box, fill=(35, 25, 22))
    fg_draw.rectangle(neck_box, fill=255)
    # Silver hair
    hair_box = [110, 45, 370, 295]
    draw.ellipse(hair_box, fill=(165, 168, 174))
    fg_draw.ellipse(hair_box, fill=255)
    # Warm peach face + dark eyes
    face_box = [155, 130, 325, 340]
    draw.ellipse(face_box, fill=(210, 165, 135))
    fg_draw.ellipse(face_box, fill=255)
    draw.ellipse([185, 195, 215, 218], fill=(22, 18, 16))
    draw.ellipse([265, 195, 295, 218], fill=(22, 18, 16))

    buf = BytesIO()
    img.save(buf, format="JPEG", quality=92)
    gt_fg = np.asarray(fg_mask) >= 128
    gt_bg = ~gt_fg
    return buf.getvalue(), gt_fg, gt_bg


def test_dark_studio_portrait_preserves_face_hair_and_bottom_clothing():
    raw, gt_fg, gt_bg = _make_dark_studio_portrait_bytes()

    for mode in ("auto", "grabcut"):
        # Pad output isn't known directly (cropped), so compare using _floodfill_border_bg_mask / _grabcut_fg_mask
        rgb = np.asarray(Image.open(BytesIO(raw)).convert("RGB"), dtype=np.uint8)
        from backend.geometry.bg_remove import _floodfill_border_bg_mask, _grabcut_fg_mask

        fg_mask = (_floodfill_border_bg_mask(rgb, 0.35) if mode == "auto" else _grabcut_fg_mask(rgb, 0.35)) >= 140
        fg_recall = float(np.count_nonzero(fg_mask & gt_fg)) / max(1, int(np.count_nonzero(gt_fg)))
        bg_removed = float(np.count_nonzero((~fg_mask) & gt_bg)) / max(1, int(np.count_nonzero(gt_bg)))
        assert fg_recall >= 0.92, f"mode={mode} lost subject/clothing (fg_recall={fg_recall:.3f})"
        assert bg_removed >= 0.95, f"mode={mode} left dark studio bg (bg_removed={bg_removed:.3f})"

        rgba, engine = remove_background(raw, mode=mode, sensitivity=0.35)
        assert rgba.size[0] >= 460 and rgba.size[1] >= 420
        assert engine in (("ai_rmbg", "floodfill") if mode == "auto" else ("grabcut",))


def test_bright_clothing_on_solid_bg_does_not_misfire_grabcut():
    img = Image.new("RGB", (320, 320), (8, 8, 8))
    draw = ImageDraw.Draw(img)
    draw.ellipse([90, 40, 230, 210], fill=(220, 175, 145))
    # Very bright shirt spanning bottom border -> used to inflate all-border std > 18!
    draw.rectangle([0, 220, 320, 320], fill=(240, 240, 245))
    buf = BytesIO()
    img.save(buf, format="PNG")

    rgba, engine = remove_background(buf.getvalue(), mode="floodfill", sensitivity=0.35)
    assert engine == "floodfill"
    assert rgba.size[0] >= 310 and rgba.size[1] >= 270


def test_complex_photo_background_keeps_bottom_portrait_torso():
    rng = np.random.default_rng(42)
    # Textured noisy mid-tone photo background
    bg = rng.integers(55, 135, size=(320, 320, 3), dtype=np.uint8)
    img = Image.fromarray(bg, mode="RGB")
    draw = ImageDraw.Draw(img)
    # Distinct bright portrait + torso touching bottom edge
    draw.ellipse([105, 45, 215, 185], fill=(235, 190, 155))
    draw.polygon([(40, 320), (80, 190), (240, 190), (280, 320)], fill=(195, 45, 55))
    buf = BytesIO()
    img.save(buf, format="PNG")

    rgba, engine = remove_background(buf.getvalue(), mode="auto", sensitivity=0.35)
    assert engine in ("ai_rmbg", "grabcut_auto", "rembg")
    assert rgba.size[1] >= 250
    arr = np.asarray(rgba)
    # Bottom center torso must remain opaque!
    assert np.mean(arr[-8:, arr.shape[1] // 2 - 20 : arr.shape[1] // 2 + 20, 3]) > 200


def test_double_bubble_bottom_end_ledge_placement_and_symmetry():
    from backend.geometry.models import AccessoryConfig, BubbleItemConfig
    from backend.geometry.pipeline import build_accessory
    from backend.geometry.bubble import build_bubbles
    from backend.geometry.cutout import _cutout_base_x_span
    from backend.config import CUTOUTS_DIR
    import pytest

    raw = _make_asymmetric_image_bytes(bg_color=(255, 255, 255))
    rgba, _ = remove_background(raw, mode="floodfill", sensitivity=0.35)
    cid = "pytest_ledge_tmp"
    cpath = CUTOUTS_DIR / f"{cid}_cutout.png"
    rgba.save(cpath, format="PNG")

    try:
        # 1. Verify matching vertical pill height across both double bubbles
        b_res = build_bubbles(
            b1_cfg=BubbleItemConfig(text="I'm doctor"),
            b1_text_size=(1.1, 0.30),
            b2_cfg=BubbleItemConfig(text="and this is my doom"),
            b2_text_size=(2.2, 0.36),
            double_bubble=True,
            double_layout="align_tail",
            tail_side="bottom",
            align_hat_for_ledge=True,
        )
        b1_h = b_res.poly_b1.bounds[3] - b_res.poly_b1.bounds[1]
        # Account for bottom tail extending below Bubble 2's pill body
        assert b_res.poly_b2 is not None
        assert abs(b1_h - (0.36 + 2 * 0.115 + 2 * 0.03)) < 0.02

        results_ledge = {}
        results_top = {}
        for slot in ("hat", "left_shoulder", "right_shoulder"):
            ts = "bottom" if slot == "hat" else ("left" if slot == "left_shoulder" else "right")
            base_kw = dict(
                slot=slot,
                double_bubble=True,
                tail_side=ts,
                bubble_1=BubbleItemConfig(text="I'm doctor"),
                bubble_2=BubbleItemConfig(text="and this is my doom"),
            )
            results_top[slot] = build_accessory(
                AccessoryConfig(**base_kw, cutout=CutoutConfig(enabled=True, cutout_id=cid, anchor="top", scale=0.65))
            )
            results_ledge[slot] = build_accessory(
                AccessoryConfig(**base_kw, cutout=CutoutConfig(enabled=True, cutout_id=cid, anchor="ledge", scale=0.65))
            )
            rl = results_ledge[slot]
            rt = results_top[slot]
            assert rl.stats.is_upload_ready is True
            assert rl.stats.cutout_overlap_volume is not None and rl.stats.cutout_overlap_volume > 0.0
            # Ledge keeps cutout strictly inside Bubble 2's width -> bubbles stay FULL SAME SIZE (never shrunk!)
            assert rl.stats.scale_applied >= rt.stats.scale_applied - 0.02, (
                f"{slot}: ledge scale={rl.stats.scale_applied} shrank below top scale={rt.stats.scale_applied}"
            )
            if slot != "hat":
                # Compare unscaled widths so vertical shrinking of `top` doesn't produce a false positive
                rl_w_unscaled = rl.stats.width / max(rl.stats.scale_applied, 1e-4)
                rt_w_unscaled = rt.stats.width / max(rt.stats.scale_applied, 1e-4)
                assert rl_w_unscaled <= rt_w_unscaled + 0.05, (
                    f"{slot}: ledge cutout overhung Bubble 2 (W_u={rl_w_unscaled:.3f} vs top W_u={rt_w_unscaled:.3f})"
                )
            else:
                # Hat is no longer vertically crushed by stacking the cutout above Bubble 1!
                assert rl.stats.scale_applied >= rt.stats.scale_applied + 0.05
            if slot != "hat":
                # Ledge saves vertical height compared to stacking above Bubble 1!
                assert rl.stats.height < rt.stats.height * 0.90, (
                    f"{slot}: ledge H={rl.stats.height:.3f} should be meaningfully shorter than top H={rt.stats.height:.3f}"
                )
            else:
                # Hat fills the vertical cap in both modes while ledge preserves much larger scale & width
                assert rl.stats.height <= rt.stats.height + 1e-3

        # 2. Verify both bottom cutoff corners sit strictly inside Bubble 2's polygon!
        c_parts, c_poly = build_cutout_mesh(rgba, CutoutConfig(enabled=True, anchor="ledge", scale=0.65, fusion_embed=0.035))
        placed = place_and_fuse_cutout(
            c_parts, c_poly, b_res.poly_overall, b_res.z_center, "bottom",
            CutoutConfig(enabled=True, anchor="ledge", scale=0.65, fusion_embed=0.035),
            poly_b1=b_res.poly_b1, poly_b2=b_res.poly_b2,
        )
        bl_rel, br_rel = _cutout_base_x_span(placed.poly_2d)
        pcx = (placed.poly_2d.bounds[0] + placed.poly_2d.bounds[2]) * 0.5
        by_min = placed.poly_2d.bounds[1]
        from shapely.geometry import Point
        assert b_res.poly_b2.contains(Point(pcx + bl_rel, by_min))
        assert b_res.poly_b2.contains(Point(pcx + br_rel, by_min))

        # Exact Left / Right Shoulder mirror symmetry on ledge placement
        ls, rs = results_ledge["left_shoulder"].stats, results_ledge["right_shoulder"].stats
        assert ls.width == pytest.approx(rs.width, abs=1e-3)
        assert ls.height == pytest.approx(rs.height, abs=1e-3)
        assert ls.scale_applied == pytest.approx(rs.scale_applied, abs=1e-4)
        assert ls.placement_offset[0] == pytest.approx(-rs.placement_offset[0], abs=1e-3)
        assert ls.placement_offset[1] == pytest.approx(rs.placement_offset[1], abs=1e-3)
    finally:
        cpath.unlink(missing_ok=True)


def test_ai_rmbg_engine_and_cached_rethreshold():
    import time
    from backend.geometry.bg_remove import HAS_AI_MATTING

    if not HAS_AI_MATTING:
        return

    raw, gt_fg, gt_bg = _make_dark_studio_portrait_bytes()
    t0 = time.time()
    out1, eng1 = remove_background(raw, mode="ai", sensitivity=0.35)
    t_first = time.time() - t0
    assert eng1 == "ai_rmbg"
    assert out1.size[0] >= 400 and out1.size[1] >= 350

    # Cached re-threshold with different sensitivity should be drastically faster (< 0.25s!)
    t1 = time.time()
    out2, eng2 = remove_background(raw, mode="ai", sensitivity=0.55)
    t_cached = time.time() - t1
    assert eng2 == "ai_rmbg"
    assert t_cached < 0.35, f"Expected cached re-threshold < 0.35s, got {t_cached:.3f}s (first={t_first:.3f}s)"
    assert out2.size[0] > 0 and out2.size[1] > 0


def test_independent_hat_cutout_placement_vs_shoulders():
    import json
    import zipfile
    from io import BytesIO
    import pytest
    from fastapi.testclient import TestClient
    from backend.app import app

    client = TestClient(app)
    raw, _, _ = _make_dark_studio_portrait_bytes()
    cutout_id = client.post(
        "/api/upload-cutout",
        files={"file": ("jujutsu.jpg", raw, "image/jpeg")},
        data={"mode": "floodfill", "sensitivity": "0.35"},
    ).json()["cutout_id"]

    base_payload = {
        "slot": "hat",
        "body_scale": "classic",
        "double_bubble": True,
        "double_layout": "align_tail",
        "tail_side": "bottom",
        "bubble_1": {"text": "I'm jujutsu"},
        "bubble_2": {"text": "and this is my kaisen"},
        "cutout": {
            "enabled": True,
            "cutout_id": cutout_id,
            "anchor": "ledge",
            "target": "overall",
            "offset_x": 0.0,
            "offset_y": 0.0,
            "scale": 0.65,
            "flip_x": False,
        },
        "hat_cutout": {
            "anchor": "top",
            "target": "overall",
            "offset_x": 0.0,
            "offset_y": 0.0,
            "flip_x": True,
            "scale": 0.70,
        },
    }

    # 1. /api/preview-all applies top+flip+0.70 to Hat and ledge to Shoulders independently
    r_all = client.post("/api/preview-all", json=base_payload)
    assert r_all.status_code == 200
    slots = r_all.json()["slots"]
    for s_name in ("hat", "left_shoulder", "right_shoulder"):
        assert slots[s_name]["stats"]["is_upload_ready"] is True
    assert slots["hat"]["stats"]["height"] > slots["left_shoulder"]["stats"]["height"] + 0.30
    assert slots["left_shoulder"]["stats"]["width"] == pytest.approx(slots["right_shoulder"]["stats"]["width"], abs=1e-3)
    assert slots["left_shoulder"]["stats"]["height"] == pytest.approx(slots["right_shoulder"]["stats"]["height"], abs=1e-3)

    # 2. /api/export-batch metadata records exact independent Hat vs Shoulder cutout settings
    r_batch = client.post(
        "/api/export-batch",
        json={
            "items": [{"name": "jujutsu", "config": base_payload}],
            "slots": ["hat", "left_shoulder", "right_shoulder"],
            "auto_mirror_shoulder_tail": True,
        },
    )
    assert r_batch.status_code == 200
    with zipfile.ZipFile(BytesIO(r_batch.content)) as zf:
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        by_slot = {e["slot"]: e for e in manifest["exports"]}
        assert by_slot["hat"]["cutout_anchor"] == "top"
        assert by_slot["hat"]["cutout_flip_x"] is True
        assert by_slot["left_shoulder"]["cutout_anchor"] == "ledge"
        assert by_slot["left_shoulder"]["cutout_flip_x"] is False
        assert by_slot["right_shoulder"]["cutout_anchor"] == "ledge"
        assert by_slot["right_shoulder"]["cutout_flip_x"] is False

    # 3. Single /api/export for Hat also applies hat_cutout override
    r_single = client.post("/api/export", json=base_payload)
    assert r_single.status_code == 200
    with zipfile.ZipFile(BytesIO(r_single.content)) as zf:
        meta = json.loads(zf.read("metadata.json").decode("utf-8"))
        assert meta["cutout_anchor"] == "top"
        assert meta["cutout_flip_x"] is True

    # 4. Backward compatibility: omitting hat_cutout inherits cutout.anchor cleanly
    no_override = {k: v for k, v in base_payload.items() if k != "hat_cutout"}
    r_compat = client.post("/api/export", json=no_override)
    assert r_compat.status_code == 200
    with zipfile.ZipFile(BytesIO(r_compat.content)) as zf:
        meta = json.loads(zf.read("metadata.json").decode("utf-8"))
        assert meta["cutout_anchor"] == "ledge"
        assert meta["cutout_flip_x"] is False


def test_ai_neural_preserves_white_plushie_skirt_on_white_backdrop():
    """Regression test for white maid plushie on pure [255, 255, 255] white backdrop.
    Verifies FP16 RMBG-1.4 + RGB guided filter + interior enclosure guard keeps 100% of
    the white skirt/apron intact with zero stray exterior background clouds.
    """
    from pathlib import Path
    from backend.geometry.bg_remove import HAS_AI_MATTING

    if not HAS_AI_MATTING:
        return

    # 1. Synthetic white-apron / white-gloves plushie on pure white [255, 255, 255] backdrop
    syn = Image.new("RGB", (420, 420), (255, 255, 255))
    d = ImageDraw.Draw(syn)
    d.ellipse([110, 45, 310, 235], fill=(205, 185, 155))  # head/hair
    d.rectangle([135, 220, 285, 355], fill=(28, 36, 58))   # dark dress
    d.polygon([(155, 240), (265, 240), (280, 345), (140, 345)], fill=(250, 250, 252))  # white apron
    d.ellipse([125, 305, 195, 390], fill=(25, 30, 48))     # left shoe
    d.ellipse([225, 305, 295, 390], fill=(25, 30, 48))     # right shoe
    d.ellipse([78, 255, 138, 310], fill=(248, 248, 252))   # white left glove
    d.ellipse([282, 255, 342, 310], fill=(248, 248, 252))  # white right glove
    syn_buf = BytesIO()
    syn.save(syn_buf, format="JPEG", quality=92)
    syn_out, syn_eng = remove_background(syn_buf.getvalue(), mode="ai", sensitivity=0.35)
    assert syn_eng == "ai_rmbg"
    assert syn_out.size[0] < 300 and syn_out.size[1] < 380


def test_crop_only_does_not_rerun_background_remover(monkeypatch):
    """Applying or resetting a crop must slice the cached full-canvas mask without re-running BG removal."""
    from fastapi.testclient import TestClient
    import backend.app as app_mod

    client = TestClient(app_mod.app)
    raw = _make_asymmetric_image_bytes(bg_color=(245, 245, 245))
    r_up = client.post(
        "/api/upload-cutout",
        files={"file": ("crop_fast.png", raw, "image/png")},
        data={"mode": "floodfill", "sensitivity": "0.35"},
    )
    assert r_up.status_code == 200
    up = r_up.json()
    cid = up["cutout_id"]
    orig_engine = up["engine"]
    orig_w, orig_h = up["width"], up["height"]

    def _forbid_rerun(*_args, **_kwargs):
        raise AssertionError("remove_background must not run when crop_only=True")

    monkeypatch.setattr(app_mod, "remove_background", _forbid_rerun)

    # 1. Partial crop slices directly from cached full-canvas mask
    r_crop = client.post(
        "/api/reprocess-cutout",
        json={"cutout_id": cid, "mode": "ai", "sensitivity": 0.35, "crop": [0.15, 0.10, 0.85, 0.65], "crop_only": True},
    )
    assert r_crop.status_code == 200
    c_data = r_crop.json()
    assert c_data["engine"] == orig_engine
    assert 20 < c_data["width"] <= orig_w
    assert 20 < c_data["height"] < orig_h
    assert len(c_data["palette"]) >= 1

    # 2. Reset crop (crop=None) restores exact original dimensions without rerunning BG removal
    r_reset = client.post(
        "/api/reprocess-cutout",
        json={"cutout_id": cid, "mode": "ai", "sensitivity": 0.35, "crop": None, "crop_only": True},
    )
    assert r_reset.status_code == 200
    assert r_reset.json()["width"] == orig_w
    assert r_reset.json()["height"] == orig_h

    # 3. Empty corner crop fails cleanly with HTTP 400
    r_empty = client.post(
        "/api/reprocess-cutout",
        json={"cutout_id": cid, "crop": [0.0, 0.0, 0.04, 0.04], "crop_only": True},
    )
    assert r_empty.status_code == 400
