from __future__ import annotations

import json
import re
import struct
import zipfile
from io import BytesIO

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from backend.app import app
from backend.config import ATLAS_SIZE, MAX_TRIANGLES, get_slot_bounds
from backend.geometry.atlas import SWATCH_KEYS, _swatch_rect
from backend.geometry.models import AccessoryConfig, BubbleItemConfig, CutoutConfig
from backend.geometry.pipeline import build_accessory


def _make_sample_cutout_png() -> bytes:
    img = Image.new("RGB", (200, 200), (240, 240, 240))
    d = ImageDraw.Draw(img)
    d.ellipse([40, 35, 160, 165], fill=(50, 160, 250))
    d.polygon([(120, 70), (175, 100), (120, 130)], fill=(250, 90, 60))
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@pytest.mark.parametrize("slot", ["hat", "left_shoulder", "right_shoulder"])
@pytest.mark.parametrize("body_scale", ["classic", "normal"])
def test_pipeline_respects_official_roblox_bounds(slot: str, body_scale: str):
    cfg = AccessoryConfig(
        slot=slot,  # type: ignore[arg-type]
        body_scale=body_scale,  # type: ignore[arg-type]
        double_bubble=True,
        double_layout="staggered",
        auto_scale_to_fit=True,
        bubble_1=BubbleItemConfig(text="Super Long Top Text!"),
        bubble_2=BubbleItemConfig(text="Roblox UGC Ready!"),
    )
    res = build_accessory(cfg)
    max_w, max_h, max_d = get_slot_bounds(slot, body_scale)

    assert res.stats.within_bounds is True
    assert res.stats.within_tri_budget is True
    assert res.stats.is_upload_ready is True
    assert res.stats.width <= max_w
    assert res.stats.height <= max_h
    assert res.stats.depth <= max_d
    assert res.stats.triangles <= MAX_TRIANGLES
    assert res.atlas_image.size == (ATLAS_SIZE, ATLAS_SIZE)

    # Centered strictly at (0, 0, 0) for immediate Roblox Studio export
    center = (res.mesh.vertices.min(axis=0) + res.mesh.vertices.max(axis=0)) * 0.5
    assert np.allclose(center, [0.0, 0.0, 0.0], atol=1e-4)

    # Placed bounds fit strictly inside exact Attachment-centered official Roblox box
    po = res.stats.placement_offset
    assert abs(po[0]) + res.stats.width * 0.5 <= max_w * 0.5 + 1e-3
    assert abs(po[1]) + res.stats.height * 0.5 <= max_h * 0.5 + 1e-3
    assert abs(po[2]) + res.stats.depth * 0.5 <= max_d * 0.5 + 1e-3

    # Verify clearance & tail-height (Head_Geo middle 4.540 - 10% of 1.203 = 4.420) on Classic scale
    if body_scale == "classic":
        from backend.config import R6_ATTACHMENTS
        ax, ay, _ = R6_ATTACHMENTS[slot]["position"]
        if slot == "hat":
            world_bottom = ay + po[1] - res.stats.height * 0.5
            assert world_bottom >= ay + cfg.hat_clearance_y - 0.02
        elif slot == "left_shoulder":
            world_left = ax + po[0] - res.stats.width * 0.5
            world_tail_y = ay + po[1] - res.stats.height * 0.5
            assert world_left >= cfg.shoulder_gap_x - 0.01
            assert 4.420 - 0.25 <= world_tail_y <= 4.420 + 0.02
        elif slot == "right_shoulder":
            world_right = ax + po[0] + res.stats.width * 0.5
            world_tail_y = ay + po[1] - res.stats.height * 0.5
            assert world_right <= -cfg.shoulder_gap_x + 0.01
            assert 4.420 - 0.25 <= world_tail_y <= 4.420 + 0.02

    # UVs strictly in [0, 1]
    uvs = np.asarray(res.mesh.visual.uv)
    assert np.all(uvs >= 0.0) and np.all(uvs <= 1.0)

    # Test defaults reflect wafer-thin text & 10% tighter hair gap
    assert cfg.bubble_1.text_depth == 0.005
    assert cfg.hat_clearance_y == 0.40
    assert cfg.shoulder_gap_x == 0.94
    assert cfg.double_gap_y == 0.040
    assert res.stats.depth <= 0.072
    assert res.stats.triangles <= 3000  # Keeps >= 1,000 tris headroom for image cutouts!

    obj_str, mtl_str, png_bytes, meta = res.export_roblox_obj_bundle()
    assert "mtllib accessory.mtl" in obj_str
    assert "usemtl material_0" in obj_str
    assert "s 1" in obj_str  # auto-smooth normals enabled
    assert "map_Kd texture.png" in mtl_str
    assert len(png_bytes) > 100
    assert meta["is_upload_ready"] is True
    assert meta["baked_world_position"] is True

    # Default exported OBJ vertices are baked at avatar world coordinates while preserving exact size
    from backend.config import R6_ATTACHMENTS
    att_pos = R6_ATTACHMENTS[slot]["position"]
    expected_origin = [att_pos[0] + po[0], att_pos[1] + po[1], att_pos[2] + po[2]]
    assert np.allclose(meta["export_origin"], expected_origin, atol=1e-4)

    v_lines = [l for l in obj_str.splitlines() if l.startswith("v ")]
    v_arr = np.array([[float(x) for x in l.split()[1:4]] for l in v_lines])
    v_center = (v_arr.min(axis=0) + v_arr.max(axis=0)) * 0.5
    v_ext = v_arr.max(axis=0) - v_arr.min(axis=0)
    assert np.allclose(v_center, expected_origin, atol=1e-4)
    assert np.allclose(v_ext, [res.stats.width, res.stats.height, res.stats.depth], atol=1e-3)

    # Preview mesh itself must remain centered at (0, 0, 0) (never mutated in place)
    preview_center = (res.mesh.vertices.min(axis=0) + res.mesh.vertices.max(axis=0)) * 0.5
    assert np.allclose(preview_center, [0.0, 0.0, 0.0], atol=1e-4)

    if body_scale == "classic":
        if slot == "hat":
            assert float(v_arr[:, 1].min()) > 5.14
        elif slot == "left_shoulder":
            assert float(v_center[0]) > 0.0
            assert float(v_arr[:, 1].min()) > 4.1
        elif slot == "right_shoulder":
            assert float(v_center[0]) < 0.0
            assert float(v_arr[:, 1].min()) > 4.1

    # Opt-out bake_world_position=False still exports centered at [0, 0, 0]
    obj_local, _, _, meta_local = res.export_roblox_obj_bundle(bake_world_position=False)
    assert meta_local["baked_world_position"] is False
    assert meta_local["export_origin"] == [0.0, 0.0, 0.0]
    v_local = np.array([[float(x) for x in l.split()[1:4]] for l in obj_local.splitlines() if l.startswith("v ")])
    assert np.allclose((v_local.min(axis=0) + v_local.max(axis=0)) * 0.5, [0.0, 0.0, 0.0], atol=1e-4)

    # Verify all exported auto-smooth normals are finite unit vectors
    vn_lines = [l for l in obj_str.splitlines() if l.startswith("vn ")]
    assert len(vn_lines) >= 6
    vn_arr = np.array([[float(x) for x in l.split()[1:4]] for l in vn_lines])
    assert np.all(np.isfinite(vn_arr))
    norms = np.linalg.norm(vn_arr, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-3)


def test_long_double_bubble_stays_under_3k_budget_for_cutout_headroom():
    cfg = AccessoryConfig(
        double_bubble=True,
        double_layout="align_tail",
        tail_side="left",
        bubble_1=BubbleItemConfig(text="Hey, it's me", border_thickness=0.0),
        bubble_2=BubbleItemConfig(text="It's P. diddy! Ask me anything!", border_thickness=0.0),
    )
    res = build_accessory(cfg)
    assert res.stats.triangles <= 3000, f"Expected <= 3000 tris for cutout headroom, got {res.stats.triangles}"
    assert res.stats.is_upload_ready is True
    assert res.stats.depth <= 0.075
    # Verify smooth GLB export succeeds cleanly
    glb = res.export_glb_bytes()
    assert len(glb) > 1000


def test_hat_uses_own_wide_box_independently_of_shoulders():
    client = TestClient(app)
    r = client.post(
        "/api/preview-all",
        json={
            "double_bubble": False,
            "tail_side": "bottom",
            "layout_mode": "wide",
            "bubble_1": {"text": "Darling. Darling. Darling"},
        },
    )
    assert r.status_code == 200
    slots = r.json()["slots"]
    hat_st = slots["hat"]["stats"]
    ls_st = slots["left_shoulder"]["stats"]
    rs_st = slots["right_shoulder"]["stats"]

    # Hat uses its own wide 3.00 box independently of shoulders
    assert hat_st["width"] > 2.4
    assert hat_st["height"] < 0.90
    assert hat_st["scale_applied"] >= 0.80

    # Shoulders ALSO stay sleek single-line horizontal pills using the full 2.06 Classic R6 box!
    for st in (ls_st, rs_st):
        assert st["width"] >= 1.95, f"Shoulder should fill corrected 2.06 box horizontally: {st['width']}"
        assert st["height"] < 0.45, f"Shoulder should remain sleek 1-line pill height: {st['height']}"
        assert st["width"] / st["height"] > 3.5, "Shoulder must keep wide pill aspect ratio like Hat"
        assert st["scale_applied"] >= 0.50
        assert st["within_bounds"] is True
        assert st["is_upload_ready"] is True
        assert st["triangles"] <= 3000

    # Ultra-long sentence (>50 chars) wraps cleanly onto 2 lines when 1-line shrink would drop below floor
    r_long = client.post(
        "/api/preview-all",
        json={
            "double_bubble": False,
            "tail_side": "bottom",
            "bubble_1": {"text": "This is a really super ultra long sentence for testing"},
        },
    )
    assert r_long.status_code == 200
    ls_long = r_long.json()["slots"]["left_shoulder"]["stats"]
    assert ls_long["within_bounds"] is True
    assert ls_long["is_upload_ready"] is True
    assert ls_long["triangles"] <= 3000


def test_cutout_resize_auto_adjusts_ugc_within_bounds_and_clearance():
    client = TestClient(app)
    img_bytes = _make_sample_cutout_png()
    cutout_id = client.post(
        "/api/upload-cutout",
        files={"file": ("badge.png", img_bytes, "image/png")},
        data={"mode": "auto", "sensitivity": "0.35"},
    ).json()["cutout_id"]

    # Oversized cutout (scale=2.0) must automatically scale the whole UGC to stay inside exact box + clearance
    r = client.post(
        "/api/preview-all",
        json={
            "double_bubble": True,
            "bubble_1": {"text": "Top!"},
            "bubble_2": {"text": "Bottom!"},
            "cutout": {
                "enabled": True,
                "cutout_id": cutout_id,
                "anchor": "top",
                "scale": 2.0,
            },
        },
    )
    assert r.status_code == 200
    slots = r.json()["slots"]
    for slot_name in ("hat", "left_shoulder", "right_shoulder"):
        st = slots[slot_name]["stats"]
        assert st["within_bounds"] is True
        assert st["is_upload_ready"] is True
        assert st["scale_applied"] < 1.0  # whole UGC auto-adjusted down to fit!
        po = st["placement_offset"]
        assert abs(po[0]) + st["width"] * 0.5 <= st["max_width"] * 0.5 + 1e-3
        assert abs(po[1]) + st["height"] * 0.5 <= st["max_height"] * 0.5 + 1e-3


def test_api_end_to_end_and_batch_zip():
    client = TestClient(app)

    # 1. Config endpoint
    r = client.get("/api/config")
    assert r.status_code == 200
    cfg_data = r.json()
    assert "hat" in cfg_data["bounds"]["classic"]
    assert len(cfg_data["fonts"]) >= 1

    # 2. Upload cutout image with auto BG removal
    img_bytes = _make_sample_cutout_png()
    r = client.post(
        "/api/upload-cutout",
        files={"file": ("star.png", img_bytes, "image/png")},
        data={"mode": "auto", "sensitivity": "0.35"},
    )
    assert r.status_code == 200
    cut_info = r.json()
    cutout_id = cut_info["cutout_id"]
    assert cutout_id

    # 2b. Original cutout image endpoint & non-destructive crop reprocess
    r_orig = client.get(f"/api/cutout-original/{cutout_id}")
    assert r_orig.status_code == 200
    assert r_orig.headers["content-type"] == "image/png"

    r_crop = client.post(
        "/api/reprocess-cutout",
        json={"cutout_id": cutout_id, "mode": "auto", "sensitivity": 0.35, "crop": [0.1, 0.1, 0.9, 0.9]},
    )
    assert r_crop.status_code == 200
    assert r_crop.json()["width"] > 20

    # 2c. Non-PNG image upload (JPEG) is automatically converted to lossless PNG
    jpg_buf = BytesIO()
    Image.open(BytesIO(img_bytes)).convert("RGB").save(jpg_buf, format="JPEG", quality=92)
    r_jpg = client.post(
        "/api/upload-cutout",
        files={"file": ("photo.jpg", jpg_buf.getvalue(), "image/jpeg")},
        data={"mode": "auto", "sensitivity": "0.35"},
    )
    assert r_jpg.status_code == 200
    jpg_info = r_jpg.json()
    assert jpg_info["original_format"] == "JPEG"
    assert jpg_info["converted_to_png"] is True
    assert client.get(f"/api/cutout-original/{jpg_info['cutout_id']}").headers["content-type"] == "image/png"

    # 3. Preview endpoint with double bubble + fused flipped cutout (halved thickness check)
    acc_cfg = {
        "slot": "hat",
        "body_scale": "classic",
        "double_bubble": True,
        "double_layout": "stacked",
        "tail_side": "bottom",
        "bubble_1": {"text": "Top Line"},
        "bubble_2": {"text": "Bottom Line"},
        "cutout": {
            "enabled": True,
            "cutout_id": cutout_id,
            "anchor": "side",
            "target": "overall",
            "offset_x": -0.05,
            "scale": 0.55,
            "flip_x": True,
        },
    }
    r = client.post("/api/preview", json=acc_cfg)
    assert r.status_code == 200
    prev = r.json()
    assert prev["stats"]["is_upload_ready"] is True
    assert prev["stats"]["triangles"] <= MAX_TRIANGLES
    assert prev["stats"]["depth"] <= 0.10, "Default UGC thickness should be sleek (halved)"
    assert len(prev["glb_base64"]) > 200

    # 3b. Preview-all endpoint builds all 3 slots simultaneously (Hat=bottom, Shoulders mirrored inward)
    r_all = client.post("/api/preview-all", json={**acc_cfg, "auto_mirror_shoulder_tail": True})
    assert r_all.status_code == 200
    all_slots = r_all.json()["slots"]
    assert set(all_slots.keys()) == {"left_shoulder", "hat", "right_shoulder"}
    assert all_slots["left_shoulder"]["stats"]["tail_side"] == "left"
    assert all_slots["right_shoulder"]["stats"]["tail_side"] == "right"
    assert all_slots["hat"]["stats"]["tail_side"] == "bottom"
    for s_name, s_val in all_slots.items():
        assert s_val["stats"]["is_upload_ready"] is True, f"{s_name} should be upload ready"
        assert s_val["stats"]["triangles"] <= MAX_TRIANGLES
        assert len(s_val["glb_base64"]) > 200

    # 4. Single export flat ZIP: unzip -> .obj, .mtl, .png, metadata.json directly at root
    r = client.post("/api/export", json=acc_cfg)
    assert r.status_code == 200
    assert r.headers["content-type"] == "application/zip"
    assert 'filename="top_line_hat.zip"' in r.headers["content-disposition"]
    with zipfile.ZipFile(BytesIO(r.content)) as zf:
        names = set(zf.namelist())
        assert all("/" not in n for n in names)
        assert not any(n.endswith(".zip") for n in names)
        assert {
            "top_line_hat.obj",
            "top_line_hat.mtl",
            "top_line_hat.png",
            "metadata.json",
        } == names

    # 5. Batch multi-slot flat ZIP export: unzip -> all OBJs + MTLs + PNGs directly at root (no nested zips, no subfolders)
    batch_req = {
        "items": [
            {"name": "Greeting One", "config": acc_cfg},
            {
                "name": "Greeting Two",
                "config": {
                    **acc_cfg,
                    "double_bubble": False,
                    "bubble_1": {"text": "GG WP!"},
                },
            },
        ],
        "slots": ["hat", "left_shoulder", "right_shoulder"],
        "auto_mirror_shoulder_tail": True,
    }
    r = client.post("/api/export-batch", json=batch_req)
    assert r.status_code == 200
    assert 'filename="roblox_ugc_batch.zip"' in r.headers["content-disposition"]
    with zipfile.ZipFile(BytesIO(r.content)) as zf:
        names = set(zf.namelist())
        assert "manifest.json" in names
        assert all("/" not in n for n in names)
        assert not any(n.endswith(".zip") for n in names)
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        assert manifest["total_exports"] == 6
        assert manifest["all_upload_ready"] is True

        # Verify corrected front-facing shoulder tail auto-mirroring + downward Hat tail
        by_stem = {e["file_stem"]: e for e in manifest["exports"]}
        assert by_stem["greeting_one_left_shoulder"]["tail_side"] == "left"
        assert by_stem["greeting_one_right_shoulder"]["tail_side"] == "right"
        assert by_stem["greeting_one_hat"]["tail_side"] == "bottom"

        for stem, entry in by_stem.items():
            assert entry["obj"] == f"{stem}.obj"
            assert entry["mtl"] == f"{stem}.mtl"
            assert entry["texture"] == f"{stem}.png"
            assert f"{stem}.obj" in names
            assert f"{stem}.mtl" in names
            assert f"{stem}.png" in names


def test_color_accuracy_glb_material_and_atlas_pixels():
    cfg = AccessoryConfig(
        slot="hat",
        body_scale="classic",
        bubble_1=BubbleItemConfig(
            text="Color!",
            border_color="#111827",
            inner_color="#db828a",
            text_color="#ffffff",
        ),
    )
    res = build_accessory(cfg)

    # 1. Inspect exported binary GLB JSON chunk
    glb_bytes = res.export_glb_bytes()
    json_len = struct.unpack_from("<I", glb_bytes, 12)[0]
    glb_json = json.loads(glb_bytes[20 : 20 + json_len].decode("utf-8"))
    assert len(glb_json.get("images", [])) == 1
    pbr = glb_json["materials"][0]["pbrMetallicRoughness"]
    assert pbr["baseColorFactor"] == [1.0, 1.0, 1.0, 1.0]
    assert pbr["metallicFactor"] == 0.0

    # 2. Verify atlas swatch tile center pixels match exact requested RGB values
    atlas = res.atlas_image
    expected = {
        "b1_border": (17, 24, 39),
        "b1_inner": (219, 130, 138),
        "b1_text": (255, 255, 255),
    }
    for key, exp_rgb in expected.items():
        idx = SWATCH_KEYS.index(key)
        rx0, ry0, rx1, ry1 = _swatch_rect(idx, atlas_size=atlas.size[0])
        cx, cy = (rx0 + rx1) // 2, (ry0 + ry1) // 2
        assert atlas.getpixel((cx, cy)) == exp_rgb

    # 3. Verify MTL diffuse factor is strictly white (no darkening)
    _obj_str, mtl_str, _png_bytes, _meta = res.export_roblox_obj_bundle()
    assert "Kd 1.000 1.000 1.000" in mtl_str


def test_cutout_palette_extraction_returns_exact_opaque_colors():
    client = TestClient(app)
    img_bytes = _make_sample_cutout_png()

    r_up = client.post(
        "/api/upload-cutout",
        files={"file": ("palette_test.png", img_bytes, "image/png")},
        data={"mode": "auto", "sensitivity": "0.35"},
    )
    assert r_up.status_code == 200
    up_data = r_up.json()
    pal = up_data.get("palette")
    assert isinstance(pal, list) and len(pal) >= 2
    assert all(re.fullmatch(r"#[0-9a-f]{6}", c) for c in pal)

    def _hex_to_rgb(h: str) -> tuple[int, int, int]:
        return (int(h[1:3], 16), int(h[3:5], 16), int(h[5:7], 16))

    def _dist(a: tuple[int, int, int], b: tuple[int, int, int]) -> float:
        return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2) ** 0.5

    rgb_pal = [_hex_to_rgb(c) for c in pal]
    assert any(_dist(c, (50, 160, 250)) <= 25.0 for c in rgb_pal), f"Blue missing in {pal}"
    assert any(_dist(c, (250, 90, 60)) <= 25.0 for c in rgb_pal), f"Orange missing in {pal}"
    # Removed background gray (240, 240, 240) should not be the dominant first color
    assert _dist(rgb_pal[0], (240, 240, 240)) > 25.0, f"Background gray dominated palette: {pal}"

    r_re = client.post(
        "/api/reprocess-cutout",
        json={"cutout_id": up_data["cutout_id"], "mode": "auto", "sensitivity": 0.35, "crop": [0.1, 0.1, 0.9, 0.9]},
    )
    assert r_re.status_code == 200
    re_pal = r_re.json().get("palette")
    assert isinstance(re_pal, list) and len(re_pal) >= 2
    assert all(re.fullmatch(r"#[0-9a-f]{6}", c) for c in re_pal)


def test_pwa_manifest_service_worker_and_offline_vendor_three():
    client = TestClient(app)

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_man = client.get("/manifest.webmanifest")
    assert r_man.status_code == 200
    manifest = r_man.json()
    assert manifest["display"] == "standalone"
    assert manifest["start_url"] == "/"
    assert len(manifest["icons"]) >= 2
    for icon in manifest["icons"]:
        ri = client.get(icon["src"])
        assert ri.status_code == 200, f"Manifest icon missing: {icon['src']}"

    r_sw = client.get("/sw.js")
    assert r_sw.status_code == 200
    assert r_sw.headers.get("service-worker-allowed") == "/"
    assert "three.core.js" not in r_sw.text

    r_root = client.get("/")
    assert r_root.status_code == 200
    assert "cdn.jsdelivr.net" not in r_root.text
    assert 'rel="manifest"' in r_root.text

    for mod_path in (
        "/static/vendor/three/build/three.module.js",
        "/static/vendor/three/examples/jsm/controls/OrbitControls.js",
        "/static/vendor/three/examples/jsm/loaders/GLTFLoader.js",
        "/static/vendor/three/examples/jsm/loaders/FBXLoader.js",
        "/static/vendor/three/examples/jsm/utils/BufferGeometryUtils.js",
        "/static/vendor/three/examples/jsm/libs/fflate.module.js",
        "/static/vendor/three/examples/jsm/curves/NURBSCurve.js",
        "/static/vendor/three/examples/jsm/curves/NURBSUtils.js",
    ):
        rm = client.get(mod_path)
        assert rm.status_code == 200, f"Missing vendored Three.js module: {mod_path}"


@pytest.mark.parametrize("body_scale", ["classic", "normal"])
@pytest.mark.parametrize("double_bubble", [False, True])
@pytest.mark.parametrize("font_size", [0.24, 0.28])
def test_left_and_right_shoulders_are_exact_mirror_parallels(
    body_scale: str, double_bubble: bool, font_size: float
):
    client = TestClient(app)
    r = client.post(
        "/api/preview-all",
        json={
            "body_scale": body_scale,
            "double_bubble": double_bubble,
            "tail_side": "bottom",
            "bubble_1": {"text": "darling darling darling", "font_size": font_size},
            "bubble_2": {"text": "World!", "font_size": font_size},
        },
    )
    assert r.status_code == 200
    slots = r.json()["slots"]
    ls_st = slots["left_shoulder"]["stats"]
    rs_st = slots["right_shoulder"]["stats"]

    assert ls_st["avail_width"] == pytest.approx(rs_st["avail_width"], abs=1e-4)
    assert ls_st["avail_height"] == pytest.approx(rs_st["avail_height"], abs=1e-4)
    assert ls_st["width"] == pytest.approx(rs_st["width"], abs=1e-3)
    assert ls_st["height"] == pytest.approx(rs_st["height"], abs=1e-3)
    assert ls_st["scale_applied"] == pytest.approx(rs_st["scale_applied"], abs=1e-4)
    assert ls_st["placement_offset"][0] == pytest.approx(-rs_st["placement_offset"][0], abs=1e-3)
    assert ls_st["placement_offset"][1] == pytest.approx(rs_st["placement_offset"][1], abs=1e-3)


def test_independent_text_width_and_height_scaling():
    from backend.config import resolve_font_path
    from backend.geometry.text3d import build_text_layout

    fp = resolve_font_path(None)
    base = build_text_layout("Hello!", fp, font_size=0.24, text_scale_x=1.0, text_scale_y=1.0)
    wide = build_text_layout("Hello!", fp, font_size=0.24, text_scale_x=1.6, text_scale_y=1.0)
    tall = build_text_layout("Hello!", fp, font_size=0.24, text_scale_x=1.0, text_scale_y=1.6)

    assert wide.width == pytest.approx(base.width * 1.6, rel=0.02)
    assert wide.height == pytest.approx(base.height, rel=0.02)
    assert tall.height == pytest.approx(base.height * 1.6, rel=0.02)
    assert tall.width == pytest.approx(base.width, rel=0.02)

    client = TestClient(app)
    r = client.post(
        "/api/preview-all",
        json={
            "bubble_1": {"text": "Hello!", "font_size": 0.24, "text_scale_x": 1.6, "text_scale_y": 0.8},
        },
    )
    assert r.status_code == 200
    for s_name in ("hat", "left_shoulder", "right_shoulder"):
        assert r.json()["slots"][s_name]["stats"]["is_upload_ready"] is True


@pytest.mark.parametrize("slot", ["hat", "left_shoulder", "right_shoulder"])
@pytest.mark.parametrize("body_scale", ["classic", "normal"])
def test_strict_9999_bounding_box_cap_across_all_axes(slot: str, body_scale: str):
    from backend.config import BOUNDING_BOX_USAGE_RATIO, R6_ATTACHMENTS

    cfg = AccessoryConfig(
        slot=slot,  # type: ignore[arg-type]
        body_scale=body_scale,  # type: ignore[arg-type]
        double_bubble=True,
        auto_scale_to_fit=True,
        bubble_1=BubbleItemConfig(text="HUGE TEXT!", font_size=0.90, text_scale_x=2.2, text_scale_y=2.2, bubble_depth=0.30),
        bubble_2=BubbleItemConfig(text="STRETCHED!", font_size=0.90, text_scale_x=2.2, text_scale_y=2.2, bubble_depth=0.30),
    )
    res = build_accessory(cfg)
    max_w, max_h, max_d = get_slot_bounds(slot, body_scale)
    eff_w, eff_h, eff_d = (
        max_w * BOUNDING_BOX_USAGE_RATIO,
        max_h * BOUNDING_BOX_USAGE_RATIO,
        max_d * BOUNDING_BOX_USAGE_RATIO,
    )
    assert BOUNDING_BOX_USAGE_RATIO <= 0.9999
    ext = res.mesh.extents
    po = res.stats.placement_offset

    assert float(ext[0]) <= eff_w + 1e-5
    assert float(ext[1]) <= eff_h + 1e-5
    assert float(ext[2]) <= eff_d + 1e-5
    assert abs(po[0]) + float(ext[0]) * 0.5 <= eff_w * 0.5 + 1e-4
    assert abs(po[1]) + float(ext[1]) * 0.5 <= eff_h * 0.5 + 1e-4
    assert abs(po[2]) + float(ext[2]) * 0.5 <= eff_d * 0.5 + 1e-4
    assert res.stats.is_upload_ready is True

    # Also verify serialized OBJ vertex bounds directly
    obj_str, _, _, _ = res.export_roblox_obj_bundle()
    v_arr = np.array([[float(x) for x in l.split()[1:4]] for l in obj_str.splitlines() if l.startswith("v ")])
    v_ext = v_arr.max(axis=0) - v_arr.min(axis=0)
    assert float(v_ext[0]) < max_w - 0.01
    assert float(v_ext[1]) < max_h - 0.01
    assert float(v_ext[2]) < max_d - 0.01
    att_pos = np.array(R6_ATTACHMENTS[slot]["position"], dtype=np.float64)
    rel_max = np.abs(v_arr - att_pos).max(axis=0)
    assert float(rel_max[0]) < max_w * 0.5 - 0.005
    assert float(rel_max[1]) < max_h * 0.5 - 0.005
    assert float(rel_max[2]) < max_d * 0.5 - 0.005


def test_strict_bounds_never_exceed_roblox_limits_including_i_m_doctor_case():
    """Regression test for i_m_doctor.zip Hat validation failure:
    'default has size larger than max allowed bounding size. The max size for type Hat is [3.00, 4.00, 3.00].'
    Verifies both the exact i_m_doctor configuration and adversarial bypass attempts across all slots.
    """
    from backend.config import BOUNDING_BOX_USAGE_RATIO, R6_ATTACHMENTS

    client = TestClient(app)
    img_bytes = _make_sample_cutout_png()
    cutout_id = client.post(
        "/api/upload-cutout",
        files={"file": ("doom_cutout.png", img_bytes, "image/png")},
        data={"mode": "auto", "sensitivity": "0.35"},
    ).json()["cutout_id"]

    # 1. Exact i_m_doctor.zip configuration across classic & normal scales + multiple cutout scales
    for body_scale in ("classic", "normal"):
        for c_scale in (0.85, 1.4, 2.0):
            for slot in ("hat", "left_shoulder", "right_shoulder"):
                cfg = AccessoryConfig(
                    slot=slot,  # type: ignore[arg-type]
                    body_scale=body_scale,  # type: ignore[arg-type]
                    double_bubble=True,
                    double_layout="align_tail",
                    tail_side="bottom" if slot == "hat" else ("left" if slot == "left_shoulder" else "right"),
                    auto_scale_to_fit=True,
                    layout_mode="wide",
                    bubble_1=BubbleItemConfig(text="I'm doctor", text_style="textured"),
                    bubble_2=BubbleItemConfig(text="and this is my doom", text_style="textured"),
                    cutout=CutoutConfig(
                        enabled=True,
                        cutout_id=cutout_id,
                        anchor="ledge",
                        scale=c_scale,
                        back_mode="solid_back",
                    ),
                )
                res = build_accessory(cfg)
                assert res.stats.within_bounds is True
                assert res.stats.is_upload_ready is True

                max_w, max_h, max_d = get_slot_bounds(slot, body_scale)
                obj_str, _, _, _ = res.export_roblox_obj_bundle()
                v_arr = np.array([[float(x) for x in l.split()[1:4]] for l in obj_str.splitlines() if l.startswith("v ")])
                v_ext = v_arr.max(axis=0) - v_arr.min(axis=0)

                assert float(v_ext[0]) <= max_w * BOUNDING_BOX_USAGE_RATIO + 1e-4
                assert float(v_ext[1]) <= max_h * BOUNDING_BOX_USAGE_RATIO + 1e-4
                assert float(v_ext[2]) <= max_d * BOUNDING_BOX_USAGE_RATIO + 1e-4
                assert float(v_ext[0]) < max_w - 0.01
                assert float(v_ext[1]) < max_h - 0.01
                assert float(v_ext[2]) < max_d - 0.01

                att_pos = np.array(R6_ATTACHMENTS[slot]["position"], dtype=np.float64)
                rel_max = np.abs(v_arr - att_pos).max(axis=0)
                assert float(rel_max[0]) <= max_w * BOUNDING_BOX_USAGE_RATIO * 0.5 + 1e-4
                assert float(rel_max[1]) <= max_h * BOUNDING_BOX_USAGE_RATIO * 0.5 + 1e-4
                assert float(rel_max[2]) <= max_d * BOUNDING_BOX_USAGE_RATIO * 0.5 + 1e-4

                # Dual-rig Hat guarantee on Classic: safe on BOTH Classic R6 (5.100) AND R15 FBX (5.147),
                # while keeping bottom comfortably above BlockyCharacter.fbx head top (5.142).
                if slot == "hat" and body_scale == "classic":
                    v_min_y = float(v_arr[:, 1].min())
                    v_max_y = float(v_arr[:, 1].max())
                    assert v_max_y - 5.100 <= 1.975 < 2.000
                    assert v_max_y - 5.147 <= 1.930 < 2.000
                    assert v_min_y >= 5.49

    # 2. Adversarial bypass attempts: auto_scale_to_fit=False + extreme sliders + extreme clearances
    for body_scale in ("classic", "normal"):
        for slot in ("hat", "left_shoulder", "right_shoulder"):
            cfg = AccessoryConfig(
                slot=slot,  # type: ignore[arg-type]
                body_scale=body_scale,  # type: ignore[arg-type]
                double_bubble=True,
                double_layout="staggered",
                auto_scale_to_fit=False,  # Must NOT bypass strict bounds!
                hat_clearance_y=1.40,
                shoulder_gap_x=2.00,
                tail_height_pct=50.0,
                bubble_1=BubbleItemConfig(
                    text="EXTREME OVERFLOW TEST 12345",
                    font_size=1.20,
                    text_scale_x=2.5,
                    text_scale_y=2.5,
                    bubble_scale_x=2.0,
                    bubble_scale_y=2.0,
                    bubble_depth=0.30,
                ),
                bubble_2=BubbleItemConfig(
                    text="SECOND LINE OVERFLOW 67890",
                    font_size=1.20,
                    text_scale_x=2.5,
                    text_scale_y=2.5,
                    bubble_scale_x=2.0,
                    bubble_scale_y=2.0,
                    bubble_depth=0.30,
                ),
                cutout=CutoutConfig(enabled=True, cutout_id=cutout_id, anchor="top", scale=2.5),
            )
            res = build_accessory(cfg)
            assert res.stats.within_bounds is True, f"Adversarial {slot}/{body_scale} broke bounds: {res.stats.warnings}"
            max_w, max_h, max_d = get_slot_bounds(slot, body_scale)
            obj_str, _, _, _ = res.export_roblox_obj_bundle()
            v_arr = np.array([[float(x) for x in l.split()[1:4]] for l in obj_str.splitlines() if l.startswith("v ")])
            v_ext = v_arr.max(axis=0) - v_arr.min(axis=0)
            assert float(v_ext[0]) < max_w
            assert float(v_ext[1]) < max_h
            assert float(v_ext[2]) < max_d
            att_pos = np.array(R6_ATTACHMENTS[slot]["position"], dtype=np.float64)
            rel_max = np.abs(v_arr - att_pos).max(axis=0)
            assert float(rel_max[0]) < max_w * 0.5
            assert float(rel_max[1]) < max_h * 0.5
            assert float(rel_max[2]) < max_d * 0.5


def test_double_line_drops_tail_below_yellow_line_before_shrinking():
    from backend.config import R6_ATTACHMENTS
    sh_y = R6_ATTACHMENTS["left_shoulder"]["position"][1]

    # Single-line stays strictly pinned to the yellow guide (y = 4.420)
    res_single = build_accessory(
        AccessoryConfig(slot="left_shoulder", double_bubble=False, bubble_1=BubbleItemConfig(text="Hello!"))
    )
    single_tail_y = sh_y + res_single.stats.placement_offset[1] - res_single.stats.height * 0.5
    assert abs(single_tail_y - 4.420) < 0.02

    # Double-bubble and 2-line single bubble drop up to 20% below yellow line (4.420 - 0.241 = 4.179) before shrinking
    for name, cfg_kwargs in (
        (
            "double_bubble",
            {
                "double_bubble": True,
                "bubble_1": BubbleItemConfig(text="Hello!"),
                "bubble_2": BubbleItemConfig(text="World!"),
            },
        ),
        (
            "two_line_single",
            {
                "double_bubble": False,
                "bubble_1": BubbleItemConfig(text="Top Line\nBottom Line", font_size=0.46),
            },
        ),
    ):
        ls = build_accessory(AccessoryConfig(slot="left_shoulder", **cfg_kwargs))
        rs = build_accessory(AccessoryConfig(slot="right_shoulder", **cfg_kwargs))

        ls_tail_y = sh_y + ls.stats.placement_offset[1] - ls.stats.height * 0.5
        rs_tail_y = sh_y + rs.stats.placement_offset[1] - rs.stats.height * 0.5

        assert ls_tail_y < 4.415, f"{name} should drop below yellow guide (got {ls_tail_y:.3f})"
        assert ls_tail_y >= 4.420 - 0.20 * 1.203 - 0.02, f"{name} dropped past 20% limit ({ls_tail_y:.3f})"
        assert ls_tail_y > 3.953, f"{name} clipped shoulder top ({ls_tail_y:.3f})"
        assert ls.stats.scale_applied == pytest.approx(rs.stats.scale_applied, abs=1e-4)
        assert ls.stats.placement_offset[1] == pytest.approx(rs.stats.placement_offset[1], abs=1e-4)
        assert ls_tail_y == pytest.approx(rs_tail_y, abs=1e-3)
        assert ls.stats.is_upload_ready and rs.stats.is_upload_ready
        if name == "double_bubble":
            assert ls.stats.scale_applied > 0.85, f"Expected boosted visibility >0.85, got {ls.stats.scale_applied}"


def test_export_archive_structure_custom_names_and_world_level():
    client = TestClient(app)
    base_cfg = {
        "slot": "hat",
        "body_scale": "classic",
        "double_bubble": False,
        "tail_side": "bottom",
        "bubble_1": {"text": "darling"},
    }

    # 1. Single focused flat export: scream_hat.zip -> immediate root files + verbatim o Scream [HAT]
    r_single = client.post(
        "/api/export",
        json={
            **base_cfg,
            "export_name": "scream",
            "mesh_name": "Scream [HAT]",
            "bake_world_position": True,
        },
    )
    assert r_single.status_code == 200
    assert 'filename="scream_hat.zip"' in r_single.headers["content-disposition"]
    with zipfile.ZipFile(BytesIO(r_single.content)) as zf:
        single_names = set(zf.namelist())
        assert all("/" not in n for n in single_names)
        assert not any(n.endswith(".zip") for n in single_names)
        assert single_names == {
            "scream_hat.obj",
            "scream_hat.mtl",
            "scream_hat.png",
            "metadata.json",
        }
        obj_txt = zf.read("scream_hat.obj").decode("utf-8")
        mtl_txt = zf.read("scream_hat.mtl").decode("utf-8")
        meta = json.loads(zf.read("metadata.json").decode("utf-8"))
        assert "mtllib scream_hat.mtl" in obj_txt
        assert "\no Scream [HAT]\n" in obj_txt
        assert "map_Kd scream_hat.png" in mtl_txt
        assert meta["mesh_name"] == "Scream [HAT]"
        assert meta["baked_world_position"] is True
        ys = [float(l.split()[2]) for l in obj_txt.splitlines() if l.startswith("v ")]
        assert min(ys) > 5.14

    # 2. Multi-slot flat ZIP export: scream.zip -> all OBJs + MTLs + PNGs + manifest.json directly at root
    r_multi = client.post(
        "/api/export-batch",
        json={
            "items": [{"name": "scream", "config": base_cfg}],
            "slots": ["left_shoulder", "right_shoulder", "hat"],
            "auto_mirror_shoulder_tail": True,
            "export_name": "scream",
            "mesh_names": {
                "hat": "Scream [HAT]",
                "left_shoulder": "Scream [L]",
                "right_shoulder": "Scream [R]",
            },
            "bake_world_position": True,
        },
    )
    assert r_multi.status_code == 200
    assert 'filename="scream.zip"' in r_multi.headers["content-disposition"]
    with zipfile.ZipFile(BytesIO(r_multi.content)) as zf:
        names = set(zf.namelist())
        assert all("/" not in n for n in names)
        assert not any(n.endswith(".zip") for n in names)
        assert names == {
            "scream_left_shoulder.obj",
            "scream_left_shoulder.mtl",
            "scream_left_shoulder.png",
            "scream_right_shoulder.obj",
            "scream_right_shoulder.mtl",
            "scream_right_shoulder.png",
            "scream_hat.obj",
            "scream_hat.mtl",
            "scream_hat.png",
            "manifest.json",
        }
        manifest = json.loads(zf.read("manifest.json").decode("utf-8"))
        by_stem = {e["file_stem"]: e for e in manifest["exports"]}

        expected = {
            "scream_hat": ("Scream [HAT]", "hat"),
            "scream_left_shoulder": ("Scream [L]", "left_shoulder"),
            "scream_right_shoulder": ("Scream [R]", "right_shoulder"),
        }
        for stem, (mesh_name, slot) in expected.items():
            obj_txt = zf.read(f"{stem}.obj").decode("utf-8")
            mtl_txt = zf.read(f"{stem}.mtl").decode("utf-8")
            meta = by_stem[stem]
            assert f"mtllib {stem}.mtl" in obj_txt
            assert f"\no {mesh_name}\n" in obj_txt
            assert f"map_Kd {stem}.png" in mtl_txt
            assert meta["mesh_name"] == mesh_name

            verts = np.array(
                [[float(x) for x in l.split()[1:4]] for l in obj_txt.splitlines() if l.startswith("v ")]
            )
            cx = float((verts[:, 0].min() + verts[:, 0].max()) * 0.5)
            ymin = float(verts[:, 1].min())
            if slot == "hat":
                assert ymin > 5.14
                assert abs(cx) < 1e-3
            elif slot == "left_shoulder":
                # Character's left wearing perspective = +X
                assert cx > 0.0
                assert ymin > 4.1
            elif slot == "right_shoulder":
                # Character's right wearing perspective = -X
                assert cx < 0.0
                assert ymin > 4.1


def test_flush_inlaid_text_watertight_crisp_and_reference_readable():
    import trimesh
    from backend.config import resolve_font_path
    from backend.geometry.text3d import build_text_layout

    fp = resolve_font_path(None)
    ref_cases = [
        ("Darling you know I...", False, "Darling you know I...", ""),
        ("Hey, darling", False, "Hey, darling", ""),
        ("Married", True, "So how long", "till we get married?"),
    ]

    for label, dbl, t1, t2 in ref_cases:
        results = {}
        for slot in ("hat", "left_shoulder", "right_shoulder"):
            cfg = AccessoryConfig(
                slot=slot,  # type: ignore[arg-type]
                double_bubble=dbl,
                tail_side="bottom" if slot == "hat" else ("left" if slot == "left_shoulder" else "right"),
                bubble_1=BubbleItemConfig(text=t1, text_style="flush"),
                bubble_2=BubbleItemConfig(text=t2 or "World!", text_style="flush"),
            )
            res = build_accessory(cfg)
            st = res.stats
            results[slot] = res
            assert st.is_upload_ready is True, f"{label}/{slot} failed upload readiness: {st.warnings}"
            assert st.triangles <= 3000, f"{label}/{slot} exceeded 3k budget: {st.triangles}"
            assert st.depth <= 0.055, f"{label}/{slot} depth too thick: {st.depth}"

            # Check tall readable text height on Hat & Shoulder
            nat_l1 = build_text_layout(t1, fp, font_size=cfg.bubble_1.font_size)
            eff_h1 = nat_l1.height * st.scale_applied
            if slot == "hat":
                assert eff_h1 >= 0.30, f"{label} Hat text too small: {eff_h1:.3f}"
            else:
                assert eff_h1 >= 0.18, f"{label} {slot} text too small: {eff_h1:.3f}"

            # Single-bubble welded flush mesh must be 100% watertight
            if not dbl:
                welded = trimesh.Trimesh(vertices=res.mesh.vertices, faces=res.mesh.faces, process=True)
                assert welded.is_watertight, f"{label}/{slot} flush mesh is not watertight"
                assert welded.volume > 0

        # Exact L/R shoulder symmetry
        ls_st = results["left_shoulder"].stats
        rs_st = results["right_shoulder"].stats
        assert ls_st.width == pytest.approx(rs_st.width, abs=1e-3)
        assert ls_st.height == pytest.approx(rs_st.height, abs=1e-3)
        assert ls_st.scale_applied == pytest.approx(rs_st.scale_applied, abs=1e-4)
        assert ls_st.placement_offset[0] == pytest.approx(-rs_st.placement_offset[0], abs=1e-3)

    # Flush mode must save >= 25% triangles vs 3D extruded mode on "Darling you know I..."
    res_flush = build_accessory(
        AccessoryConfig(
            slot="hat",
            bubble_1=BubbleItemConfig(text="Darling you know I...", text_style="flush"),
        )
    )
    res_ext = build_accessory(
        AccessoryConfig(
            slot="hat",
            bubble_1=BubbleItemConfig(text="Darling you know I...", text_style="extruded"),
        )
    )
    savings = (res_ext.stats.triangles - res_flush.stats.triangles) / max(1, res_ext.stats.triangles)
    assert savings >= 0.25, (
        f"Expected flush to save >=25% tris vs extruded: flush={res_flush.stats.triangles}, "
        f"extruded={res_ext.stats.triangles} ({savings*100:.1f}%)"
    )


def test_corrected_shoulder_bounds_letter_tracking_and_distance_readability():
    from backend.config import R6_ATTACHMENTS, resolve_font_path
    from backend.geometry.text3d import build_text_layout

    # 1. Verify official Classic R6 Shoulder Attachment positions (±1.500, 4.000, 0.0)
    assert R6_ATTACHMENTS["left_shoulder"]["position"] == [1.500, 4.000, 0.0]
    assert R6_ATTACHMENTS["right_shoulder"]["position"] == [-1.500, 4.000, 0.0]

    # 2. Verify letter_spacing measurably widens text layout (prevents barcode squish at distance)
    fp = resolve_font_path(None)
    tight = build_text_layout("darling", fp, font_size=0.40, letter_spacing=0.0)
    tracked = build_text_layout("darling", fp, font_size=0.40, letter_spacing=0.06)
    assert tracked.width > tight.width + 0.10

    # 3. Upload a cutout and test exact screenshot scenario + "Hey, darling"
    client = TestClient(app)
    img_bytes = _make_sample_cutout_png()
    cutout_id = client.post(
        "/api/upload-cutout",
        files={"file": ("char.png", img_bytes, "image/png")},
        data={"mode": "auto", "sensitivity": "0.35"},
    ).json()["cutout_id"]

    # Scenario A: "darling darling darling" + top cutout (scale=0.65) in wide 1-line mode
    r_ddd = client.post(
        "/api/preview-all",
        json={
            "double_bubble": False,
            "tail_side": "bottom",
            "layout_mode": "wide",
            "bubble_1": {"text": "darling darling darling"},
            "cutout": {"enabled": True, "cutout_id": cutout_id, "anchor": "top", "scale": 0.65},
        },
    )
    assert r_ddd.status_code == 200
    slots_ddd = r_ddd.json()["slots"]
    for sh in ("left_shoulder", "right_shoulder"):
        st = slots_ddd[sh]["stats"]
        assert st["avail_width"] >= 2.03
        assert st["width"] >= 1.98
        assert st["effective_text_height"] >= 0.20
        assert st["readability_grade"] in ("readable", "clear")
        assert st["is_upload_ready"] is True

    # Scenario B: "Hey, darling" + top cutout (scale=0.65) -> Clear ✓ on ALL 3 slots
    r_hd = client.post(
        "/api/preview-all",
        json={
            "double_bubble": False,
            "tail_side": "bottom",
            "bubble_1": {"text": "Hey, darling"},
            "cutout": {"enabled": True, "cutout_id": cutout_id, "anchor": "top", "scale": 0.65},
        },
    )
    assert r_hd.status_code == 200
    slots_hd = r_hd.json()["slots"]
    for s_name in ("hat", "left_shoulder", "right_shoulder"):
        st = slots_hd[s_name]["stats"]
        assert st["effective_text_height"] >= 0.30, f"{s_name} got {st['effective_text_height']}"
        assert st["readability_grade"] == "clear"
        assert st["is_upload_ready"] is True


def test_thumbnail_mode_maximizes_catalog_readability_and_balance():
    from fontTools.ttLib import TTFont
    from backend.config import resolve_font_path
    from backend.geometry.text3d import _balanced_wrap_paragraph

    # 1. Exact DP balanced wrapping produces natural top-heavy balance on "Darling you know I..."
    fp = resolve_font_path(None)
    font = TTFont(str(fp))
    try:
        upm = float(font["head"].unitsPerEm)
        cmap = font.getBestCmap() or {}
        hmtx = font["hmtx"].metrics
        wrapped = _balanced_wrap_paragraph(
            "Darling you know I...".split(), 2, cmap, hmtx, upm, upm * 0.55, letter_spacing=0.035
        )
        assert wrapped == ["Darling you", "know I..."], f"Unexpected DP wrap: {wrapped}"
    finally:
        font.close()

    client = TestClient(app)
    img_bytes = _make_sample_cutout_png()
    cutout_id = client.post(
        "/api/upload-cutout",
        files={"file": ("thumb_char.png", img_bytes, "image/png")},
        data={"mode": "auto", "sensitivity": "0.35"},
    ).json()["cutout_id"]

    # 2. "darling darling darling" + top cutout (scale=0.65): thumbnail mode beats wide mode dramatically
    r_wide = client.post(
        "/api/preview-all",
        json={
            "double_bubble": False,
            "tail_side": "bottom",
            "layout_mode": "wide",
            "bubble_1": {"text": "darling darling darling", "inner_color": "#f6cee0", "text_color": "#111827"},
            "cutout": {"enabled": True, "cutout_id": cutout_id, "anchor": "top", "scale": 0.65},
        },
    )
    r_thumb = client.post(
        "/api/preview-all",
        json={
            "double_bubble": False,
            "tail_side": "bottom",
            "layout_mode": "thumbnail",
            "bubble_1": {"text": "darling darling darling", "inner_color": "#f6cee0", "text_color": "#111827"},
            "cutout": {"enabled": True, "cutout_id": cutout_id, "anchor": "top", "scale": 0.65},
        },
    )
    assert r_wide.status_code == 200 and r_thumb.status_code == 200
    w_hat = r_wide.json()["slots"]["hat"]["stats"]
    t_slots = r_thumb.json()["slots"]
    assert t_slots["hat"]["stats"]["thumbnail_text_px"] > w_hat["thumbnail_text_px"] + 3.0

    for s_name in ("hat", "left_shoulder", "right_shoulder"):
        st = t_slots[s_name]["stats"]
        aspect = st["width"] / max(st["height"], 1e-4)
        assert st["thumbnail_text_px"] >= 18.5, f"{s_name} thumb_px={st['thumbnail_text_px']}"
        assert st["effective_text_height"] >= 0.24, f"{s_name} eff_h={st['effective_text_height']}"
        assert 0.85 <= aspect <= 1.85, f"{s_name} unbalanced aspect={aspect:.2f}"
        assert st["contrast_ratio"] >= 10.0
        assert st["thumbnail_grade"] == "great"
        assert st["is_upload_ready"] is True

    # 3. "Darling you know I..." + top cutout -> great thumbnail readability on all 3 slots
    r_ref1 = client.post(
        "/api/preview-all",
        json={
            "double_bubble": False,
            "tail_side": "bottom",
            "layout_mode": "thumbnail",
            "bubble_1": {"text": "Darling you know I...", "inner_color": "#f6cee0", "text_color": "#111827"},
            "cutout": {"enabled": True, "cutout_id": cutout_id, "anchor": "top", "scale": 0.65},
        },
    )
    assert r_ref1.status_code == 200
    for s_name in ("hat", "left_shoulder", "right_shoulder"):
        st = r_ref1.json()["slots"][s_name]["stats"]
        assert st["thumbnail_text_px"] >= 19.5, f"{s_name} thumb_px={st['thumbnail_text_px']}"
        assert st["thumbnail_grade"] == "great"
        assert st["is_upload_ready"] is True

    # 4. Short phrases stay crisp 1-line pills with great thumbnail readability
    for short_txt in ("Hello!", "Hey, darling"):
        rs = client.post(
            "/api/preview-all",
            json={
                "double_bubble": False,
                "tail_side": "bottom",
                "layout_mode": "thumbnail",
                "bubble_1": {"text": short_txt},
            },
        )
        assert rs.status_code == 200
        for s_name in ("hat", "left_shoulder", "right_shoulder"):
            st = rs.json()["slots"][s_name]["stats"]
            assert st["height"] < 0.85, f"{short_txt}/{s_name} wrapped unnecessarily (H={st['height']})"
            assert st["thumbnail_grade"] == "great"

    # 5. Low WCAG contrast flagged as "poor"
    r_low = client.post(
        "/api/preview",
        json={
            "slot": "hat",
            "layout_mode": "thumbnail",
            "bubble_1": {"text": "Hello!", "inner_color": "#777777", "text_color": "#888888"},
        },
    )
    assert r_low.status_code == 200
    low_st = r_low.json()["stats"]
    assert low_st["contrast_ratio"] < 2.0
    assert low_st["thumbnail_grade"] == "poor"


def test_default_layout_never_inflates_bubbles():
    """Default layout_mode ('wide') must keep bubbles as sleek 1-line pills and never
    auto-inflate into tall multi-line balloons on Hat or Shoulders.
    """
    client = TestClient(app)
    r = client.post(
        "/api/preview-all",
        json={
            "double_bubble": False,
            "tail_side": "bottom",
            "bubble_1": {"text": "darling darling darling"},
        },
    )
    assert r.status_code == 200
    slots = r.json()["slots"]

    hat = slots["hat"]["stats"]
    assert hat["height"] < 0.92, f"Hat inflated unexpectedly (H={hat['height']:.3f})"
    assert hat["width"] / max(hat["height"], 1e-4) > 3.0, f"Hat not sleek 1-line (W/H={hat['width']/hat['height']:.2f})"
    assert hat["is_upload_ready"] is True

    for sh in ("left_shoulder", "right_shoulder"):
        st = slots[sh]["stats"]
        assert st["height"] < 0.52, f"{sh} inflated unexpectedly (H={st['height']:.3f})"
        assert st["width"] / max(st["height"], 1e-4) > 4.0, f"{sh} not sleek 1-line (W/H={st['width']/st['height']:.2f})"
        assert st["effective_text_height"] >= 0.20, f"{sh} text too small ({st['effective_text_height']:.3f})"
        assert st["is_upload_ready"] is True


def test_wide_mode_never_auto_wraps_long_single_line_text():
    client = TestClient(app)
    r_one = client.post(
        "/api/preview-all",
        json={
            "double_bubble": False,
            "tail_side": "bottom",
            "layout_mode": "wide",
            "bubble_1": {"text": "I am the storm that is approaching"},
        },
    )
    assert r_one.status_code == 200
    one_slots = r_one.json()["slots"]

    hat = one_slots["hat"]["stats"]
    assert hat["within_bounds"] is True
    assert hat["is_upload_ready"] is True
    assert hat["triangles"] <= 3000
    assert hat["width"] / max(hat["height"], 1e-4) > 3.2, f"Hat auto-wrapped unexpectedly: {hat}"

    for sh in ("left_shoulder", "right_shoulder"):
        st = one_slots[sh]["stats"]
        assert st["within_bounds"] is True
        assert st["is_upload_ready"] is True
        assert st["triangles"] <= 3000
        assert st["width"] / max(st["height"], 1e-4) > 3.5, f"{sh} auto-wrapped unexpectedly: {st}"

    # Explicit Enter (\n) still wraps onto 2 lines as requested
    r_two = client.post(
        "/api/preview-all",
        json={
            "double_bubble": False,
            "tail_side": "bottom",
            "layout_mode": "wide",
            "bubble_1": {"text": "I am the storm\nthat is approaching"},
        },
    )
    assert r_two.status_code == 200
    two_ls = r_two.json()["slots"]["left_shoulder"]["stats"]
    one_ls = one_slots["left_shoulder"]["stats"]
    assert two_ls["height"] > one_ls["height"] * 1.35
    assert two_ls["width"] / max(two_ls["height"], 1e-4) < one_ls["width"] / max(one_ls["height"], 1e-4)
