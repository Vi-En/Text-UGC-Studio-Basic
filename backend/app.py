from __future__ import annotations

import base64
import json
import re
import uuid
import zipfile
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from PIL import Image

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from backend.config import (
    CUTOUTS_DIR,
    DEFAULT_HAT_CLEARANCE_Y,
    DEFAULT_SHOULDER_GAP_X,
    DEFAULT_TAIL_HEIGHT_PCT,
    FONTS_DIR,
    FRONTEND_DIR,
    IS_FROZEN,
    MAX_TRIANGLES,
    R6_ATTACHMENTS,
    R6_HEAD_CENTER_Y,
    R6_HEAD_HEIGHT,
    R6_SHOULDER_TOP_Y,
    ROBLOX_BOUNDS,
    TEMPLATES_DIR,
    discover_fonts,
)
from backend.geometry.bg_remove import (
    ALPHA_CUTOFF,
    HAS_AI_MATTING,
    HAS_REMBG,
    crop_cutout_rgba,
    extract_dominant_colors,
    remove_background,
)
from backend.geometry.bubble import inspect_obj_template
from backend.geometry.models import (
    AccessoryConfig,
    BatchExportRequest,
    BgRemoveMode,
    SlotType,
)
from backend.geometry.pipeline import build_accessory, resolve_effective_config
from backend.geometry.thumbnail import compute_thumbnail_framing, generate_studio_thumbnail_luau

app = FastAPI(title="Text UGC Studio", version="1.0.1")

_CSP_HEADER = (
    "default-src 'self'; "
    "script-src 'self' 'unsafe-inline'; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data: blob:; "
    "connect-src 'self' blob: data:; "
    "font-src 'self' data:; "
    "object-src 'none'; "
    "base-uri 'self'; "
    "frame-ancestors 'none'"
)


@app.middleware("http")
async def add_privacy_security_headers(request, call_next):
    response = await call_next(request)
    response.headers.setdefault("Content-Security-Policy", _CSP_HEADER)
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    return response

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


def _slugify(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_-]+", "_", name.strip()).strip("_").lower()
    return s[:40] or "item"


def _default_mesh_name(base_label: str, slot: SlotType) -> str:
    label = (base_label or "").replace("\r", " ").replace("\n", " ").strip() or "Accessory"
    suffix_map = {
        "hat": "[HAT]",
        "left_shoulder": "[LEFT SHOULDER]",
        "right_shoulder": "[RIGHT SHOULDER]",
    }
    return f"{label} {suffix_map.get(slot, '[UGC]')}"


def _png_bytes(img) -> bytes:
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


@app.get("/")
async def index():
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend not found.")
    return FileResponse(str(index_path))


@app.get("/api/health")
async def health():
    return {
        "status": "ok",
        "version": "1.0.1",
        "frozen": IS_FROZEN,
        "engine": "standalone-headless-python",
        "ai_matting": HAS_AI_MATTING,
        "telemetry": False,
        "offline_only": True,
    }


@app.get("/manifest.webmanifest")
async def pwa_manifest():
    manifest_path = FRONTEND_DIR / "manifest.webmanifest"
    if not manifest_path.exists():
        raise HTTPException(status_code=404, detail="Manifest not found.")
    return FileResponse(str(manifest_path), media_type="application/manifest+json")


@app.get("/sw.js")
async def pwa_service_worker():
    sw_path = FRONTEND_DIR / "sw.js"
    if not sw_path.exists():
        raise HTTPException(status_code=404, detail="Service worker not found.")
    return FileResponse(
        str(sw_path),
        media_type="application/javascript",
        headers={
            "Service-Worker-Allowed": "/",
            "Cache-Control": "no-cache",
        },
    )


@app.get("/favicon.ico")
async def favicon():
    icon_path = FRONTEND_DIR / "icons" / "icon-192.png"
    if not icon_path.exists():
        raise HTTPException(status_code=404, detail="Favicon not found.")
    return FileResponse(str(icon_path), media_type="image/png")


def _resolve_slot_config(config: AccessoryConfig, slot: SlotType, auto_mirror_shoulder_tail: bool) -> AccessoryConfig:
    """Resolve slot-specific config with correct front-facing Roblox R6 shoulder tail direction.

    When the avatar faces +Z toward the viewer:
    - left_shoulder sits on avatar's Left Arm (+X, viewer's right) -> tail points LEFT toward head.
    - right_shoulder sits on avatar's Right Arm (-X, viewer's left) -> tail points RIGHT toward head.
    - hat keeps the user's selected tail_side.
    """
    cfg = config.model_copy(deep=True)
    cfg.slot = slot
    if auto_mirror_shoulder_tail:
        if slot == "left_shoulder":
            cfg.tail_side = "left"
        elif slot == "right_shoulder":
            cfg.tail_side = "right"
    return resolve_effective_config(cfg)


@app.get("/api/config")
async def get_config():
    templates: List[Dict[str, object]] = []
    for p in sorted(TEMPLATES_DIR.glob("*.obj")):
        templates.append({"id": p.stem, "name": p.name})
    return {
        "bounds": ROBLOX_BOUNDS,
        "r6_attachments": R6_ATTACHMENTS,
        "r6_reference": {
            "head_center_y": R6_HEAD_CENTER_Y,
            "head_height": R6_HEAD_HEIGHT,
            "shoulder_top_y": R6_SHOULDER_TOP_Y,
            "default_hat_clearance_y": DEFAULT_HAT_CLEARANCE_Y,
            "default_shoulder_gap_x": DEFAULT_SHOULDER_GAP_X,
            "default_tail_height_pct": DEFAULT_TAIL_HEIGHT_PCT,
            "default_tail_y": round(R6_HEAD_CENTER_Y + (DEFAULT_TAIL_HEIGHT_PCT / 100.0) * R6_HEAD_HEIGHT, 4),
        },
        "max_triangles": MAX_TRIANGLES,
        "fonts": discover_fonts(),
        "templates": templates,
        "rembg_available": HAS_REMBG,
    }


@app.post("/api/upload-template")
async def upload_template(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".obj"):
        raise HTTPException(status_code=400, detail="Only .obj template files are supported.")
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    safe_stem = _slugify(Path(file.filename).stem)
    template_id = f"{safe_stem}_{uuid.uuid4().hex[:6]}"
    out_path = TEMPLATES_DIR / f"{template_id}.obj"
    out_path.write_bytes(data)

    try:
        info = inspect_obj_template(out_path)
    except Exception as exc:
        out_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Invalid OBJ template: {exc}") from exc

    return {
        "template_id": template_id,
        "filename": file.filename,
        **info,
    }


@app.post("/api/upload-font")
async def upload_font(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith((".ttf", ".otf")):
        raise HTTPException(status_code=400, detail="Only .ttf and .otf font files are supported.")
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded font file is empty.")
    if len(data) > 25 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Font file exceeds 25 MB limit.")

    from fontTools.ttLib import TTFont

    try:
        tt = TTFont(BytesIO(data))
        cmap = tt.getBestCmap() or {}
        has_outlines = any(tbl in tt for tbl in ("glyf", "CFF ", "CFF2"))
        if not cmap or not has_outlines:
            raise ValueError("Font is missing glyph outlines or character map.")
        # Instantiate variable fonts to a clean static default weight so Pillow & outlines agree
        if "fvar" in tt:
            from fontTools.varLib import instancer

            axes = {a.axisTag: (a.minValue, a.defaultValue, a.maxValue) for a in tt["fvar"].axes}
            chosen = {}
            if "wght" in axes:
                lo, _, hi = axes["wght"]
                chosen["wght"] = max(lo, min(hi, 700 if hi >= 700 else axes["wght"][1]))
            if "opsz" in axes:
                lo, _, hi = axes["opsz"]
                chosen["opsz"] = max(lo, min(hi, 20 if lo <= 20 <= hi else axes["opsz"][1]))
            static_tt = instancer.instantiateVariableFont(tt, chosen, inplace=False)
            out_buf = BytesIO()
            static_tt.save(out_buf)
            data = out_buf.getvalue()
        tt.close()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid or corrupted font file: {exc}") from exc

    ext = Path(file.filename).suffix.lower()
    raw_stem = Path(file.filename).stem
    safe_stem = _slugify(raw_stem)
    font_id = f"{safe_stem}_{uuid.uuid4().hex[:5]}"
    out_path = FONTS_DIR / f"{font_id}{ext}"
    out_path.write_bytes(data)
    return {"font_id": font_id, "name": f"{raw_stem} (Imported)", "source": "uploaded"}


@app.delete("/api/fonts/{font_id}")
async def delete_font(font_id: str):
    if not font_id or "/" in font_id or "\\" in font_id or ".." in font_id:
        raise HTTPException(status_code=400, detail="Invalid font id.")
    for ext in (".ttf", ".otf"):
        target = (FONTS_DIR / f"{font_id}{ext}").resolve()
        if target.parent != FONTS_DIR.resolve():
            raise HTTPException(status_code=400, detail="Invalid font path.")
        if target.exists() and target.is_file():
            target.unlink()
            return {"deleted": font_id}
    raise HTTPException(status_code=404, detail="Imported font not found (only user-imported fonts can be removed).")


def _find_original_cutout_path(cutout_id: str) -> Optional[Path]:
    png_path = CUTOUTS_DIR / f"{cutout_id}_orig.png"
    if png_path.exists():
        return png_path
    bin_path = CUTOUTS_DIR / f"{cutout_id}_orig.bin"
    if bin_path.exists():
        return bin_path
    return None


@app.post("/api/upload-cutout")
async def upload_cutout(
    file: UploadFile = File(...),
    mode: BgRemoveMode = Form("auto"),
    sensitivity: float = Form(0.35),
):
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Uploaded image is empty.")

    cutout_id = uuid.uuid4().hex[:10]
    orig_path = CUTOUTS_DIR / f"{cutout_id}_orig.png"

    # Immediately convert any uploaded image format (JPG, WebP, BMP, GIF, etc.) to lossless RGBA PNG
    try:
        src_img = Image.open(BytesIO(data))
        original_format = (src_img.format or "UNKNOWN").upper()
        rgba_img = src_img.convert("RGBA")
        png_orig_bytes = _png_bytes(rgba_img)
        orig_path.write_bytes(png_orig_bytes)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not decode/convert image to PNG: {exc}") from exc

    try:
        full_cutout_img, engine = remove_background(
            png_orig_bytes, mode=mode, sensitivity=sensitivity, auto_crop=False
        )
    except Exception as exc:
        orig_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=f"Could not process image: {exc}") from exc

    full_cutout_path = CUTOUTS_DIR / f"{cutout_id}_full_cutout.png"
    engine_path = CUTOUTS_DIR / f"{cutout_id}_engine.txt"
    full_cutout_path.write_bytes(_png_bytes(full_cutout_img))
    engine_path.write_text(engine, encoding="utf-8")

    cutout_img = crop_cutout_rgba(full_cutout_img, crop=None)
    cutout_path = CUTOUTS_DIR / f"{cutout_id}_cutout.png"
    cutout_bytes = _png_bytes(cutout_img)
    cutout_path.write_bytes(cutout_bytes)

    return {
        "cutout_id": cutout_id,
        "engine": engine,
        "original_format": original_format,
        "converted_to_png": original_format != "PNG",
        "width": cutout_img.size[0],
        "height": cutout_img.size[1],
        "palette": extract_dominant_colors(cutout_img),
        "preview_png_base64": base64.b64encode(cutout_bytes).decode("ascii"),
    }


class ReprocessCutoutRequest(BaseModel):
    cutout_id: str
    mode: BgRemoveMode = "auto"
    sensitivity: float = 0.35
    crop: Optional[List[float]] = None
    crop_only: bool = False


@app.get("/api/cutout-original/{cutout_id}")
async def get_cutout_original(cutout_id: str):
    """Serve the original uploaded cutout image as lossless PNG for the interactive crop modal."""
    orig_path = _find_original_cutout_path(cutout_id)
    if orig_path is None:
        raise HTTPException(status_code=404, detail="Original cutout image not found.")
    if orig_path.suffix.lower() == ".png":
        return StreamingResponse(BytesIO(orig_path.read_bytes()), media_type="image/png")
    img = Image.open(BytesIO(orig_path.read_bytes())).convert("RGBA")
    return StreamingResponse(BytesIO(_png_bytes(img)), media_type="image/png")


@app.post("/api/reprocess-cutout")
async def reprocess_cutout(req: ReprocessCutoutRequest):
    orig_path = _find_original_cutout_path(req.cutout_id)
    if orig_path is None:
        raise HTTPException(status_code=404, detail="Original cutout image not found.")
    crop_tuple: Optional[Tuple[float, float, float, float]] = None
    if req.crop is not None:
        if len(req.crop) != 4:
            raise HTTPException(status_code=400, detail="Crop must be [x0, y0, x1, y1].")
        x0, y0, x1, y1 = (float(v) for v in req.crop)
        if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
            raise HTTPException(status_code=400, detail="Crop coordinates must satisfy 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1.")
        crop_tuple = (x0, y0, x1, y1)

    full_cutout_path = CUTOUTS_DIR / f"{req.cutout_id}_full_cutout.png"
    engine_path = CUTOUTS_DIR / f"{req.cutout_id}_engine.txt"

    if req.crop_only and full_cutout_path.exists():
        import numpy as np

        full_cutout_img = Image.open(full_cutout_path).convert("RGBA")
        cutout_img = crop_cutout_rgba(full_cutout_img, crop=crop_tuple)
        alpha_arr = np.asarray(cutout_img, dtype=np.uint8)[:, :, 3]
        if int(np.count_nonzero(alpha_arr >= ALPHA_CUTOFF)) < 10:
            raise HTTPException(
                status_code=400,
                detail="Selected crop region contains no visible subject pixels.",
            )
        engine = engine_path.read_text(encoding="utf-8").strip() if engine_path.exists() else "cached_mask"
    else:
        data = orig_path.read_bytes()
        full_cutout_img, engine = remove_background(
            data, mode=req.mode, sensitivity=req.sensitivity, auto_crop=False
        )
        full_cutout_path.write_bytes(_png_bytes(full_cutout_img))
        engine_path.write_text(engine, encoding="utf-8")
        cutout_img = crop_cutout_rgba(full_cutout_img, crop=crop_tuple)

    cutout_path = CUTOUTS_DIR / f"{req.cutout_id}_cutout.png"
    cutout_bytes = _png_bytes(cutout_img)
    cutout_path.write_bytes(cutout_bytes)
    return {
        "cutout_id": req.cutout_id,
        "engine": engine,
        "width": cutout_img.size[0],
        "height": cutout_img.size[1],
        "palette": extract_dominant_colors(cutout_img),
        "preview_png_base64": base64.b64encode(cutout_bytes).decode("ascii"),
    }


@app.post("/api/preview")
async def preview_accessory(config: AccessoryConfig):
    try:
        result = build_accessory(config)
        glb_bytes = result.export_glb_bytes()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to build preview: {exc}") from exc

    return JSONResponse(
        {
            "glb_base64": base64.b64encode(glb_bytes).decode("ascii"),
            "stats": result.stats.model_dump(),
        }
    )


@app.post("/api/preview-all")
async def preview_all_slots(config: AccessoryConfig):
    """Build all three slots (Left Shoulder, Hat, Right Shoulder) simultaneously for the R6 viewport."""
    slots_out: Dict[str, Dict[str, object]] = {}
    try:
        for slot in ("left_shoulder", "hat", "right_shoulder"):
            cfg = _resolve_slot_config(config, slot, config.auto_mirror_shoulder_tail)  # type: ignore[arg-type]
            result = build_accessory(cfg)
            glb_bytes = result.export_glb_bytes()
            slots_out[slot] = {
                "glb_base64": base64.b64encode(glb_bytes).decode("ascii"),
                "stats": result.stats.model_dump(),
            }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to build 3-slot preview: {exc}") from exc

    return JSONResponse({"slots": slots_out})


@app.post("/api/thumbnail-script")
async def get_thumbnail_script(config: AccessoryConfig):
    """Compute complete-bbox Roblox Studio ThumbnailConfiguration framing + Luau script."""
    try:
        result = build_accessory(config)
        vmin = result.mesh.vertices.min(axis=0).tolist()
        vmax = result.mesh.vertices.max(axis=0).tolist()
        framing = compute_thumbnail_framing(vmin, vmax, occupancy=0.935, preview_fov=25.0, roblox_fov=70.0)
        raw_name = (config.mesh_name or "").strip() or _default_mesh_name(
            (config.export_name or config.bubble_1.text or "Accessory").strip(), config.slot
        )
        luau = generate_studio_thumbnail_luau(raw_name, framing)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to compute thumbnail framing: {exc}") from exc

    return JSONResponse({"framing": framing, "luau_script": luau})


@app.post("/api/export")
async def export_single(config: AccessoryConfig):
    base_label = (config.export_name or config.bubble_1.text or "accessory").strip()
    base_slug = _slugify(base_label)
    file_stem = f"{base_slug}_{config.slot}"
    mesh_name = (config.mesh_name or "").strip() or _default_mesh_name(base_label, config.slot)

    try:
        result = build_accessory(config)
        if not result.stats.within_bounds:
            raise HTTPException(
                status_code=422,
                detail=f"Accessory '{file_stem}' exceeds strict Roblox bounding box limits.",
            )
        obj_str, mtl_str, png_bytes, metadata = result.export_roblox_obj_bundle(
            file_stem=file_stem,
            mesh_name=mesh_name,
            bake_world_position=config.bake_world_position,
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to export accessory: {exc}") from exc

    zip_buf = BytesIO()
    with zipfile.ZipFile(zip_buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(f"{file_stem}.obj", obj_str)
        zf.writestr(f"{file_stem}.mtl", mtl_str)
        zf.writestr(f"{file_stem}.png", png_bytes)
        zf.writestr("metadata.json", json.dumps(metadata, indent=2))
    zip_buf.seek(0)

    filename = f"{file_stem}.zip"
    return StreamingResponse(
        zip_buf,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


@app.post("/api/export-batch")
async def export_batch(req: BatchExportRequest):
    if not req.items:
        raise HTTPException(status_code=400, detail="Batch export requires at least one item.")
    if not req.slots:
        raise HTTPException(status_code=400, detail="Batch export requires at least one slot.")

    outer_label = (req.export_name or "").strip()
    if not outer_label:
        if len(req.items) == 1:
            outer_label = (req.items[0].name or req.items[0].config.bubble_1.text or "accessory").strip()
        else:
            outer_label = "roblox_ugc_batch"
    outer_slug = _slugify(outer_label)

    zip_buf = BytesIO()
    manifest_entries: List[Dict[str, object]] = []
    used_item_bases: Dict[str, int] = {}

    try:
        with zipfile.ZipFile(zip_buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            for idx, item in enumerate(req.items, start=1):
                if len(req.items) == 1 and req.export_name and req.export_name.strip():
                    item_label = req.export_name.strip()
                else:
                    item_label = (item.name or item.config.bubble_1.text or f"item_{idx}").strip()

                raw_base = _slugify(item_label)
                count = used_item_bases.get(raw_base, 0) + 1
                used_item_bases[raw_base] = count
                item_base = raw_base if count == 1 else f"{raw_base}_{count}"

                for slot in req.slots:
                    cfg = _resolve_slot_config(item.config, slot, req.auto_mirror_shoulder_tail)
                    file_stem = f"{item_base}_{slot}"

                    custom_mesh_name = None
                    if len(req.items) == 1 and req.mesh_names:
                        cand = (req.mesh_names.get(slot) or "").strip()
                        if cand:
                            custom_mesh_name = cand
                    mesh_name = custom_mesh_name or _default_mesh_name(item_label, slot)

                    result = build_accessory(cfg)
                    if not result.stats.within_bounds:
                        raise HTTPException(
                            status_code=422,
                            detail=f"Accessory '{file_stem}' exceeds strict Roblox bounding box limits.",
                        )
                    obj_str, mtl_str, png_bytes, metadata = result.export_roblox_obj_bundle(
                        file_stem=file_stem,
                        mesh_name=mesh_name,
                        bake_world_position=req.bake_world_position,
                    )

                    # Flat ZIP: unzip directly to .obj, .mtl, and .png side-by-side (no nested zips, no subfolders)
                    zf.writestr(f"{file_stem}.obj", obj_str)
                    zf.writestr(f"{file_stem}.mtl", mtl_str)
                    zf.writestr(f"{file_stem}.png", png_bytes)

                    manifest_entries.append(
                        {
                            "name": item.name,
                            "file_stem": file_stem,
                            "obj": f"{file_stem}.obj",
                            "mtl": f"{file_stem}.mtl",
                            "texture": f"{file_stem}.png",
                            **metadata,
                        }
                    )

            manifest = {
                "archive_structure": "flat zip -> <name>_<slot>.obj, .mtl, .png directly at root",
                "total_exports": len(manifest_entries),
                "all_upload_ready": all(bool(e["is_upload_ready"]) for e in manifest_entries),
                "auto_mirror_shoulder_tail": req.auto_mirror_shoulder_tail,
                "baked_world_position": req.bake_world_position,
                "exports": manifest_entries,
            }
            zf.writestr("manifest.json", json.dumps(manifest, indent=2))
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Batch export failed: {exc}") from exc

    zip_buf.seek(0)
    return StreamingResponse(
        zip_buf,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{outer_slug}.zip"'},
    )
