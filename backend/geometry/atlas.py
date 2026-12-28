from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw
import trimesh

from backend.config import ATLAS_SIZE
from backend.geometry.bg_remove import voronoi_dilate_rgba
from backend.geometry.bubble import BubbleFrontTextureSpec
from backend.geometry.mesh_utils import TaggedPart


def hex_to_rgb(hex_color: str, default: Tuple[int, int, int] = (255, 255, 255)) -> Tuple[int, int, int]:
    """Parse #RRGGBB or #RGB hex color string into an (R, G, B) tuple."""
    if not hex_color:
        return default
    s = hex_color.strip().lstrip("#")
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    if len(s) != 6:
        return default
    try:
        return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
    except ValueError:
        return default


def _srgb_to_linear(c: np.ndarray) -> np.ndarray:
    f = c.astype(np.float32) / 255.0
    return np.where(f <= 0.04045, f / 12.92, ((f + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(c: np.ndarray) -> np.ndarray:
    f = np.clip(c, 0.0, 1.0)
    s = np.where(f <= 0.0031308, f * 12.92, 1.055 * (f ** (1.0 / 2.4)) - 0.055)
    return np.clip(np.round(s * 255.0), 0, 255).astype(np.uint8)


# Legacy constant kept for reference (dynamic _swatch_rect scales to any atlas_size: 1024 / 2048)
CUTOUT_RECT = (8, 8, 888, 888)
SWATCH_KEYS = [
    "b1_border",
    "b1_inner",
    "b1_text",
    "b2_border",
    "b2_inner",
    "b2_text",
    "cutout_rim",
]


def _swatch_column_x(atlas_size: int = ATLAS_SIZE) -> Tuple[int, int]:
    """Return (x0, x1) for the right-hand solid swatch column scaled to `atlas_size`."""
    margin = max(12, atlas_size // 64)
    col_w = max(64, int(round(atlas_size * 0.095)))
    x1 = atlas_size - margin
    x0 = x1 - col_w
    return x0, x1


def _swatch_rect(index: int, atlas_size: int = ATLAS_SIZE) -> Tuple[int, int, int, int]:
    x0, x1 = _swatch_column_x(atlas_size)
    n = len(SWATCH_KEYS)
    margin = max(16, atlas_size // 42)
    gap = max(16, atlas_size // 50)
    avail_h = atlas_size - 2 * margin - (n - 1) * gap
    tile_h = max(32, avail_h // n)
    y0 = margin + index * (tile_h + gap)
    y1 = min(atlas_size - margin, y0 + tile_h)
    return (x0, y0, x1, y1)


def _px_to_uv(x_px: float, y_px: float, size: int = ATLAS_SIZE) -> Tuple[float, float]:
    """Convert PIL top-left pixel coordinates to OBJ/Trimesh V-up UV coordinates."""
    u = float(x_px) / float(size)
    v = 1.0 - (float(y_px) / float(size))
    return u, v


def _rasterize_polys_coverage(
    polys,
    bounds: Tuple[float, float, float, float],
    out_w: int,
    out_h: int,
    ss: int = 4,
) -> np.ndarray:
    """Rasterize Shapely polygons with ss x ss supersampling into float32 coverage [0, 1]."""
    sw, sh = out_w * ss, out_h * ss
    minx, miny, maxx, maxy = bounds
    span_x = max(maxx - minx, 1e-8)
    span_y = max(maxy - miny, 1e-8)
    mask = np.zeros((sh, sw), dtype=np.uint8)

    def _to_px(ring) -> np.ndarray:
        arr = np.asarray(ring, dtype=np.float64)
        px = (arr[:, 0] - minx) / span_x * sw
        py = (1.0 - (arr[:, 1] - miny) / span_y) * sh
        return np.round(np.column_stack([px, py])).astype(np.int32)

    for p in polys:
        if p is None or p.is_empty:
            continue
        cv2.fillPoly(mask, [_to_px(p.exterior.coords)], 255)
        for hr in p.interiors:
            cv2.fillPoly(mask, [_to_px(hr.coords)], 0)

    return mask.reshape(out_h, ss, out_w, ss).mean(axis=(1, 3)).astype(np.float32) / 255.0


def render_bubble_front_texture(
    spec: BubbleFrontTextureSpec,
    out_w: int,
    out_h: int,
    pad: int,
    ss: int = 4,
) -> Image.Image:
    """Render a 4x-supersampled gamma-correct anti-aliased bubble front face with outer dilation pad.

    The padded border inherits the bubble's exact edge color (border_color or inner_color if borderless)
    so GPU bilinear/mipmap sampling across silhouette boundaries NEVER bleeds white or neighbor islands.
    """
    out_w = max(8, int(out_w))
    out_h = max(8, int(out_h))
    pad = max(0, int(pad))
    ss = max(1, min(int(ss), 4))

    border_rgb = np.asarray(hex_to_rgb(spec.border_color, (17, 24, 39)), dtype=np.uint8)
    inner_rgb = np.asarray(hex_to_rgb(spec.inner_color, (255, 255, 255)), dtype=np.uint8)
    text_rgb = np.asarray(hex_to_rgb(spec.text_color, (17, 24, 39)), dtype=np.uint8)

    bg_rgb = border_rgb if spec.has_border else inner_rgb
    canvas = np.empty((out_h + 2 * pad, out_w + 2 * pad, 3), dtype=np.uint8)
    canvas[:, :] = bg_rgb

    # Linear-space blending preserves Impact thin stroke weight & prevents dark halo erosion
    cur_lin = np.broadcast_to(_srgb_to_linear(bg_rgb)[None, None, :], (out_h, out_w, 3)).copy()

    if spec.has_border and spec.inner_poly is not None:
        inner_cov = _rasterize_polys_coverage([spec.inner_poly], spec.bounds, out_w, out_h, ss=ss)
        inner_lin = _srgb_to_linear(inner_rgb)[None, None, :]
        cur_lin = cur_lin * (1.0 - inner_cov[:, :, None]) + inner_lin * inner_cov[:, :, None]

    if spec.text_polys:
        text_cov = _rasterize_polys_coverage(spec.text_polys, spec.bounds, out_w, out_h, ss=ss)
        text_lin = _srgb_to_linear(text_rgb)[None, None, :]
        cur_lin = cur_lin * (1.0 - text_cov[:, :, None]) + text_lin * text_cov[:, :, None]

    canvas[pad : pad + out_h, pad : pad + out_w] = _linear_to_srgb(cur_lin)
    return Image.fromarray(canvas, mode="RGB")


def _fit_size_preserve_aspect(src_w: int, src_h: int, max_w: int, max_h: int, allow_upscale: bool = False) -> Tuple[int, int]:
    """Return integer (w, h) preserving exact aspect ratio inside (max_w, max_h)."""
    src_w = max(1, int(src_w))
    src_h = max(1, int(src_h))
    max_w = max(1, int(max_w))
    max_h = max(1, int(max_h))
    scale = min(max_w / float(src_w), max_h / float(src_h))
    if not allow_upscale:
        scale = min(1.0, scale)
    return max(1, int(round(src_w * scale))), max(1, int(round(src_h * scale)))


def _pad_and_voronoi_cutout(
    cutout_rgba: Image.Image,
    target_w: int,
    target_h: int,
    pad: int,
    rim_rgb: Tuple[int, int, int],
) -> Image.Image:
    """Preserve native cutout pixels (only non-ringing INTER_AREA if shrinking) and Voronoi-dilate."""
    src_arr = np.asarray(cutout_rgba.convert("RGBA"), dtype=np.uint8)
    sh, sw = src_arr.shape[:2]
    if target_w == sw and target_h == sh:
        work = src_arr
    elif target_w <= sw and target_h <= sh:
        work = cv2.resize(src_arr, (target_w, target_h), interpolation=cv2.INTER_AREA)
    else:
        work = cv2.resize(src_arr, (target_w, target_h), interpolation=cv2.INTER_LINEAR)

    padded = np.zeros((target_h + 2 * pad, target_w + 2 * pad, 4), dtype=np.uint8)
    padded[pad : pad + target_h, pad : pad + target_w] = work
    return voronoi_dilate_rgba(Image.fromarray(padded, mode="RGBA"), fill_rgb=rim_rgb)


def pack_atlas_and_merge(
    parts: List[TaggedPart],
    colors: Dict[str, str],
    cutout_rgba: Optional[Image.Image] = None,
    atlas_size: int = ATLAS_SIZE,
    front_tex_specs: Optional[List[BubbleFrontTextureSpec]] = None,
) -> Tuple[trimesh.Trimesh, Image.Image]:
    """Pack aspect-preserving cutout + 4x-SSAA bubble front textures + swatches into a 1024/2048 RGB atlas."""
    if not parts:
        raise ValueError("Cannot pack atlas with zero geometry parts.")

    size = int(atlas_size)
    pad = max(20, size // 42)  # ~24px at 1024, ~48px at 2048 -> clean mipmaps through LOD 5+
    col_x0, _col_x1 = _swatch_column_x(size)
    content_w = col_x0 - pad
    inner_max_w = max(64, content_w - 2 * pad)

    rim_rgb = hex_to_rgb(colors.get("cutout_rim", "#ffffff"), (255, 255, 255))
    specs = list(front_tex_specs or [])

    atlas = Image.new("RGB", (size, size), rim_rgb)
    draw = ImageDraw.Draw(atlas)

    # Track per-island pixel regions (inner unpadded box inside atlas PIL coordinates)
    island_uv_rects: Dict[str, Tuple[float, float, float, float]] = {}
    used_area = 0.0
    max_text_texel_h = 0

    # --- Compute aspect-preserving island sizes stacked vertically in content column ---
    n_bubbles = len(specs)
    has_cutout = cutout_rgba is not None
    n_islands = n_bubbles + (1 if has_cutout else 0)
    gutter = 8  # extra safety gutter between padded islands so BC1 4x4 blocks never straddle tiles
    avail_total_h = max(64, size - 2 * pad - max(0, n_islands - 1) * (2 * pad + gutter))

    # Give bubble front textures full width first (sharp text is highest priority),
    # capping total bubble band height so the cutout always retains ample vertical resolution.
    bubble_sizes: List[Tuple[int, int]] = []
    if n_bubbles > 0:
        max_bubble_share = 0.42 if has_cutout else 0.90
        max_per_bubble_h = max(64, int(avail_total_h * max_bubble_share / n_bubbles))
        for sp in specs:
            bx0, by0, bx1, by1 = sp.bounds
            bw_world = max(bx1 - bx0, 1e-4)
            bh_world = max(by1 - by0, 1e-4)
            # Compute ideal full-width dimensions preserving exact aspect ratio
            ideal_w = inner_max_w
            ideal_h = max(16, int(round(ideal_w * (bh_world / bw_world))))
            if ideal_h > max_per_bubble_h:
                ideal_h = max_per_bubble_h
                ideal_w = max(16, int(round(ideal_h * (bw_world / bh_world))))
            bubble_sizes.append((ideal_w, ideal_h))

    used_bubble_h = sum(h for _, h in bubble_sizes)
    rem_h_for_cutout = max(64, avail_total_h - used_bubble_h)

    cur_y = pad

    # 1. Paste Voronoi-dilated aspect-preserving cutout island (NO stretching, NO Lanczos ringing)
    if has_cutout and cutout_rgba is not None:
        src_w, src_h = cutout_rgba.size
        cw, ch = _fit_size_preserve_aspect(src_w, src_h, inner_max_w, rem_h_for_cutout, allow_upscale=False)
        cut_tile = _pad_and_voronoi_cutout(cutout_rgba, cw, ch, pad=pad, rim_rgb=rim_rgb)
        paste_x = pad + (inner_max_w - cw) // 2
        paste_y = cur_y
        atlas.paste(cut_tile, (paste_x - pad, paste_y - pad))
        u0, v_top = _px_to_uv(paste_x + 0.5, paste_y + 0.5, size=size)
        u1, v_bot = _px_to_uv(paste_x + cw - 0.5, paste_y + ch - 0.5, size=size)
        island_uv_rects["cutout_front_back"] = (u0, v_bot, u1, v_top)
        used_area += float(cut_tile.size[0] * cut_tile.size[1])
        cur_y += ch + 2 * pad + gutter

    # 2. Render & paste 4x-supersampled bubble front textures
    for sp, (bw_px, bh_px) in zip(specs, bubble_sizes):
        tile = render_bubble_front_texture(sp, out_w=bw_px, out_h=bh_px, pad=pad, ss=4)
        paste_x = pad + (inner_max_w - bw_px) // 2
        paste_y = cur_y
        atlas.paste(tile, (paste_x - pad, paste_y - pad))
        u0, v_top = _px_to_uv(paste_x + 0.5, paste_y + 0.5, size=size)
        u1, v_bot = _px_to_uv(paste_x + bw_px - 0.5, paste_y + bh_px - 0.5, size=size)
        island_uv_rects[sp.material_key] = (u0, v_bot, u1, v_top)
        used_area += float(tile.size[0] * tile.size[1])
        cur_y += bh_px + 2 * pad + gutter

        if sp.text_polys:
            ty_min = min(p.bounds[1] for p in sp.text_polys)
            ty_max = max(p.bounds[3] for p in sp.text_polys)
            b_h = max(sp.bounds[3] - sp.bounds[1], 1e-6)
            est_h = int(round(((ty_max - ty_min) / b_h) * bh_px))
            max_text_texel_h = max(max_text_texel_h, est_h)

    # Fill unused bottom-left background neutrally matching b1_inner if no cutout or bubble used it
    if not has_cutout and n_bubbles == 0:
        draw.rectangle([0, 0, col_x0 - 1, size - 1], fill=rim_rgb)

    # 3. Draw padded solid-color swatch tiles in the right column
    swatch_centers_uv: Dict[str, Tuple[float, float]] = {}
    for idx, key in enumerate(SWATCH_KEYS):
        rx0, ry0, rx1, ry1 = _swatch_rect(idx, atlas_size=size)
        rgb = hex_to_rgb(colors.get(key, "#ffffff"))
        draw.rectangle([rx0, ry0, rx1, ry1], fill=rgb)
        swatch_centers_uv[key] = _px_to_uv((rx0 + rx1) * 0.5, (ry0 + ry1) * 0.5, size=size)
        used_area += float((rx1 - rx0) * (ry1 - ry0))

    # Store utilization metrics cleanly on PIL image metadata (zero breaking change to return tuple)
    atlas.info["uv_utilization_pct"] = round(min(100.0, 100.0 * used_area / float(size * size)), 1)
    atlas.info["text_texel_height"] = int(max_text_texel_h)

    # 4. Remap every part's UVs into the atlas and merge into a single Trimesh
    all_verts: List[np.ndarray] = []
    all_faces: List[np.ndarray] = []
    all_uvs: List[np.ndarray] = []
    v_offset = 0

    for p in parts:
        verts = np.asarray(p.mesh.vertices, dtype=np.float64)
        faces = np.asarray(p.mesh.faces, dtype=np.int64)
        n_v = len(verts)
        if n_v == 0 or len(faces) == 0:
            continue

        rect_uv = island_uv_rects.get(p.material_key)
        if rect_uv is not None and p.local_uv is not None:
            u0, v_bot, u1, v_top = rect_uv
            luv = np.clip(np.asarray(p.local_uv, dtype=np.float64), 0.0, 1.0)
            uv = np.column_stack(
                [
                    u0 + luv[:, 0] * (u1 - u0),
                    v_bot + luv[:, 1] * (v_top - v_bot),
                ]
            )
        else:
            su, sv = swatch_centers_uv.get(p.material_key, swatch_centers_uv["b1_inner"])
            uv = np.tile(np.array([[su, sv]], dtype=np.float64), (n_v, 1))

        all_verts.append(verts)
        all_faces.append(faces + v_offset)
        all_uvs.append(uv)
        v_offset += n_v

    merged_verts = np.vstack(all_verts)
    merged_faces = np.vstack(all_faces)
    merged_uvs = np.vstack(all_uvs)

    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=atlas,
        baseColorFactor=[1.0, 1.0, 1.0, 1.0],
        metallicFactor=0.0,
        roughnessFactor=0.90,
    )
    visual = trimesh.visual.TextureVisuals(uv=merged_uvs, material=material)
    merged = trimesh.Trimesh(vertices=merged_verts, faces=merged_faces, visual=visual, process=False)
    return merged, atlas
