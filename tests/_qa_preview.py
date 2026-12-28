from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
import trimesh


def simulate_bc1_compression(img_rgb: np.ndarray) -> np.ndarray:
    """Fast RGB565 4x4 BC1/DXT1 block compression simulation (4-color linear endpoints per block)."""
    h, w, _ = img_rgb.shape
    out = img_rgb.copy().astype(np.float32)
    h4, w4 = (h // 4) * 4, (w // 4) * 4
    if h4 == 0 or w4 == 0:
        return img_rgb.copy()
    blocks = out[:h4, :w4].reshape(h4 // 4, 4, w4 // 4, 4, 3).transpose(0, 2, 1, 3, 4).reshape(-1, 16, 3)
    lum = blocks[:, :, 0] * 0.299 + blocks[:, :, 1] * 0.587 + blocks[:, :, 2] * 0.114
    idx_min = np.argmin(lum, axis=1)
    idx_max = np.argmax(lum, axis=1)
    ar = np.arange(len(blocks))
    c0 = blocks[ar, idx_max]
    c1 = blocks[ar, idx_min]
    for c in (c0, c1):
        c[:, 0] = np.round(c[:, 0] * 31.0 / 255.0) * 255.0 / 31.0
        c[:, 1] = np.round(c[:, 1] * 63.0 / 255.0) * 255.0 / 63.0
        c[:, 2] = np.round(c[:, 2] * 31.0 / 255.0) * 255.0 / 31.0
    palette = np.stack([c0, c1, (2.0 * c0 + c1) / 3.0, (c0 + 2.0 * c1) / 3.0], axis=1)
    dists = np.sum((blocks[:, :, None, :] - palette[:, None, :, :]) ** 2, axis=3)
    best = np.argmin(dists, axis=2)
    recon = palette[ar[:, None], best]
    out[:h4, :w4] = recon.reshape(h4 // 4, w4 // 4, 4, 4, 3).transpose(0, 2, 1, 3, 4).reshape(h4, w4, 3)
    return np.clip(out, 0, 255).astype(np.uint8)


def _build_mip_chain(tex: np.ndarray) -> List[np.ndarray]:
    chain = [tex]
    cur = tex
    while min(cur.shape[0], cur.shape[1]) > 1:
        nh = max(1, cur.shape[0] // 2)
        nw = max(1, cur.shape[1] // 2)
        cur = cv2.resize(cur, (nw, nh), interpolation=cv2.INTER_AREA)
        chain.append(cur)
    return chain


def _sample_trilinear(chain: List[np.ndarray], u: np.ndarray, v: np.ndarray, lod: float) -> np.ndarray:
    lod = max(0.0, min(lod, len(chain) - 1.001))
    l0 = int(math.floor(lod))
    l1 = min(l0 + 1, len(chain) - 1)
    frac = lod - l0

    def _samp(img: np.ndarray) -> np.ndarray:
        H, W = img.shape[:2]
        x = np.clip(u * W - 0.5, 0.0, max(0.0, W - 1.001))
        y = np.clip((1.0 - v) * H - 0.5, 0.0, max(0.0, H - 1.001))
        x0 = np.floor(x).astype(np.int32)
        y0 = np.floor(y).astype(np.int32)
        x1 = np.minimum(x0 + 1, W - 1)
        y1 = np.minimum(y0 + 1, H - 1)
        fx = (x - x0)[:, None]
        fy = (y - y0)[:, None]
        c00 = img[y0, x0].astype(np.float32)
        c10 = img[y0, x1].astype(np.float32)
        c01 = img[y1, x0].astype(np.float32)
        c11 = img[y1, x1].astype(np.float32)
        return c00 * (1.0 - fx) * (1.0 - fy) + c10 * fx * (1.0 - fy) + c01 * (1.0 - fx) * fy + c11 * fx * fy

    return _samp(chain[l0]) * (1.0 - frac) + _samp(chain[l1]) * frac


def render_accessory_preview(
    mesh: trimesh.Trimesh,
    atlas_img: Image.Image,
    resolution: int = 420,
    occupancy: float = 0.935,
    msaa: int = 1,
    fov_deg: float = 25.0,
    distance_override: Optional[float] = None,
    simulate_roblox_downscale: bool = False,
    simulate_bc1: bool = False,
    bg_rgb: Tuple[int, int, int] = (198, 198, 198),
) -> Image.Image:
    """Local software perspective rasterizer with trilinear mipmaps (distinguishable from Roblox Studio).

    Use `msaa=1` to reproduce Roblox Studio Thumbnail Maker / zero-MSAA geometry aliasing, or
    `msaa=4` to simulate high-quality in-game anti-aliased rendering.
    """
    tex_np = np.asarray(atlas_img.convert("RGB"), dtype=np.uint8)
    if simulate_roblox_downscale and max(tex_np.shape[:2]) > 1024:
        tex_np = cv2.resize(tex_np, (tex_np.shape[1] // 2, tex_np.shape[0] // 2), interpolation=cv2.INTER_AREA)
    if simulate_bc1:
        tex_np = simulate_bc1_compression(tex_np)

    chain = _build_mip_chain(tex_np)
    A_H, A_W = tex_np.shape[:2]

    R = max(16, int(resolution)) * max(1, int(msaa))
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    uvs = np.asarray(mesh.visual.uv, dtype=np.float64)
    fn = np.asarray(mesh.face_normals, dtype=np.float64)

    keep = fn[:, 2] > 0.02
    faces = faces[keep]

    vmin, vmax = verts.min(axis=0), verts.max(axis=0)
    center = (vmin + vmax) * 0.5
    max_xy = max(float(vmax[0] - vmin[0]), float(vmax[1] - vmin[1]), 1e-4)
    depth = max(float(vmax[2] - vmin[2]), 1e-4)
    half_fov = math.radians(max(5.0, min(120.0, fov_deg)) * 0.5)
    cam_dist = float(distance_override) if distance_override is not None else (max_xy / occupancy) / (2.0 * math.tan(half_fov)) + depth * 0.5
    cam_z = center[2] + cam_dist
    focal = (R * 0.5) / math.tan(half_fov)

    dz = np.maximum(1e-3, cam_z - verts[:, 2])
    sx = (verts[:, 0] - center[0]) * (focal / dz) + R * 0.5
    sy = R * 0.5 - (verts[:, 1] - center[1]) * (focal / dz)
    sz = verts[:, 2]

    img = np.full((R, R, 3), bg_rgb, dtype=np.float32)
    zbuf = np.full((R, R), -1e9, dtype=np.float64)

    for f in faces:
        i0, i1, i2 = int(f[0]), int(f[1]), int(f[2])
        x0, y0, z0 = sx[i0], sy[i0], sz[i0]
        x1, y1, z1 = sx[i1], sy[i1], sz[i1]
        x2, y2, z2 = sx[i2], sy[i2], sz[i2]
        minx = max(0, int(math.floor(min(x0, x1, x2))))
        maxx = min(R - 1, int(math.ceil(max(x0, x1, x2))))
        miny = max(0, int(math.floor(min(y0, y1, y2))))
        maxy = min(R - 1, int(math.ceil(max(y0, y1, y2))))
        if minx > maxx or miny > maxy:
            continue
        denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denom) < 1e-12:
            continue

        du1 = (uvs[i1, 0] - uvs[i0, 0]) * A_W
        dv1 = (uvs[i1, 1] - uvs[i0, 1]) * A_H
        du2 = (uvs[i2, 0] - uvs[i0, 0]) * A_W
        dv2 = (uvs[i2, 1] - uvs[i0, 1]) * A_H
        uv_area = abs(du1 * dv2 - du2 * dv1)
        px_area = abs(denom)
        tpp = math.sqrt(max(uv_area / max(px_area, 1e-6), 1e-6))
        lod = max(0.0, math.log2(max(tpp, 1.0)))

        xs = np.arange(minx, maxx + 1, dtype=np.float64) + 0.5
        ys = np.arange(miny, maxy + 1, dtype=np.float64) + 0.5
        gx, gy = np.meshgrid(xs, ys)
        w0 = ((y1 - y2) * (gx - x2) + (x2 - x1) * (gy - y2)) / denom
        w1 = ((y2 - y0) * (gx - x2) + (x0 - x2) * (gy - y2)) / denom
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if not np.any(inside):
            continue

        zi = w0[inside] * z0 + w1[inside] * z1 + w2[inside] * z2
        py_idx, px_idx = np.where(inside)
        py_idx += miny
        px_idx += minx
        closer = zi > zbuf[py_idx, px_idx]
        if not np.any(closer):
            continue
        py_idx = py_idx[closer]
        px_idx = px_idx[closer]
        zbuf[py_idx, px_idx] = zi[closer]
        w0c = w0[inside][closer]
        w1c = w1[inside][closer]
        w2c = w2[inside][closer]
        uc = w0c * uvs[i0, 0] + w1c * uvs[i1, 0] + w2c * uvs[i2, 0]
        vc = w0c * uvs[i0, 1] + w1c * uvs[i1, 1] + w2c * uvs[i2, 1]
        img[py_idx, px_idx] = _sample_trilinear(chain, uc, vc, lod)

    out = np.clip(img, 0, 255).astype(np.uint8)
    if msaa > 1:
        out = cv2.resize(out, (resolution, resolution), interpolation=cv2.INTER_AREA)
    return Image.fromarray(out, mode="RGB")


def evaluate_thumbnail_metrics(
    img_rgb: Image.Image | np.ndarray,
    inner_rgb: Tuple[int, int, int],
    text_rgb: Tuple[int, int, int],
    bg_rgb: Tuple[int, int, int] = (198, 198, 198),
) -> Dict[str, float]:
    """Measure anti-aliased text transition pixel count, solid text count, and bounding-box occupancy."""
    arr = np.asarray(img_rgb, dtype=np.float32)
    h, w = arr.shape[:2]
    d_bg = np.linalg.norm(arr - np.asarray(bg_rgb, dtype=np.float32), axis=2)
    fg_ys, fg_xs = np.where(d_bg > 6.0)
    if len(fg_xs) == 0:
        return {"aa_transition_px": 0.0, "solid_text_px": 0.0, "width_occupancy_pct": 0.0, "height_occupancy_pct": 0.0}

    occ_w = 100.0 * (float(fg_xs.max() - fg_xs.min() + 1) / float(w))
    occ_h = 100.0 * (float(fg_ys.max() - fg_ys.min() + 1) / float(h))

    # Measure text AA specifically inside the lower half of the accessory (where bubble lives)
    roi = arr[h // 2 :, :]
    d_inner = np.linalg.norm(roi - np.asarray(inner_rgb, dtype=np.float32), axis=2)
    d_text = np.linalg.norm(roi - np.asarray(text_rgb, dtype=np.float32), axis=2)
    d_roi_bg = np.linalg.norm(roi - np.asarray(bg_rgb, dtype=np.float32), axis=2)
    aa_px = int(np.sum((d_inner > 25.0) & (d_text > 25.0) & (d_roi_bg > 25.0)))
    solid_px = int(np.sum(d_text <= 25.0))
    return {
        "aa_transition_px": float(aa_px),
        "solid_text_px": float(solid_px),
        "width_occupancy_pct": round(occ_w, 1),
        "height_occupancy_pct": round(occ_h, 1),
    }
