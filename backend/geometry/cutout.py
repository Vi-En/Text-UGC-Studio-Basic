from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
from shapely.affinity import scale as shp_scale, translate as shp_translate
from shapely.geometry import Polygon, box as shp_box
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union
import trimesh

from backend.geometry.mesh_utils import (
    TaggedPart,
    clean_ring_coords,
    extrude_polygon_2d,
    extract_polygons,
)
from backend.geometry.models import CutoutConfig, TailSide


@dataclass
class CutoutBuildResult:
    """3D cutout geometry (front/back textured + side rim) with placement metadata."""

    parts: List[TaggedPart]
    poly_2d: Polygon
    bounds_3d: Tuple[np.ndarray, np.ndarray]  # (min_xyz, max_xyz)
    placement_center: Tuple[float, float, float]
    side_used: Optional[str] = None
    overlap_volume: float = 0.0
    facing_normal_z: float = 1.0


def _extract_cutout_polygons(rgba: Image.Image, simplify_tolerance_px: float = 1.5) -> List[Polygon]:
    """Extract clean exterior + hole Shapely polygons from a cutout RGBA image alpha mask.

    Uses a 2x-upsampled Gaussian-smoothed alpha field for smooth sub-pixel contours (eliminates
    jagged 90-degree pixel stair-steps) and preserves delicate hair strands without MORPH_OPEN erosion.
    Coordinates are returned in image pixel space with Y flipped upward:
      x in [0, w], y in [0, h] (y=0 at image bottom, y=h at image top).
    """
    arr = np.asarray(rgba.convert("RGBA"), dtype=np.uint8)
    h, w = arr.shape[:2]
    raw_alpha = arr[:, :, 3]

    # Close only tiny 1px pinholes without eroding delicate hair tips
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    alpha_closed = cv2.morphologyEx(raw_alpha, cv2.MORPH_CLOSE, k_close, iterations=1)

    # 2x supersampled smooth alpha field gives sub-pixel contour precision
    ss = 2 if max(w, h) <= 1600 else 1
    if ss == 2:
        up = cv2.resize(alpha_closed, (w * 2, h * 2), interpolation=cv2.INTER_LINEAR)
        up = cv2.GaussianBlur(up, (0, 0), sigmaX=0.8, sigmaY=0.8)
        alpha = (up >= 140).astype(np.uint8) * 255
        inv_ss = 0.5
    else:
        alpha = (alpha_closed >= 140).astype(np.uint8) * 255
        inv_ss = 1.0

    contours, hierarchy = cv2.findContours(alpha, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if not contours or hierarchy is None:
        # Fallback to full rectangle if alpha is completely opaque
        return [shp_box(0.0, 0.0, float(w), float(h))]

    hier = hierarchy[0]
    polys: List[Polygon] = []

    for idx, cnt in enumerate(contours):
        # Only process top-level outer contours (parent == -1)
        if hier[idx][3] != -1:
            continue
        if len(cnt) < 3:
            continue
        pts = cnt.reshape(-1, 2).astype(np.float64) * inv_ss
        # Convert PIL Y-down to 3D Y-up
        pts[:, 1] = float(h) - pts[:, 1]
        cr = clean_ring_coords(pts)
        if len(cr) < 3:
            continue

        # Gather direct child hole contours
        holes = []
        child_idx = hier[idx][2]
        while child_idx != -1:
            hcnt = contours[child_idx]
            if len(hcnt) >= 3:
                hpts = hcnt.reshape(-1, 2).astype(np.float64) * inv_ss
                hpts[:, 1] = float(h) - hpts[:, 1]
                hcr = clean_ring_coords(hpts)
                if len(hcr) >= 3:
                    hp = Polygon(hcr)
                    if hp.area > 30.0:
                        holes.append(hcr)
            child_idx = hier[child_idx][0]

        poly = Polygon(cr, holes=holes)
        if not poly.is_valid:
            poly = poly.buffer(0)
        for sp in extract_polygons(poly):
            if sp.area > 25.0:
                polys.append(sp)

    if not polys:
        return [shp_box(0.0, 0.0, float(w), float(h))]

    # Keep largest component + meaningful secondary pieces (> 3% of max area)
    max_area = max(p.area for p in polys)
    kept = [p for p in polys if p.area >= max_area * 0.03]

    # Simplify contours to keep triangle budget compact while preserving silhouette
    simplified: List[Polygon] = []
    for p in kept:
        sp = p.simplify(simplify_tolerance_px, preserve_topology=True)
        if not sp.is_valid:
            sp = sp.buffer(0)
        simplified.extend(extract_polygons(sp))

    return simplified if simplified else kept


def _split_cap_and_rim_parts(
    mesh: trimesh.Trimesh,
    uv: np.ndarray,
    cap_key: str,
    rim_key: str,
    back_mode: str = "double_sided",
) -> List[TaggedPart]:
    """Separate textured cutout face(s) from solid rim/back faces according to back_mode.

    - double_sided: both +Z front and -Z back caps display the cutout image texture.
    - solid_back:   +Z front cap keeps image texture; -Z back cap uses solid rim color.
    - cull_back:    +Z front cap keeps image texture; -Z back cap faces are completely removed.
    """
    normals = mesh.face_normals
    is_front = normals[:, 2] > 0.7
    is_back = normals[:, 2] < -0.7
    is_rim = ~(is_front | is_back)

    if back_mode == "solid_back":
        cap_mask = is_front
        rim_mask = is_rim | is_back
    elif back_mode == "cull_back":
        cap_mask = is_front
        rim_mask = is_rim
    else:
        cap_mask = is_front | is_back
        rim_mask = is_rim

    parts: List[TaggedPart] = []
    for mask, key, keep_uv in ((cap_mask, cap_key, True), (rim_mask, rim_key, False)):
        if not np.any(mask):
            continue
        f_sub = mesh.faces[mask]
        used, inv = np.unique(f_sub.ravel(), return_inverse=True)
        sm = trimesh.Trimesh(vertices=mesh.vertices[used], faces=inv.reshape(-1, 3), process=False)
        sm_uv = uv[used].copy() if keep_uv else None
        parts.append(TaggedPart(mesh=sm, material_key=key, local_uv=sm_uv))

    return parts


def build_cutout_mesh(
    rgba_img: Image.Image,
    cutout_cfg: CutoutConfig,
    simplify_multiplier: float = 1.0,
) -> Tuple[List[TaggedPart], Polygon]:
    """Build a centered, watertight 3D extruded cutout mesh facing +Z.

    Handles horizontal mirror flip (`flip_x=True`) cleanly:
    - Mirrors vertex X coordinates (`x -> -x`)
    - Reverses triangle winding (`(a, b, c) -> (a, c, b)`) so normals remain outward-facing
    - Keeps original vertex UVs attached to vertices (NO `u = 1 - u` double-flip!)
    """
    w, h = rgba_img.size
    base_tol = max(0.75, max(w, h) * 0.0020) * float(simplify_multiplier)

    polys_px = _extract_cutout_polygons(rgba_img, simplify_tolerance_px=base_tol)

    # Adaptive simplification loop so cutout stays well under Roblox's 4000-tri budget
    target_max_tris = 1600 if simplify_multiplier <= 1.05 else 650
    for _ in range(5):
        total_verts = sum(len(p.exterior.coords) + sum(len(hr.coords) for hr in p.interiors) for p in polys_px)
        est_tris = total_verts * 4  # upper bound: ~2n caps + 2n sides
        if est_tris <= target_max_tris:
            break
        base_tol *= 1.55
        polys_px = _extract_cutout_polygons(rgba_img, simplify_tolerance_px=base_tol)

    # Scale & center strictly to the OPAQUE silhouette polygon bounds (NOT empty canvas padding!)
    poly_union = unary_union(polys_px)
    p_minx, p_miny, p_maxx, p_maxy = poly_union.bounds
    p_h = max(float(p_maxy - p_miny), 1.0)
    unit_scale = float(cutout_cfg.scale) / p_h
    cx_px = (p_minx + p_maxx) * 0.5
    cy_px = (p_miny + p_maxy) * 0.5
    thick = max(0.015, float(cutout_cfg.thickness))

    cap_parts: List[TaggedPart] = []
    rim_parts: List[TaggedPart] = []
    world_polys: List[Polygon] = []

    for p_px in polys_px:
        # Extrude in pixel space (with exact [0, 1] UVs derived from full cropped image bounds)
        m, uv = extrude_polygon_2d(
            p_px,
            z_min=-thick * 0.5,
            z_max=thick * 0.5,
            uv_bounds=(0.0, 0.0, float(w), float(h)),
        )
        if m is None or uv is None or len(m.faces) == 0:
            continue

        # Center & scale vertices into Roblox studs
        verts = m.vertices.copy()
        verts[:, 0] = (verts[:, 0] - cx_px) * unit_scale
        verts[:, 1] = (verts[:, 1] - cy_px) * unit_scale
        faces = m.faces.copy()

        # Horizontal mirror flip: negate X and reverse triangle winding; keep UVs intact!
        if cutout_cfg.flip_x:
            verts[:, 0] = -verts[:, 0]
            faces = faces[:, [0, 2, 1]]

        m_world = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
        if m_world.is_watertight and m_world.volume < 0:
            m_world.invert()

        sub = _split_cap_and_rim_parts(
            m_world,
            uv,
            cap_key="cutout_front_back",
            rim_key="cutout_rim",
            back_mode=cutout_cfg.back_mode,
        )
        for sp in sub:
            if sp.material_key == "cutout_front_back":
                cap_parts.append(sp)
            else:
                rim_parts.append(sp)

        wp = shp_translate(p_px, xoff=-cx_px, yoff=-cy_px)
        wp = shp_scale(wp, xfact=unit_scale, yfact=unit_scale, origin=(0.0, 0.0))
        if cutout_cfg.flip_x:
            wp = shp_scale(wp, xfact=-1.0, yfact=1.0, origin=(0.0, 0.0))
        world_polys.append(wp)

    # Concatenate caps (preserving UVs) and rims separately
    from backend.geometry.mesh_utils import concatenate_parts

    out_parts: List[TaggedPart] = []
    c_cat = concatenate_parts(cap_parts, "cutout_front_back")
    r_cat = concatenate_parts(rim_parts, "cutout_rim")
    if c_cat is not None:
        out_parts.append(c_cat)
    if r_cat is not None:
        out_parts.append(r_cat)

    merged_poly_geom = unary_union(world_polys) if world_polys else shp_box(-0.2, -0.2, 0.2, 0.2)
    merged_polys = extract_polygons(merged_poly_geom)
    final_poly = max(merged_polys, key=lambda p: p.area) if merged_polys else shp_box(-0.2, -0.2, 0.2, 0.2)

    return out_parts, final_poly


def _cutout_base_x_span(cutout_poly: Polygon) -> Tuple[float, float]:
    """Return (base_minx, base_maxx) relative to cutout_poly bbox center X within its bottom 15% height."""
    c_minx, c_miny, c_maxx, c_maxy = cutout_poly.bounds
    c_cx = (c_minx + c_maxx) * 0.5
    c_h = max(c_maxy - c_miny, 1e-6)
    base_slice = shp_box(c_minx - 0.1, c_miny - 0.01, c_maxx + 0.1, c_miny + c_h * 0.15)
    base_hit = cutout_poly.intersection(base_slice)
    if not base_hit.is_empty:
        bx0, _, bx1, _ = base_hit.bounds
        return float(bx0 - c_cx), float(bx1 - c_cx)
    return float(c_minx - c_cx), float(c_maxx - c_cx)


def place_and_fuse_cutout(
    cutout_parts: List[TaggedPart],
    cutout_poly: Polygon,
    anchor_poly: BaseGeometry,
    bubble_z_center: float,
    tail_side: TailSide,
    cutout_cfg: CutoutConfig,
    bubble_depth: float = 0.048,
    poly_b1: Optional[Polygon] = None,
    poly_b2: Optional[Polygon] = None,
) -> CutoutBuildResult:
    """Snap cutout forward-facing (+Z) and fused directly into the target bubble edge.

    - `top`: horizontally centered by default, nudged left/right via `offset_x` (clamped so it stays fused).
    - `bottom`: horizontally centered by default, nudged left/right via `offset_x` (clamped so it stays fused).
    - `side`: snaps to the OPPOSING side of the bubble's tail (`left` tail -> `right` side; `right` tail -> `left` side).
    - `ledge`: in double-bubble mode, seats the cutout ON TOP of the exposed end-side of Bubble 2
      (beside Bubble 1) to consume that empty shelf space and keep total height compact.
    - `standalone`: centered at (0, 0, 0).
    """
    from backend.geometry.mesh_utils import translate_parts

    # Prevent coplanar Z-fighting and (for ledge mode) keep cutout cleanly behind Bubble 1 & 2 front faces
    if cutout_cfg.anchor != "standalone":
        cur_t = max(0.015, float(cutout_cfg.thickness))
        if cutout_cfg.anchor == "ledge":
            max_ledge_t = max(0.012, float(bubble_depth) - 0.004)
            if cur_t > max_ledge_t or abs(cur_t - float(bubble_depth)) < 0.003:
                z_ratio = max_ledge_t / cur_t
                for cp in cutout_parts:
                    nv = cp.mesh.vertices.copy()
                    nv[:, 2] *= z_ratio
                    cp.mesh.vertices = nv
        elif abs(cur_t - float(bubble_depth)) < 0.003:
            target_t = max(0.012, float(bubble_depth) - 0.004)
            z_ratio = target_t / cur_t
            for cp in cutout_parts:
                nv = cp.mesh.vertices.copy()
                nv[:, 2] *= z_ratio
                cp.mesh.vertices = nv

    c_minx, c_miny, c_maxx, c_maxy = cutout_poly.bounds
    c_w = c_maxx - c_minx
    c_h = c_maxy - c_miny
    c_cx = (c_minx + c_maxx) * 0.5
    c_cy = (c_miny + c_maxy) * 0.5

    if cutout_cfg.anchor == "standalone":
        translate_parts(cutout_parts, dx=-c_cx, dy=-c_cy, dz=0.0)
        moved_poly = shp_translate(cutout_poly, xoff=-c_cx, yoff=-c_cy)
        all_v = np.vstack([p.mesh.vertices for p in cutout_parts])
        return CutoutBuildResult(
            parts=cutout_parts,
            poly_2d=moved_poly,
            bounds_3d=(all_v.min(axis=0), all_v.max(axis=0)),
            placement_center=(0.0, 0.0, 0.0),
            side_used="standalone",
            overlap_volume=0.0,
            facing_normal_z=1.0,
        )

    a_minx, a_miny, a_maxx, a_maxy = anchor_poly.bounds
    a_cx = (a_minx + a_maxx) * 0.5
    a_cy = (a_miny + a_maxy) * 0.5
    a_w = a_maxx - a_minx
    a_h = a_maxy - a_miny

    embed = max(0.015, float(cutout_cfg.fusion_embed))
    margin_x = min(0.18, a_w * 0.22)
    margin_y = min(0.18, a_h * 0.22)

    dx = 0.0
    dy = 0.0
    side_used = cutout_cfg.anchor

    if cutout_cfg.anchor == "top":
        # Center X by default; allow incremental left/right offset clamped to keep connected
        target_cx = float(np.clip(a_cx + cutout_cfg.offset_x, a_minx + margin_x, a_maxx - margin_x))
        dx = target_cx - c_cx
        # Intersect bubble with cutout's X strip to find the exact top contact height
        strip = shp_box(target_cx - c_w * 0.48, a_miny - 1.0, target_cx + c_w * 0.48, a_maxy + 1.0)
        hit = anchor_poly.intersection(strip)
        if not hit.is_empty:
            y_contact = hit.bounds[3]
        else:
            y_contact = a_maxy
        # Ensure cutout overlaps downward into bubble by at least `embed`
        extra_y = min(0.0, float(cutout_cfg.offset_y))  # only allows pushing further IN, never floating away
        target_min_y = y_contact - embed + extra_y
        dy = target_min_y - c_miny

    elif cutout_cfg.anchor == "bottom":
        target_cx = float(np.clip(a_cx + cutout_cfg.offset_x, a_minx + margin_x, a_maxx - margin_x))
        dx = target_cx - c_cx
        strip = shp_box(target_cx - c_w * 0.48, a_miny - 1.0, target_cx + c_w * 0.48, a_maxy + 1.0)
        hit = anchor_poly.intersection(strip)
        if not hit.is_empty:
            # Prefer body bottom rather than dangling far tip of tail if cutout isn't directly over tail tip
            y_contact = hit.bounds[1]
        else:
            y_contact = a_miny
        extra_y = max(0.0, float(cutout_cfg.offset_y))  # only allows pushing further IN
        target_max_y = y_contact + embed + extra_y
        dy = target_max_y - c_maxy

    elif cutout_cfg.anchor == "ledge" and poly_b2 is not None and poly_b1 is not None:
        # Seat cutout strictly ON TOP of Bubble 2's exposed shelf beside Bubble 1:
        # - NEVER hangs past Bubble 2's outer X boundary (keeps bubble width & scale identical to `top` mode!)
        # - BOTH corners of the cutout's bottom base stay buried inside Bubble 2 (zero visible flat cutoff!)
        side_dir = -1.0 if tail_side == "right" else 1.0
        side_used = "right_ledge" if side_dir > 0 else "left_ledge"
        b1_minx, _b1_miny, b1_maxx, _b1_maxy = poly_b1.bounds
        b2_minx, b2_miny, b2_maxx, b2_maxy = poly_b2.bounds
        b2_h = max(b2_maxy - b2_miny, 0.25)
        b2_r = b2_h * 0.5
        outer_inset = b2_r * 0.32  # keeps bottom cutoff corners strictly inside Bubble 2's curved pill end
        base_left_rel, base_right_rel = _cutout_base_x_span(cutout_poly)

        # Use Bubble 2 specifically as the fusion anchor so overlap guarantees solid shelf contact
        anchor_poly = poly_b2
        if side_dir > 0:
            max_cx_body = b2_maxx - c_w * 0.5
            max_cx_base = (b2_maxx - outer_inset) - base_right_rel
            max_cx = max(b2_minx + c_w * 0.5, min(max_cx_body, max_cx_base))
            min_cx = min(max_cx, b2_minx + c_w * 0.5)
            # Center inside exposed ledge [b1_maxx, b2_maxx - outer_inset]; tuck gently behind Bubble 1 if wider
            ideal_cx = (b1_maxx + (b2_maxx - outer_inset)) * 0.5
            base_cx = min(max_cx, max(ideal_cx, b1_maxx + c_w * 0.5 - embed))
            target_cx = float(np.clip(base_cx + cutout_cfg.offset_x, min_cx, max_cx))
        else:
            min_cx_body = b2_minx + c_w * 0.5
            min_cx_base = (b2_minx + outer_inset) - base_left_rel
            min_cx = min(b2_maxx - c_w * 0.5, max(min_cx_body, min_cx_base))
            max_cx = max(min_cx, b2_maxx - c_w * 0.5)
            ideal_cx = ((b2_minx + outer_inset) + b1_minx) * 0.5
            base_cx = max(min_cx, min(ideal_cx, b1_minx - c_w * 0.5 + embed))
            target_cx = float(np.clip(base_cx + cutout_cfg.offset_x, min_cx, max_cx))

        dx = target_cx - c_cx
        # Sample Bubble 2's top surface across the cutout's bottom base footprint (left, center, right)
        # and take the LOWEST contact Y so BOTH bottom cutoff corners are buried cleanly inside Bubble 2!
        bx0 = target_cx + base_left_rel
        bx1 = target_cx + base_right_rel
        sample_ys: List[float] = []
        for sx in (bx0, (bx0 + bx1) * 0.5, bx1):
            col = shp_box(sx - 0.005, b2_miny - 1.0, sx + 0.005, b2_maxy + 1.0)
            col_hit = poly_b2.intersection(col)
            if not col_hit.is_empty:
                sample_ys.append(float(col_hit.bounds[3]))
        y_contact = min(sample_ys) if sample_ys else b2_maxy
        extra_y = min(0.0, float(cutout_cfg.offset_y))  # only tucks further down into Bubble 2
        target_min_y = y_contact - max(embed, 0.045) + extra_y
        dy = target_min_y - c_miny

    elif cutout_cfg.anchor in ("side", "ledge"):
        # Snap strictly to the OPPOSING side of the bubble's tail (also graceful fallback for ledge in single-bubble mode)
        side_dir = -1.0 if tail_side == "right" else 1.0
        side_used = "right" if side_dir > 0 else "left"
        target_cy = float(np.clip(a_cy + cutout_cfg.offset_y, a_miny + margin_y, a_maxy - margin_y))
        dy = target_cy - c_cy
        strip = shp_box(a_minx - 1.0, target_cy - c_h * 0.48, a_maxx + 1.0, target_cy + c_h * 0.48)
        hit = anchor_poly.intersection(strip)
        if side_dir > 0:
            x_contact = hit.bounds[2] if not hit.is_empty else a_maxx
            # Allow user left/right nudge (`offset_x`), clamped so cutout remains fused (never detaches right)
            max_outward = x_contact - embed + c_w * 0.5
            min_inward = a_minx + margin_x
            target_cx = float(np.clip(max_outward + cutout_cfg.offset_x, min_inward, max_outward))
        else:
            x_contact = hit.bounds[0] if not hit.is_empty else a_minx
            min_outward = x_contact + embed - c_w * 0.5
            max_inward = a_maxx - margin_x
            target_cx = float(np.clip(min_outward + cutout_cfg.offset_x, min_outward, max_inward))
        dx = target_cx - c_cx

    dz = bubble_z_center
    translate_parts(cutout_parts, dx=dx, dy=dy, dz=dz)
    moved_poly = shp_translate(cutout_poly, xoff=dx, yoff=dy)

    # Guarantee 2D polygon intersection > 0 with the bubble (safety net against curved edge misses
    # and disjoint MultiPolygon double bubbles with positive gap_y)
    if not moved_poly.intersects(anchor_poly) or moved_poly.intersection(anchor_poly).area < 1e-4:
        mcx, mcy = moved_poly.centroid.x, moved_poly.centroid.y
        comps = extract_polygons(anchor_poly)
        if comps:
            nearest = min(comps, key=lambda p: np.hypot(p.centroid.x - mcx, p.centroid.y - mcy))
            acx, acy = nearest.centroid.x, nearest.centroid.y
        else:
            acx, acy = anchor_poly.centroid.x, anchor_poly.centroid.y
        vx, vy = acx - mcx, acy - mcy
        dist = max(float(np.hypot(vx, vy)), 1e-6)
        ux, uy = vx / dist, vy / dist
        step = max(0.02, embed * 0.5)
        for _ in range(60):
            translate_parts(cutout_parts, dx=ux * step, dy=uy * step, dz=0.0)
            moved_poly = shp_translate(moved_poly, xoff=ux * step, yoff=uy * step)
            if moved_poly.intersects(anchor_poly) and moved_poly.intersection(anchor_poly).area >= 1e-3:
                break

    inter_area = float(moved_poly.intersection(anchor_poly).area)
    all_v = np.vstack([p.mesh.vertices for p in cutout_parts])
    bmin, bmax = all_v.min(axis=0), all_v.max(axis=0)
    center = ((bmin + bmax) * 0.5).tolist()

    return CutoutBuildResult(
        parts=cutout_parts,
        poly_2d=moved_poly,
        bounds_3d=(bmin, bmax),
        placement_center=(float(center[0]), float(center[1]), float(center[2])),
        side_used=side_used,
        overlap_volume=inter_area * float(cutout_cfg.thickness),
        facing_normal_z=1.0,
    )
