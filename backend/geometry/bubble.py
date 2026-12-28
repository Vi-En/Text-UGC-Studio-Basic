from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from shapely.affinity import scale as shp_scale, translate as shp_translate
from shapely.geometry import MultiPoint, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union
import trimesh

from backend.geometry.mesh_utils import (
    TaggedPart,
    build_flat_cap_mesh,
    build_ring_side_wall_mesh,
    clean_ring_coords,
    concatenate_parts,
    extract_polygons,
    extrude_geometry_to_parts,
    translate_parts,
)
from backend.geometry.models import BubbleItemConfig, BubbleLayout, TailSide


@dataclass
class BubbleFrontTextureSpec:
    """2D vector specification for a 4x-supersampled anti-aliased bubble front face atlas island."""

    material_key: str
    outer_poly: Polygon
    inner_poly: Optional[Polygon]
    text_polys: List[Polygon]
    bounds: Tuple[float, float, float, float]
    border_color: str
    inner_color: str
    text_color: str
    has_border: bool


@dataclass
class BubbleGeometryResult:
    """Output of single or double bubble construction with exact 2D polygons for cutout fusion."""

    parts: List[TaggedPart]
    poly_b1: Polygon
    poly_b2: Optional[Polygon]
    poly_overall: BaseGeometry
    b1_center: Tuple[float, float]
    b1_front_z: float
    b2_center: Optional[Tuple[float, float]]
    b2_front_z: Optional[float]
    z_center: float
    tail_side: TailSide
    tail_ref_y: float
    template_used: str
    text_inlaid_b1: bool = False
    text_inlaid_b2: bool = False
    front_tex_specs: Optional[List[BubbleFrontTextureSpec]] = None


def _cubic_bezier(
    p0: Tuple[float, float],
    c1: Tuple[float, float],
    c2: Tuple[float, float],
    p3: Tuple[float, float],
    steps: int,
) -> List[Tuple[float, float]]:
    """Sample a cubic Bezier curve excluding p0 (to avoid duplicate join vertices)."""
    pts: List[Tuple[float, float]] = []
    n = max(2, int(steps))
    for i in range(1, n + 1):
        t = i / n
        mt = 1.0 - t
        x = (
            mt**3 * p0[0]
            + 3.0 * mt**2 * t * c1[0]
            + 3.0 * mt * t**2 * c2[0]
            + t**3 * p3[0]
        )
        y = (
            mt**3 * p0[1]
            + 3.0 * mt**2 * t * c1[1]
            + 3.0 * mt * t**2 * c2[1]
            + t**3 * p3[1]
        )
        pts.append((float(x), float(y)))
    return pts


def _rounded_rect_polygon(
    width: float,
    height: float,
    radius: float,
    corner_segments: int = 20,
) -> Polygon:
    """Build a centered smooth pill/rounded rectangle 2D polygon."""
    hw = width / 2.0
    hh = height / 2.0
    r = max(0.04, min(radius, hw * 0.98, hh))

    pts: List[Tuple[float, float]] = []
    corners = [
        (hw - r, hh - r, 0.0, np.pi / 2.0),
        (-hw + r, hh - r, np.pi / 2.0, np.pi),
        (-hw + r, -hh + r, np.pi, 1.5 * np.pi),
        (hw - r, -hh + r, 1.5 * np.pi, 2.0 * np.pi),
    ]
    seg = max(4, int(corner_segments))
    for cx, cy, a0, a1 in corners:
        angles = np.linspace(a0, a1, seg + 1)[1:]
        for a in angles:
            pts.append((cx + r * float(np.cos(a)), cy + r * float(np.sin(a))))
    poly = Polygon(pts)
    if not poly.is_valid:
        poly = poly.buffer(0)
    return poly


def _imessage_bubble_polygon(
    width: float,
    height: float,
    corner_roundness: float,
    tail_side: Optional[TailSide],
    corner_segments: int = 20,
) -> Tuple[Polygon, float]:
    """Build an authentic ultra-rounded iMessage pill bubble using continuous cubic Bezier tail curves.

    Supports:
    - "left" / "right": classic side iMessage hook tail with softly rounded tip & seamless semicircle blend.
    - "bottom": downward-pointing iMessage swoop tail centered beneath the pill (for Hat accessories).
    Returns (outer_poly, tail_tip_y).
    """
    hw = width * 0.5
    hh = height * 0.5
    round_ratio = float(np.clip(corner_roundness, 0.15, 1.00))
    # True full-semicircle iMessage pill ends (two semicircles span 2*r = width, so hw * 0.96 max).
    max_r_w = hw * (0.86 if tail_side == "bottom" else 0.96)
    r = max(0.04, min(hh * round_ratio, max_r_w, 0.34))

    if tail_side not in ("left", "right", "bottom"):
        poly = _rounded_rect_polygon(width, height, radius=r, corner_segments=corner_segments)
        return poly, float(poly.bounds[1])

    s = r / 16.0
    xL, xR = -hw, hw
    yB, yT = -hh, hh
    seg = max(8, int(corner_segments))
    tail_steps = max(12, seg)

    pts: List[Tuple[float, float]] = []

    if tail_side == "bottom":
        # Graceful downward iMessage swoop tail with softly rounded tip & C1-smooth bottom joins
        flat_half = max(0.02, hw - r)
        s_tail = min(r / 16.0, 0.0145, flat_half / 14.5)
        tail_tip_y = float(yB - 10.5 * s_tail)

        # 1. Top edge + full top-right arc (pi/2 -> 0)
        pts.append((xL + r, yT))
        pts.append((xR - r, yT))
        for a in np.linspace(np.pi / 2.0, 0.0, seg + 1)[1:]:
            pts.append((xR - r + r * float(np.cos(a)), yT - r + r * float(np.sin(a))))

        # 2. Right vertical edge (omitted for full pill!) + bottom-right arc (0 -> -pi/2)
        if (yT - r) - (yB + r) > 1e-4:
            pts.append((xR, yB + r))
        for a in np.linspace(0.0, -np.pi / 2.0, seg + 1)[1:]:
            pts.append((xR - r + r * float(np.cos(a)), yB + r + r * float(np.sin(a))))

        # 3. Bottom edge -> C1-smooth downward iMessage swoop tail with softly rounded tip
        p0 = (14.0 * s_tail, yB)
        p1_r = (-1.6 * s_tail, tail_tip_y + 0.35 * s_tail)
        p1_l = (-3.6 * s_tail, tail_tip_y + 0.25 * s_tail)
        p2 = (-13.0 * s_tail, yB)
        pts.append(p0)
        pts.extend(
            _cubic_bezier(
                p0=p0,
                c1=(7.0 * s_tail, yB),
                c2=(3.6 * s_tail, yB - 7.8 * s_tail),
                p3=p1_r,
                steps=tail_steps,
            )
        )
        pts.extend(
            _cubic_bezier(
                p0=p1_r,
                c1=(-2.5 * s_tail, tail_tip_y - 0.35 * s_tail),
                c2=(-3.2 * s_tail, tail_tip_y - 0.15 * s_tail),
                p3=p1_l,
                steps=4,
            )
        )
        pts.extend(
            _cubic_bezier(
                p0=p1_l,
                c1=(-3.4 * s_tail, yB - 5.8 * s_tail),
                c2=(-6.2 * s_tail, yB),
                p3=p2,
                steps=tail_steps,
            )
        )

        # 4. Remaining bottom edge + bottom-left arc (-pi/2 -> -pi)
        pts.append((xL + r, yB))
        for a in np.linspace(-np.pi / 2.0, -np.pi, seg + 1)[1:]:
            pts.append((xL + r + r * float(np.cos(a)), yB + r + r * float(np.sin(a))))

        # 5. Left vertical edge (omitted for full pill!) + top-left arc (pi -> pi/2)
        if (yT - r) - (yB + r) > 1e-4:
            pts.append((xL, yT - r))
        for a in np.linspace(np.pi, np.pi / 2.0, seg + 1)[1:-1]:
            pts.append((xL + r + r * float(np.cos(a)), yT - r + r * float(np.sin(a))))

        poly = Polygon(pts)
        if not poly.is_valid:
            poly = poly.buffer(0)
        polys = extract_polygons(poly)
        poly = max(polys, key=lambda p: p.area) if polys else _rounded_rect_polygon(width, height, radius=r)
        return poly, float(poly.bounds[1])

    # 1. Top edge (left-to-right) + top-right corner arc (pi/2 -> 0)
    pts.append((xL + r, yT))
    pts.append((xR - r, yT))
    for a in np.linspace(np.pi / 2.0, 0.0, seg + 1)[1:]:
        pts.append((xR - r + r * float(np.cos(a)), yT - r + r * float(np.sin(a))))

    # 2. Right vertical edge (omitted for full pill!) + bottom-right corner arc (0 -> -pi/2)
    if (yT - r) - (yB + r) > 1e-4:
        pts.append((xR, yB + r))
    for a in np.linspace(0.0, -np.pi / 2.0, seg + 1)[1:]:
        pts.append((xR - r + r * float(np.cos(a)), yB + r + r * float(np.sin(a))))

    # 3. Bottom edge heading toward left tail pocket
    pts.append((xL + 16.0 * s, yB))

    # 4. Authentic iMessage cubic Bezier hook tail (bottom-left) with softly rounded tip
    p0 = (xL + 16.0 * s, yB)
    p1 = (xL + 5.8 * s, yB + 3.2 * s)
    pts.extend(
        _cubic_bezier(
            p0=p0,
            c1=(xL + 11.5 * s, yB),
            c2=(xL + 8.5 * s, yB + 1.0 * s),
            p3=p1,
            steps=tail_steps,
        )
    )

    # Hook tip protrudes past left body wall with softly rounded apex
    tail_tip_y = float(yB + 0.8 * s)
    p2_b = (xL - 6.5 * s, tail_tip_y)
    p2_t = (xL - 6.6 * s, tail_tip_y + 0.9 * s)
    pts.extend(
        _cubic_bezier(
            p0=p1,
            c1=(xL + 2.8 * s, yB + 2.1 * s),
            c2=(xL - 1.5 * s, yB),
            p3=p2_b,
            steps=tail_steps,
        )
    )
    pts.extend(
        _cubic_bezier(
            p0=p2_b,
            c1=(xL - 7.3 * s, tail_tip_y + 0.1 * s),
            c2=(xL - 7.3 * s, tail_tip_y + 0.65 * s),
            p3=p2_t,
            steps=4,
        )
    )

    # Concave sweep curling cleanly back up into the left semicircle equator
    tail_wall_y = min(yT - r, yB + 13.5 * s)
    p3 = (xL, tail_wall_y)
    pts.extend(
        _cubic_bezier(
            p0=p2_t,
            c1=(xL - 3.6 * s, yB + 2.2 * s),
            c2=(xL, yB + 5.8 * s),
            p3=p3,
            steps=tail_steps,
        )
    )

    # 5. Left vertical edge (omitted for full pill!) up to top-left corner arc (pi -> pi/2)
    if (yT - r) - tail_wall_y > 1e-4:
        pts.append((xL, yT - r))
    for a in np.linspace(np.pi, np.pi / 2.0, seg + 1)[1:-1]:
        pts.append((xL + r + r * float(np.cos(a)), yT - r + r * float(np.sin(a))))

    poly = Polygon(pts)
    if not poly.is_valid:
        poly = poly.buffer(0)
    polys = extract_polygons(poly)
    poly = max(polys, key=lambda p: p.area) if polys else _rounded_rect_polygon(width, height, radius=r)

    if tail_side == "right":
        poly = shp_scale(poly, xfact=-1.0, yfact=1.0, origin=(0.0, 0.0))
        if not poly.is_valid:
            poly = poly.buffer(0)
        polys = extract_polygons(poly)
        poly = max(polys, key=lambda p: p.area)

    return poly, tail_tip_y


def build_procedural_bubble(
    target_width: float,
    target_height: float,
    depth: float,
    border_thickness: float,
    tail_side: Optional[TailSide],
    border_key: str,
    inner_key: str,
    corner_segments: int = 20,
    corner_roundness: float = 1.00,
) -> Tuple[List[TaggedPart], Polygon, float, float, float]:
    """Build a watertight iMessage-style speech bubble with adjustable border thickness.

    - border_thickness <= 0.002: borderless authentic iMessage bubble (single inner mesh).
    - border_thickness > 0.002: raised non-overlapping rounded outer border ring + inner panel
      (ZERO z-fighting, watertight).
    Returns (parts, outer_poly, inner_front_z, z_center, tail_tip_y).
    """
    w = max(0.48, float(target_width))
    h = max(0.30, float(target_height))
    d = max(0.02, float(depth))
    bt = max(0.0, min(float(border_thickness), h * 0.25, w * 0.18))

    outer_poly, tail_tip_y = _imessage_bubble_polygon(
        width=w,
        height=h,
        corner_roundness=corner_roundness,
        tail_side=tail_side,
        corner_segments=corner_segments,
    )

    if bt <= 0.002:
        front_z = d * 0.5
        inner_parts = extrude_geometry_to_parts(
            outer_poly, z_min=-front_z, z_max=front_z, material_key=inner_key
        )
        i_cat = concatenate_parts(inner_parts, inner_key)
        return ([i_cat] if i_cat is not None else []), outer_poly, front_z, 0.0, tail_tip_y

    inner_segs = max(10, int(round(corner_segments * 0.75)))
    inner_geom = outer_poly.buffer(-bt, join_style=1, quad_segs=inner_segs)
    inner_polys = extract_polygons(inner_geom)
    if not inner_polys:
        inner_geom = outer_poly.buffer(-min(bt, 0.02), join_style=1, quad_segs=inner_segs)
        inner_polys = extract_polygons(inner_geom)

    if inner_polys:
        # Keep inner border curve silky smooth on full-res stages while staying compact under budget.
        inner_simp = 0.0018 if corner_segments >= 18 else 0.0032
        simp_inner = inner_geom.simplify(inner_simp, preserve_topology=True)
        if not simp_inner.is_empty and simp_inner.is_valid and extract_polygons(simp_inner):
            # Ensure simplified inner stays strictly inside outer_poly
            if outer_poly.contains(simp_inner):
                inner_geom = simp_inner
                inner_polys = extract_polygons(inner_geom)

    if not inner_polys:
        front_z = d * 0.5
        inner_parts = extrude_geometry_to_parts(
            outer_poly, z_min=-front_z, z_max=front_z, material_key=inner_key
        )
        i_cat = concatenate_parts(inner_parts, inner_key)
        return ([i_cat] if i_cat is not None else []), outer_poly, front_z, 0.0, tail_tip_y

    outer_ring = clean_ring_coords(outer_poly.exterior.coords)
    inner_rings = [clean_ring_coords(p.exterior.coords) for p in inner_polys]
    inner_rings = [r for r in inner_rings if len(r) >= 3]
    if not inner_rings:
        front_z = d * 0.5
        inner_parts = extrude_geometry_to_parts(
            outer_poly, z_min=-front_z, z_max=front_z, material_key=inner_key
        )
        i_cat = concatenate_parts(inner_parts, inner_key)
        return ([i_cat] if i_cat is not None else []), outer_poly, front_z, 0.0, tail_tip_y

    # Solid border-colored cup spanning the entire -Z back face with a recessed +Z front pocket
    recess_z = d * 0.08
    inner_z_min = d * 0.14
    inner_front_z = d * 0.44

    border_meshes: List[trimesh.Trimesh] = []
    outer_side = build_ring_side_wall_mesh(outer_ring, z_min=-d * 0.5, z_max=d * 0.5)
    border_meshes.append(outer_side)
    back_cap = build_flat_cap_mesh(Polygon(outer_ring), z=-d * 0.5, flip=True)
    if back_cap is not None:
        border_meshes.append(back_cap)
    front_ring = build_flat_cap_mesh(Polygon(outer_ring, holes=inner_rings), z=d * 0.5, flip=False)
    if front_ring is not None:
        border_meshes.append(front_ring)
    for ir in inner_rings:
        in_wall = build_ring_side_wall_mesh(ir, z_min=recess_z, z_max=d * 0.5)
        in_wall.faces = in_wall.faces[:, [0, 2, 1]]  # inward-facing pocket wall
        border_meshes.append(in_wall)
        floor_cap = build_flat_cap_mesh(Polygon(ir), z=recess_z, flip=False)
        if floor_cap is not None:
            border_meshes.append(floor_cap)

    border_cup_raw = trimesh.util.concatenate(border_meshes)
    border_cup = trimesh.Trimesh(vertices=border_cup_raw.vertices, faces=border_cup_raw.faces, process=True)
    if border_cup.is_watertight and border_cup.volume < 0:
        border_cup.invert()

    inner_parts = extrude_geometry_to_parts(
        inner_geom, z_min=inner_z_min, z_max=inner_front_z, material_key=inner_key
    )

    parts: List[TaggedPart] = [TaggedPart(mesh=border_cup, material_key=border_key)]
    i_cat = concatenate_parts(inner_parts, inner_key)
    if i_cat is not None:
        parts.append(i_cat)

    return parts, outer_poly, inner_front_z, 0.0, tail_tip_y


def build_flush_bubble_with_text(
    target_width: float,
    target_height: float,
    depth: float,
    border_thickness: float,
    tail_side: Optional[TailSide],
    border_key: str,
    inner_key: str,
    text_key: str,
    text_polys: List[Polygon],
    corner_segments: int = 20,
    corner_roundness: float = 1.00,
) -> Tuple[List[TaggedPart], Polygon, float, float, float]:
    """Build a single unified watertight iMessage bubble with vector text inlaid flush on +Z.

    Matches the ProtectedText geometry used by professional Roblox UGC creators:
    - Text shares exact boundary edges with the front bubble face via Shapely CDT (0 gaps, 0 z-fighting).
    - Zero buried text back caps or microscopic text side walls (~35-45% fewer triangles).
    - Crisp vector edges immune to Roblox 1024x1024 texture compression blur.
    """
    w = max(0.48, float(target_width))
    h = max(0.30, float(target_height))
    d = max(0.02, float(depth))
    bt = max(0.0, min(float(border_thickness), h * 0.25, w * 0.18))
    z_min, z_max = -d * 0.5, d * 0.5

    outer_poly, tail_tip_y = _imessage_bubble_polygon(
        width=w,
        height=h,
        corner_roundness=corner_roundness,
        tail_side=tail_side,
        corner_segments=corner_segments,
    )
    outer_ring = clean_ring_coords(outer_poly.exterior.coords)

    has_border = bt > 0.002
    inner_poly = outer_poly
    inner_ring = outer_ring
    if has_border:
        inner_segs = max(10, int(round(corner_segments * 0.75)))
        inner_geom = outer_poly.buffer(-bt, join_style=1, quad_segs=inner_segs)
        inner_polys = extract_polygons(inner_geom)
        if not inner_polys:
            inner_geom = outer_poly.buffer(-min(bt, 0.02), join_style=1, quad_segs=inner_segs)
            inner_polys = extract_polygons(inner_geom)
        if inner_polys:
            inner_simp = 0.0018 if corner_segments >= 18 else 0.0032
            simp_inner = inner_geom.simplify(inner_simp, preserve_topology=True)
            if not simp_inner.is_empty and simp_inner.is_valid and extract_polygons(simp_inner):
                if outer_poly.contains(simp_inner):
                    inner_geom = simp_inner
                    inner_polys = extract_polygons(inner_geom)
            inner_poly = max(inner_polys, key=lambda p: p.area)
            inner_ring = clean_ring_coords(inner_poly.exterior.coords)
        else:
            has_border = False

    # Clip text strictly inside inner face so glyph edges never split the outer/inner border ring
    t_polys: List[Polygon] = []
    if text_polys:
        tu = unary_union(text_polys)
        if not tu.is_valid:
            tu = tu.buffer(0)
        safe_inner = inner_poly.buffer(-0.003)
        if not safe_inner.is_empty:
            clipped = tu.intersection(safe_inner)
            if not clipped.is_valid:
                clipped = clipped.buffer(0)
            t_polys = extract_polygons(clipped)

    border_meshes: List[trimesh.Trimesh] = []
    inner_meshes: List[trimesh.Trimesh] = []
    text_meshes: List[trimesh.Trimesh] = []

    side_m = build_ring_side_wall_mesh(outer_ring, z_min=z_min, z_max=z_max)
    if has_border:
        border_meshes.append(side_m)
        ring_poly = Polygon(outer_ring, holes=[inner_ring])
        bf = build_flat_cap_mesh(ring_poly, z=z_max, flip=False)
        bb = build_flat_cap_mesh(Polygon(outer_ring), z=z_min, flip=True)
        if bf is not None:
            border_meshes.append(bf)
        if bb is not None:
            border_meshes.append(bb)
    else:
        inner_meshes.append(side_m)

    text_ext_rings: List[np.ndarray] = []
    for tp in t_polys:
        te = clean_ring_coords(tp.exterior.coords)
        if len(te) < 3:
            continue
        tholes = [clean_ring_coords(hr.coords) for hr in tp.interiors]
        tholes = [hr for hr in tholes if len(hr) >= 3]
        text_ext_rings.append(te)
        tm = build_flat_cap_mesh(Polygon(te, holes=tholes), z=z_max, flip=False)
        if tm is not None:
            text_meshes.append(tm)
        for hr in tholes:
            cm = build_flat_cap_mesh(Polygon(hr), z=z_max, flip=False)
            if cm is not None:
                inner_meshes.append(cm)

    # Inner front background with glyph holes cut out (back cap is solid border when bordered)
    front_bg_poly = Polygon(inner_ring, holes=text_ext_rings) if text_ext_rings else Polygon(inner_ring)
    fb = build_flat_cap_mesh(front_bg_poly, z=z_max, flip=False)
    if fb is None and text_ext_rings:
        fb = build_flat_cap_mesh(Polygon(inner_ring), z=z_max, flip=False)
    if fb is not None:
        inner_meshes.append(fb)
    if not has_border:
        ib = build_flat_cap_mesh(Polygon(outer_ring), z=z_min, flip=True)
        if ib is not None:
            inner_meshes.append(ib)

    parts: List[TaggedPart] = []
    for key, m_list in ((border_key, border_meshes), (inner_key, inner_meshes), (text_key, text_meshes)):
        if not m_list:
            continue
        merged = m_list[0] if len(m_list) == 1 else trimesh.util.concatenate(m_list)
        parts.append(TaggedPart(mesh=merged, material_key=key))

    return parts, outer_poly, z_max, 0.0, tail_tip_y


def build_textured_bubble(
    target_width: float,
    target_height: float,
    depth: float,
    border_thickness: float,
    tail_side: Optional[TailSide],
    border_key: str,
    inner_key: str,
    front_tex_key: str,
    text_polys: List[Polygon],
    border_color: str,
    inner_color: str,
    text_color: str,
    corner_segments: int = 32,
    corner_roundness: float = 1.00,
) -> Tuple[List[TaggedPart], Polygon, float, float, float, BubbleFrontTextureSpec]:
    """Build a watertight iMessage bubble whose +Z front face carries a 4x-SSAA textured atlas island.

    Advantages over mesh-based text at Roblox Thumbnail Maker (0x MSAA) AND in-game distances:
    - Hardware bilinear/trilinear mipmaps give crisp anti-aliased Impact letterforms even at 150x150.
    - Cuts bubble+text geometry by ~85-90% (typically ~180-260 tris total!), allowing silky 32-seg
      pill contours AND full-fidelity cutout silhouettes far below Roblox's 4,000-tri limit.
    - Side rim and back cap stay clean solid swatches welded 1:1 to the outer contour.
    """
    w = max(0.48, float(target_width))
    h = max(0.30, float(target_height))
    d = max(0.02, float(depth))
    bt = max(0.0, min(float(border_thickness), h * 0.25, w * 0.18))
    z_min, z_max = -d * 0.5, d * 0.5

    outer_poly, tail_tip_y = _imessage_bubble_polygon(
        width=w,
        height=h,
        corner_roundness=corner_roundness,
        tail_side=tail_side,
        corner_segments=corner_segments,
    )
    outer_ring = clean_ring_coords(outer_poly.exterior.coords)
    b_bounds = (
        float(outer_poly.bounds[0]),
        float(outer_poly.bounds[1]),
        float(outer_poly.bounds[2]),
        float(outer_poly.bounds[3]),
    )
    span_x = max(b_bounds[2] - b_bounds[0], 1e-8)
    span_y = max(b_bounds[3] - b_bounds[1], 1e-8)

    has_border = bt > 0.002
    inner_poly: Optional[Polygon] = None
    inner_ring = outer_ring
    if has_border:
        inner_segs = max(16, int(round(corner_segments * 0.85)))
        inner_geom = outer_poly.buffer(-bt, join_style=1, quad_segs=inner_segs)
        inner_polys = extract_polygons(inner_geom)
        if not inner_polys:
            inner_geom = outer_poly.buffer(-min(bt, 0.02), join_style=1, quad_segs=inner_segs)
            inner_polys = extract_polygons(inner_geom)
        if inner_polys:
            inner_poly = max(inner_polys, key=lambda p: p.area)
            inner_ring = clean_ring_coords(inner_poly.exterior.coords)
        else:
            has_border = False

    # Clip text strictly inside inner face so glyph strokes never touch outer border edges
    t_polys: List[Polygon] = []
    if text_polys:
        tu = unary_union(text_polys)
        if not tu.is_valid:
            tu = tu.buffer(0)
        clip_src = inner_poly if inner_poly is not None else outer_poly
        safe_inner = clip_src.buffer(-0.002)
        if not safe_inner.is_empty:
            clipped = tu.intersection(safe_inner)
            if not clipped.is_valid:
                clipped = clipped.buffer(0)
            t_polys = extract_polygons(clipped)

    parts: List[TaggedPart] = []

    # 1. Front cap (+Z) mapped to exact planar [0, 1]^2 UVs across outer_poly bounds
    front_m = build_flat_cap_mesh(Polygon(outer_ring), z=z_max, flip=False)
    if front_m is not None:
        fv = front_m.vertices
        local_uv = np.column_stack(
            [
                np.clip((fv[:, 0] - b_bounds[0]) / span_x, 0.0, 1.0),
                np.clip((fv[:, 1] - b_bounds[1]) / span_y, 0.0, 1.0),
            ]
        )
        parts.append(TaggedPart(mesh=front_m, material_key=front_tex_key, local_uv=local_uv))

    # 2. Side wall + full solid back cap welded cleanly to outer_ring
    side_m = build_ring_side_wall_mesh(outer_ring, z_min=z_min, z_max=z_max)
    bb = build_flat_cap_mesh(Polygon(outer_ring), z=z_min, flip=True)
    shell_list = [side_m] + ([bb] if bb is not None else [])
    shell_mesh = shell_list[0] if len(shell_list) == 1 else trimesh.util.concatenate(shell_list)
    parts.append(TaggedPart(mesh=shell_mesh, material_key=(border_key if has_border else inner_key)))

    spec = BubbleFrontTextureSpec(
        material_key=front_tex_key,
        outer_poly=Polygon(outer_ring),
        inner_poly=(inner_poly if has_border else None),
        text_polys=t_polys,
        bounds=b_bounds,
        border_color=border_color,
        inner_color=inner_color,
        text_color=text_color,
        has_border=has_border,
    )
    return parts, outer_poly, z_max, 0.0, tail_tip_y, spec


def _parse_obj_groups(obj_path: Path) -> Tuple[List[Tuple[str, trimesh.Trimesh]], List[str]]:
    """Parse an OBJ file preserving group/object/usemtl labels as separate sub-meshes."""
    vertices: List[List[float]] = []
    grouped_faces: Dict[str, List[List[int]]] = {}
    cur_group = "default"
    cur_mtl = "default"

    with obj_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            cmd = parts[0]
            if cmd == "v" and len(parts) >= 4:
                vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif cmd in ("g", "o") and len(parts) >= 2:
                cur_group = " ".join(parts[1:]).strip() or "default"
            elif cmd == "usemtl" and len(parts) >= 2:
                cur_mtl = " ".join(parts[1:]).strip() or "default"
            elif cmd == "f" and len(parts) >= 4:
                face_idx: List[int] = []
                for tok in parts[1:]:
                    v_str = tok.split("/")[0]
                    idx = int(v_str)
                    if idx < 0:
                        idx = len(vertices) + idx
                    else:
                        idx -= 1
                    face_idx.append(idx)
                key = f"{cur_group}|{cur_mtl}"
                for k in range(1, len(face_idx) - 1):
                    grouped_faces.setdefault(key, []).append(
                        [face_idx[0], face_idx[k], face_idx[k + 1]]
                    )

    if not vertices or not grouped_faces:
        raise ValueError("Uploaded OBJ contains no valid geometry.")

    v_arr = np.asarray(vertices, dtype=np.float64)
    vmin = v_arr.min(axis=0)
    vmax = v_arr.max(axis=0)
    v_arr = v_arr - (vmin + vmax) / 2.0

    ext = v_arr.max(axis=0) - v_arr.min(axis=0)
    if ext[0] < ext[1] and ext[0] < ext[2]:
        v_arr = np.column_stack([v_arr[:, 2], v_arr[:, 1], -v_arr[:, 0]])
    elif ext[1] < ext[0] and ext[1] < ext[2]:
        v_arr = np.column_stack([v_arr[:, 0], -v_arr[:, 2], v_arr[:, 1]])

    submeshes: List[Tuple[str, trimesh.Trimesh]] = []
    detected_labels: List[str] = []
    for key, faces in grouped_faces.items():
        if not faces:
            continue
        f_arr = np.asarray(faces, dtype=np.int64)
        used, inv = np.unique(f_arr.ravel(), return_inverse=True)
        sm = trimesh.Trimesh(vertices=v_arr[used], faces=inv.reshape(-1, 3), process=False)
        if len(sm.faces) > 0:
            submeshes.append((key, sm))
            detected_labels.append(key)

    return submeshes, detected_labels


def inspect_obj_template(obj_path: Path) -> Dict[str, object]:
    """Quick validation and summary for /api/upload-template."""
    submeshes, labels = _parse_obj_groups(obj_path)
    total_tris = sum(len(sm.faces) for _, sm in submeshes)
    all_verts = np.vstack([sm.vertices for _, sm in submeshes])
    ext = all_verts.max(axis=0) - all_verts.min(axis=0)
    return {
        "groups": labels,
        "triangles": int(total_tris),
        "dimensions": [round(float(ext[0]), 3), round(float(ext[1]), 3), round(float(ext[2]), 3)],
    }


def _three_slice_stretch_x(
    mesh: trimesh.Trimesh,
    base_width: float,
    target_width: float,
    x_center: float,
    band_half_ratio: float = 0.14,
) -> trimesh.Trimesh:
    """Stretch only the middle X-band so rounded corners and tails stay undistorted."""
    delta = target_width - base_width
    if delta <= 0.02:
        return mesh
    verts = mesh.vertices.copy()
    half_band = max(0.05, base_width * band_half_ratio)
    x_left = x_center - half_band
    x_right = x_center + half_band
    scale_band = (2.0 * half_band + delta) / (2.0 * half_band)

    x = verts[:, 0]
    left_mask = x < x_left
    right_mask = x > x_right
    mid_mask = ~(left_mask | right_mask)

    x[left_mask] = x[left_mask] - delta * 0.5
    x[right_mask] = x[right_mask] + delta * 0.5
    x[mid_mask] = x_center + (x[mid_mask] - x_center) * scale_band
    verts[:, 0] = x
    return trimesh.Trimesh(vertices=verts, faces=mesh.faces.copy(), process=False)


def _mesh_xy_polygon(verts: np.ndarray) -> Polygon:
    """Approximate the 2D XY silhouette polygon of a mesh."""
    pts = verts[:, :2]
    if len(pts) > 2500:
        step = max(1, len(pts) // 2500)
        pts = pts[::step]
    hull = MultiPoint(pts).convex_hull
    if isinstance(hull, Polygon) and hull.area > 1e-6:
        return hull
    xmin, ymin = pts.min(axis=0)
    xmax, ymax = pts.max(axis=0)
    return _rounded_rect_polygon(max(xmax - xmin, 0.5), max(ymax - ymin, 0.5), radius=0.1)


def load_and_resize_obj_template(
    obj_path: Path,
    target_width: float,
    target_height: float,
    border_key: str,
    inner_key: str,
) -> Tuple[List[TaggedPart], Polygon, float, float]:
    """Load an imported .obj template, split into border/inner zones, and 3-slice stretch to fit text."""
    submeshes, _ = _parse_obj_groups(obj_path)
    all_verts = np.vstack([sm.vertices for _, sm in submeshes])
    vmin = all_verts.min(axis=0)
    vmax = all_verts.max(axis=0)
    base_h = max(float(vmax[1] - vmin[1]), 1e-4)

    norm_scale = target_height / base_h
    scaled_submeshes: List[Tuple[str, trimesh.Trimesh]] = []
    for key, sm in submeshes:
        nv = sm.vertices * norm_scale
        scaled_submeshes.append((key, trimesh.Trimesh(vertices=nv, faces=sm.faces.copy(), process=False)))

    all_v = np.vstack([sm.vertices for _, sm in scaled_submeshes])
    vmin = all_v.min(axis=0)
    vmax = all_v.max(axis=0)
    cur_w = float(vmax[0] - vmin[0])
    x_mid = float((vmin[0] + vmax[0]) * 0.5)

    stretched_submeshes = [
        (key, _three_slice_stretch_x(sm, cur_w, target_width, x_mid))
        for key, sm in scaled_submeshes
    ]

    border_keywords = ("border", "outline", "frame", "outer", "rim", "edge")
    inner_keywords = ("inner", "fill", "body", "inside", "center", "centre", "face", "panel")

    border_parts: List[TaggedPart] = []
    inner_parts: List[TaggedPart] = []
    unclassified: List[trimesh.Trimesh] = []

    for key, sm in stretched_submeshes:
        kl = key.lower()
        if any(kw in kl for kw in border_keywords):
            border_parts.append(TaggedPart(mesh=sm, material_key=border_key))
        elif any(kw in kl for kw in inner_keywords):
            inner_parts.append(TaggedPart(mesh=sm, material_key=inner_key))
        else:
            unclassified.append(sm)

    if unclassified:
        combined_v = []
        combined_f = []
        off = 0
        for sm in unclassified:
            combined_v.append(sm.vertices)
            combined_f.append(sm.faces + off)
            off += len(sm.vertices)
        big = trimesh.Trimesh(vertices=np.vstack(combined_v), faces=np.vstack(combined_f), process=False)
        bmin = big.vertices.min(axis=0)
        bmax = big.vertices.max(axis=0)
        bw = max(bmax[0] - bmin[0], 1e-4)
        bh = max(bmax[1] - bmin[1], 1e-4)
        cx = (bmin[0] + bmax[0]) * 0.5
        cy = (bmin[1] + bmax[1]) * 0.5

        centroids = big.triangles_center
        normals = big.face_normals
        near_edge = (np.abs(centroids[:, 0] - cx) > bw * 0.42) | (
            np.abs(centroids[:, 1] - cy) > bh * 0.40
        )
        is_side = np.abs(normals[:, 2]) < 0.55
        is_border_face = near_edge | is_side

        if np.any(is_border_face) and np.any(~is_border_face):
            b_faces = big.faces[is_border_face]
            i_faces = big.faces[~is_border_face]
            bu, bi = np.unique(b_faces.ravel(), return_inverse=True)
            iu, ii = np.unique(i_faces.ravel(), return_inverse=True)
            border_parts.append(
                TaggedPart(
                    mesh=trimesh.Trimesh(vertices=big.vertices[bu], faces=bi.reshape(-1, 3), process=False),
                    material_key=border_key,
                )
            )
            inner_parts.append(
                TaggedPart(
                    mesh=trimesh.Trimesh(vertices=big.vertices[iu], faces=ii.reshape(-1, 3), process=False),
                    material_key=inner_key,
                )
            )
        else:
            inner_parts.append(TaggedPart(mesh=big, material_key=inner_key))

    parts: List[TaggedPart] = []
    b_cat = concatenate_parts(border_parts, border_key)
    i_cat = concatenate_parts(inner_parts, inner_key)
    if b_cat is not None:
        parts.append(b_cat)
    if i_cat is not None:
        parts.append(i_cat)

    merged_v = np.vstack([p.mesh.vertices for p in parts])
    outer_poly = _mesh_xy_polygon(merged_v)
    front_z = float(merged_v[:, 2].max())
    z_center = float((merged_v[:, 2].min() + merged_v[:, 2].max()) * 0.5)
    return parts, outer_poly, front_z, z_center


def build_single_bubble_for_text(
    text_width: float,
    text_height: float,
    bubble_cfg: BubbleItemConfig,
    tail_side: Optional[TailSide],
    border_key: str,
    inner_key: str,
    template_path: Optional[Path] = None,
    corner_segments: int = 16,
    text_polys: Optional[List[Polygon]] = None,
    text_key: Optional[str] = None,
    front_tex_key: Optional[str] = None,
    border_color: Optional[str] = None,
    inner_color: Optional[str] = None,
    text_color: Optional[str] = None,
) -> Tuple[List[TaggedPart], Polygon, float, float, float, float, Optional[BubbleFrontTextureSpec]]:
    """Build either a custom .obj template or procedural iMessage bubble sized to text.

    Returns (parts, outer_poly, inner_front_z, z_center, body_width, tail_tip_y, front_tex_spec).
    """
    base_w = max(0.48, float(text_width) + float(bubble_cfg.padding_x) * 2.0 + float(bubble_cfg.border_thickness) * 2.0)
    base_h = max(0.30, float(text_height) + float(bubble_cfg.padding_y) * 2.0 + float(bubble_cfg.border_thickness) * 2.0)
    min_w = float(text_width) + float(bubble_cfg.border_thickness) * 2.0 + max(0.08, float(text_height) * 0.22)
    min_h = float(text_height) + float(bubble_cfg.border_thickness) * 2.0 + 0.04
    target_w = max(0.48, min_w, base_w * float(bubble_cfg.bubble_scale_x))
    target_h = max(0.30, min_h, base_h * float(bubble_cfg.bubble_scale_y))

    if template_path is not None and template_path.exists():
        parts, poly, front_z, z_c = load_and_resize_obj_template(
            obj_path=template_path,
            target_width=target_w,
            target_height=target_h,
            border_key=border_key,
            inner_key=inner_key,
        )
        return parts, poly, front_z, z_c, float(poly.bounds[2] - poly.bounds[0]), float(poly.bounds[1]), None

    if bubble_cfg.text_style == "textured" and text_polys is not None and front_tex_key is not None:
        parts, poly, front_z, z_c, tail_tip_y, spec = build_textured_bubble(
            target_width=target_w,
            target_height=target_h,
            depth=bubble_cfg.bubble_depth,
            border_thickness=bubble_cfg.border_thickness,
            tail_side=tail_side,
            border_key=border_key,
            inner_key=inner_key,
            front_tex_key=front_tex_key,
            text_polys=text_polys,
            border_color=border_color or bubble_cfg.border_color,
            inner_color=inner_color or bubble_cfg.inner_color,
            text_color=text_color or bubble_cfg.text_color,
            corner_segments=max(20, corner_segments),
            corner_roundness=bubble_cfg.corner_roundness,
        )
        return parts, poly, front_z, z_c, target_w, tail_tip_y, spec

    if bubble_cfg.text_style == "flush" and text_polys is not None and text_key is not None:
        parts, poly, front_z, z_c, tail_tip_y = build_flush_bubble_with_text(
            target_width=target_w,
            target_height=target_h,
            depth=bubble_cfg.bubble_depth,
            border_thickness=bubble_cfg.border_thickness,
            tail_side=tail_side,
            border_key=border_key,
            inner_key=inner_key,
            text_key=text_key,
            text_polys=text_polys,
            corner_segments=corner_segments,
            corner_roundness=bubble_cfg.corner_roundness,
        )
        return parts, poly, front_z, z_c, target_w, tail_tip_y, None

    parts, poly, front_z, z_c, tail_tip_y = build_procedural_bubble(
        target_width=target_w,
        target_height=target_h,
        depth=bubble_cfg.bubble_depth,
        border_thickness=bubble_cfg.border_thickness,
        tail_side=tail_side,
        border_key=border_key,
        inner_key=inner_key,
        corner_segments=corner_segments,
        corner_roundness=bubble_cfg.corner_roundness,
    )
    return parts, poly, front_z, z_c, target_w, tail_tip_y, None


def _translate_front_tex_spec(spec: BubbleFrontTextureSpec, dx: float, dy: float) -> BubbleFrontTextureSpec:
    return BubbleFrontTextureSpec(
        material_key=spec.material_key,
        outer_poly=shp_translate(spec.outer_poly, xoff=dx, yoff=dy),
        inner_poly=(shp_translate(spec.inner_poly, xoff=dx, yoff=dy) if spec.inner_poly is not None else None),
        text_polys=[shp_translate(p, xoff=dx, yoff=dy) for p in spec.text_polys],
        bounds=(spec.bounds[0] + dx, spec.bounds[1] + dy, spec.bounds[2] + dx, spec.bounds[3] + dy),
        border_color=spec.border_color,
        inner_color=spec.inner_color,
        text_color=spec.text_color,
        has_border=spec.has_border,
    )


def build_bubbles(
    b1_cfg: BubbleItemConfig,
    b1_text_size: Tuple[float, float],
    b2_cfg: Optional[BubbleItemConfig],
    b2_text_size: Optional[Tuple[float, float]],
    double_bubble: bool,
    double_layout: BubbleLayout,
    tail_side: TailSide,
    template_path: Optional[Path] = None,
    corner_segments: int = 16,
    double_gap_y: float = 0.035,
    double_offset_x: float = 0.0,
    b1_text_polys: Optional[List[Polygon]] = None,
    b2_text_polys: Optional[List[Polygon]] = None,
    b2_colors_override: Optional[Tuple[str, str, str]] = None,
    align_hat_for_ledge: bool = False,
) -> BubbleGeometryResult:
    """Build single or double iMessage speech bubbles with customizable vertical gap & horizontal spacing."""
    has_tpl = bool(template_path and template_path.exists())
    template_used = template_path.name if has_tpl else "procedural"

    if not double_bubble or b2_cfg is None or b2_text_size is None:
        inlaid_b1 = (not has_tpl) and (b1_cfg.text_style in ("flush", "textured")) and (b1_text_polys is not None)
        parts, poly_b1, front_z, z_c, _, tail_tip_y, spec1 = build_single_bubble_for_text(
            text_width=b1_text_size[0],
            text_height=b1_text_size[1],
            bubble_cfg=b1_cfg,
            tail_side=tail_side,
            border_key="b1_border",
            inner_key="b1_inner",
            template_path=template_path,
            corner_segments=corner_segments,
            text_polys=b1_text_polys,
            text_key="b1_text",
            front_tex_key="b1_front_tex",
            border_color=b1_cfg.border_color,
            inner_color=b1_cfg.inner_color,
            text_color=b1_cfg.text_color,
        )
        return BubbleGeometryResult(
            parts=parts,
            poly_b1=poly_b1,
            poly_b2=None,
            poly_overall=poly_b1,
            b1_center=(0.0, 0.0),
            b1_front_z=front_z,
            b2_center=None,
            b2_front_z=None,
            z_center=z_c,
            tail_side=tail_side,
            tail_ref_y=float(tail_tip_y),
            template_used=template_used,
            text_inlaid_b1=inlaid_b1,
            text_inlaid_b2=False,
            front_tex_specs=([spec1] if spec1 is not None else []),
        )

    # Double bubble: Bubble 1 sits on top (no tail), Bubble 2 sits below (iMessage tail)
    # Match vertical pill height across both bubbles when font_size / scale_y match and line regime matches
    b1_th, b2_th = float(b1_text_size[1]), float(b2_text_size[1])
    max_th = max(b1_th, b2_th, 1e-4)
    if (
        abs(float(b1_cfg.font_size) - float(b2_cfg.font_size)) < 1e-3
        and abs(float(b1_cfg.text_scale_y) - float(b2_cfg.text_scale_y)) < 1e-3
        and abs(float(b1_cfg.bubble_scale_y) - float(b2_cfg.bubble_scale_y)) < 1e-3
        and abs(b1_th - b2_th) / max_th < 0.35
    ):
        b1_th = b2_th = max_th

    inlaid_b1 = (not has_tpl) and (b1_cfg.text_style in ("flush", "textured")) and (b1_text_polys is not None)
    inlaid_b2 = (not has_tpl) and (b2_cfg.text_style in ("flush", "textured")) and (b2_text_polys is not None)
    b2_bc, b2_ic, b2_tc = b2_colors_override if b2_colors_override else (b2_cfg.border_color, b2_cfg.inner_color, b2_cfg.text_color)
    b1_parts, poly_b1, b1_front_z, z_c1, body_w1, _, spec1 = build_single_bubble_for_text(
        text_width=b1_text_size[0],
        text_height=b1_th,
        bubble_cfg=b1_cfg,
        tail_side=None,
        border_key="b1_border",
        inner_key="b1_inner",
        template_path=template_path,
        corner_segments=corner_segments,
        text_polys=b1_text_polys,
        text_key="b1_text",
        front_tex_key="b1_front_tex",
        border_color=b1_cfg.border_color,
        inner_color=b1_cfg.inner_color,
        text_color=b1_cfg.text_color,
    )
    b2_parts, poly_b2, b2_front_z, z_c2, body_w2, b2_tail_tip_y, spec2 = build_single_bubble_for_text(
        text_width=b2_text_size[0],
        text_height=b2_th,
        bubble_cfg=b2_cfg,
        tail_side=tail_side,
        border_key="b2_border",
        inner_key="b2_inner",
        template_path=template_path,
        corner_segments=corner_segments,
        text_polys=b2_text_polys,
        text_key="b2_text",
        front_tex_key="b2_front_tex",
        border_color=b2_bc,
        inner_color=b2_ic,
        text_color=b2_tc,
    )

    _, b1_miny, _, _ = poly_b1.bounds
    _, _, _, b2_maxy = poly_b2.bounds

    gap = float(double_gap_y)
    y1 = -b1_miny + gap * 0.5
    y2 = -b2_maxy - gap * 0.5

    if double_layout == "align_tail":
        if tail_side == "bottom":
            if align_hat_for_ledge and body_w2 > body_w1:
                # Flush-align Bubble 1 left so Hat gets a full wide exposed right-end ledge on Bubble 2
                x1 = -(body_w2 - body_w1) * 0.5
                x2 = 0.0
            elif align_hat_for_ledge and body_w1 > body_w2:
                x1 = 0.0
                x2 = (body_w1 - body_w2) * 0.5
            else:
                # Downward Hat tail: center both bubbles cleanly over the downward tail
                x1, x2 = 0.0, 0.0
        else:
            half_max = max(body_w1, body_w2) * 0.5
            if tail_side == "left":
                x1 = -half_max + body_w1 * 0.5
                x2 = -half_max + body_w2 * 0.5
            else:
                x1 = half_max - body_w1 * 0.5
                x2 = half_max - body_w2 * 0.5
    elif double_layout == "staggered":
        shift = min(body_w1, body_w2) * 0.16
        if tail_side == "left":
            x1, x2 = -shift, shift
        else:
            x1, x2 = shift, -shift
    else:
        x1, x2 = 0.0, 0.0

    ox = float(double_offset_x)
    x1 += ox * 0.5
    x2 -= ox * 0.5

    # Tight anti-z-fighting offset matching thinner sleek bubble depth
    z1_off = 0.002
    z2_off = -0.002

    translate_parts(b1_parts, dx=x1, dy=y1, dz=z1_off)
    translate_parts(b2_parts, dx=x2, dy=y2, dz=z2_off)

    poly_b1_t = shp_translate(poly_b1, xoff=x1, yoff=y1)
    poly_b2_t = shp_translate(poly_b2, xoff=x2, yoff=y2)
    overall_geom = unary_union([poly_b1_t, poly_b2_t])

    specs_out: List[BubbleFrontTextureSpec] = []
    if spec1 is not None:
        specs_out.append(_translate_front_tex_spec(spec1, x1, y1))
    if spec2 is not None:
        specs_out.append(_translate_front_tex_spec(spec2, x2, y2))

    return BubbleGeometryResult(
        parts=b1_parts + b2_parts,
        poly_b1=poly_b1_t,
        poly_b2=poly_b2_t,
        poly_overall=overall_geom,
        b1_center=(x1, y1),
        b1_front_z=b1_front_z + z1_off,
        b2_center=(x2, y2),
        b2_front_z=b2_front_z + z2_off,
        z_center=(z_c1 + z_c2) * 0.5,
        tail_side=tail_side,
        tail_ref_y=float(b2_tail_tip_y + y2),
        template_used=template_used,
        text_inlaid_b1=inlaid_b1,
        text_inlaid_b2=inlaid_b2,
        front_tex_specs=specs_out,
    )
