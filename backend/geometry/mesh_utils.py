from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

import mapbox_earcut as earcut
import numpy as np
import shapely
from shapely.geometry import GeometryCollection, MultiPolygon, Polygon
from shapely.ops import unary_union
import trimesh


@dataclass
class TaggedPart:
    """A sub-mesh tagged with a material atlas slot and optional local UVs in [0, 1]^2."""

    mesh: trimesh.Trimesh
    material_key: str
    local_uv: Optional[np.ndarray] = None  # shape (N_verts, 2), float64


def extract_polygons(geom) -> List[Polygon]:
    """Extract valid, non-empty Polygon objects from any Shapely geometry."""
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        if geom.area > 1e-8:
            return [geom]
        return []
    if isinstance(geom, (MultiPolygon, GeometryCollection)):
        out: List[Polygon] = []
        for g in geom.geoms:
            out.extend(extract_polygons(g))
        return out
    return []


def clean_ring_coords(coords: Sequence[Tuple[float, float]], eps: float = 1e-7) -> np.ndarray:
    """Return open ring coordinates (last closing vertex removed) with consecutive dupes stripped."""
    arr = np.asarray(coords, dtype=np.float64)
    if len(arr) < 3:
        return np.empty((0, 2), dtype=np.float64)
    # Remove closing point if identical to first
    if np.linalg.norm(arr[0] - arr[-1]) <= eps:
        arr = arr[:-1]
    if len(arr) < 3:
        return np.empty((0, 2), dtype=np.float64)
    keep = [0]
    for i in range(1, len(arr)):
        if np.linalg.norm(arr[i] - arr[keep[-1]]) > eps:
            keep.append(i)
    arr = arr[keep]
    if len(arr) >= 3 and np.linalg.norm(arr[0] - arr[-1]) <= eps:
        arr = arr[:-1]
    if len(arr) < 3:
        return np.empty((0, 2), dtype=np.float64)
    return arr


def _signed_area_2d(ring: np.ndarray) -> float:
    x = ring[:, 0]
    y = ring[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def orient_ring_ccw(ring: np.ndarray) -> np.ndarray:
    return ring if _signed_area_2d(ring) >= 0 else ring[::-1].copy()


def orient_ring_cw(ring: np.ndarray) -> np.ndarray:
    return ring if _signed_area_2d(ring) <= 0 else ring[::-1].copy()


def triangulate_polygon_cdt(poly: Polygon) -> Tuple[np.ndarray, np.ndarray]:
    """Triangulate a 2D Shapely Polygon (with optional holes) using Constrained Delaunay Triangulation.

    Unlike earcut, CDT preserves every collinear boundary vertex verbatim so adjacent rings
    (outer/inner border, inlaid text exteriors, counter holes) weld bit-for-bit watertight.
    Falls back to earcut only if CDT produces zero valid triangles.
    """
    if poly.is_empty or poly.area <= 1e-8:
        return np.empty((0, 2), dtype=np.float64), np.empty((0, 3), dtype=np.int64)

    if not poly.is_valid:
        poly = poly.buffer(0)
        polys = extract_polygons(poly)
        if not polys:
            return np.empty((0, 2), dtype=np.float64), np.empty((0, 3), dtype=np.int64)
        poly = max(polys, key=lambda p: p.area)

    if hasattr(shapely, "constrained_delaunay_triangles"):
        gc = shapely.constrained_delaunay_triangles(poly)
        vert_cache: dict[tuple[float, float], int] = {}
        verts_list: List[Tuple[float, float]] = []
        faces_list: List[Tuple[int, int, int]] = []
        for g in getattr(gc, "geoms", ()):
            coords = list(g.exterior.coords)
            if len(coords) < 4:
                continue
            p0 = (float(coords[0][0]), float(coords[0][1]))
            p1 = (float(coords[1][0]), float(coords[1][1]))
            p2 = (float(coords[2][0]), float(coords[2][1]))
            cz = (p1[0] - p0[0]) * (p2[1] - p0[1]) - (p1[1] - p0[1]) * (p2[0] - p0[0])
            if abs(cz) <= 1e-12:
                continue
            tri = (p0, p1, p2) if cz > 0.0 else (p0, p2, p1)
            idxs: List[int] = []
            for pt in tri:
                vi = vert_cache.get(pt)
                if vi is None:
                    vi = len(verts_list)
                    vert_cache[pt] = vi
                    verts_list.append(pt)
                idxs.append(vi)
            faces_list.append((idxs[0], idxs[1], idxs[2]))
        if faces_list:
            return np.asarray(verts_list, dtype=np.float64), np.asarray(faces_list, dtype=np.int64)

    # Fallback: earcut triangulation
    ext_ring = orient_ring_ccw(clean_ring_coords(poly.exterior.coords))
    if len(ext_ring) < 3:
        return np.empty((0, 2), dtype=np.float64), np.empty((0, 3), dtype=np.int64)
    rings_2d: List[np.ndarray] = [ext_ring]
    ring_end_indices: List[int] = [len(ext_ring)]
    total_pts = len(ext_ring)
    for hole in poly.interiors:
        h_ring = orient_ring_cw(clean_ring_coords(hole.coords))
        if len(h_ring) < 3:
            continue
        rings_2d.append(h_ring)
        total_pts += len(h_ring)
        ring_end_indices.append(total_pts)
    verts_2d = np.vstack(rings_2d)
    tri_idx = earcut.triangulate_float64(verts_2d, np.asarray(ring_end_indices, dtype=np.uint32))
    if tri_idx is None or len(tri_idx) < 3:
        return np.empty((0, 2), dtype=np.float64), np.empty((0, 3), dtype=np.int64)
    cap_faces = np.asarray(tri_idx, dtype=np.int64).reshape(-1, 3)
    v0, v1, v2 = verts_2d[cap_faces[:, 0]], verts_2d[cap_faces[:, 1]], verts_2d[cap_faces[:, 2]]
    cz = (v1[:, 0] - v0[:, 0]) * (v2[:, 1] - v0[:, 1]) - (v1[:, 1] - v0[:, 1]) * (v2[:, 0] - v0[:, 0])
    cap_faces[cz < 0] = cap_faces[cz < 0][:, [0, 2, 1]]
    cap_faces = cap_faces[np.abs(cz) > 1e-12]
    return verts_2d, cap_faces


def build_flat_cap_mesh(
    poly: Polygon,
    z: float,
    flip: bool = False,
) -> Optional[trimesh.Trimesh]:
    """Build a planar CDT cap mesh at depth `z` (+Z normal when flip=False, -Z when flip=True)."""
    v2, faces = triangulate_polygon_cdt(poly)
    if len(faces) == 0:
        return None
    verts = np.column_stack([v2, np.full(len(v2), float(z), dtype=np.float64)])
    f_out = faces[:, [0, 2, 1]] if flip else faces
    return trimesh.Trimesh(vertices=verts, faces=f_out, process=False)


def build_ring_side_wall_mesh(
    ext_ring: np.ndarray,
    z_min: float,
    z_max: float,
) -> trimesh.Trimesh:
    """Build outward-facing side wall quads connecting CCW `ext_ring` between z_min and z_max."""
    ring = orient_ring_ccw(clean_ring_coords(ext_ring))
    n = len(ring)
    front_v = np.column_stack([ring, np.full(n, float(z_max), dtype=np.float64)])
    back_v = np.column_stack([ring, np.full(n, float(z_min), dtype=np.float64)])
    verts = np.vstack([front_v, back_v])
    faces: List[Tuple[int, int, int]] = []
    for k in range(n):
        j = (k + 1) % n
        faces.append((k, k + n, j + n))
        faces.append((k, j + n, j))
    return trimesh.Trimesh(vertices=verts, faces=np.asarray(faces, dtype=np.int64), process=False)


def extrude_polygon_2d(
    poly: Polygon,
    z_min: float,
    z_max: float,
    uv_bounds: Optional[Tuple[float, float, float, float]] = None,
) -> Tuple[Optional[trimesh.Trimesh], Optional[np.ndarray]]:
    """Extrude a single Shapely Polygon (with optional holes) into a watertight 3D Trimesh.

    Returns (mesh, local_uv) where:
    - Front cap sits at z_max (outward normal +Z, CCW winding)
    - Back cap sits at z_min (outward normal -Z, CW winding)
    - Side walls connect exterior & interior rings with outward-facing normals
    - If uv_bounds=(xmin, ymin, xmax, ymax) is provided, computes planar UVs in [0, 1]^2
      with V=0 at ymin (bottom) and V=1 at ymax (top).
    """
    if z_max <= z_min:
        raise ValueError(f"z_max ({z_max}) must be greater than z_min ({z_min})")
    if poly.is_empty or poly.area <= 1e-8:
        return None, None

    if not poly.is_valid:
        poly = poly.buffer(0)
        polys = extract_polygons(poly)
        if not polys:
            return None, None
        poly = max(polys, key=lambda p: p.area)

    ext_ring = orient_ring_ccw(clean_ring_coords(poly.exterior.coords))
    if len(ext_ring) < 3:
        return None, None

    rings_2d: List[np.ndarray] = [ext_ring]
    ring_end_indices: List[int] = [len(ext_ring)]
    total_pts = len(ext_ring)

    for hole in poly.interiors:
        h_ring = orient_ring_cw(clean_ring_coords(hole.coords))
        if len(h_ring) < 3:
            continue
        rings_2d.append(h_ring)
        total_pts += len(h_ring)
        ring_end_indices.append(total_pts)

    verts_2d = np.vstack(rings_2d)
    end_idx_arr = np.asarray(ring_end_indices, dtype=np.uint32)

    tri_idx = earcut.triangulate_float64(verts_2d, end_idx_arr)
    if tri_idx is None or len(tri_idx) < 3:
        return None, None
    cap_faces = np.asarray(tri_idx, dtype=np.int64).reshape(-1, 3)

    # Ensure cap faces are CCW in XY (+Z normal)
    v0 = verts_2d[cap_faces[:, 0]]
    v1 = verts_2d[cap_faces[:, 1]]
    v2 = verts_2d[cap_faces[:, 2]]
    cross_z = (v1[:, 0] - v0[:, 0]) * (v2[:, 1] - v0[:, 1]) - (v1[:, 1] - v0[:, 1]) * (
        v2[:, 0] - v0[:, 0]
    )
    flip_mask = cross_z < 0
    if np.any(flip_mask):
        cap_faces[flip_mask] = cap_faces[flip_mask][:, [0, 2, 1]]
    # Drop degenerate triangles
    good_mask = np.abs(cross_z) > 1e-12
    cap_faces = cap_faces[good_mask]
    if len(cap_faces) == 0:
        return None, None

    n = len(verts_2d)
    front_verts = np.column_stack([verts_2d, np.full(n, z_max, dtype=np.float64)])
    back_verts = np.column_stack([verts_2d, np.full(n, z_min, dtype=np.float64)])
    vertices = np.vstack([front_verts, back_verts])

    # Front cap faces (+Z)
    f_front = cap_faces.copy()
    # Back cap faces (-Z) -> reversed winding and offset by n
    f_back = cap_faces[:, [0, 2, 1]] + n

    # Side walls: for each ring (exterior CCW or hole CW), edge (i -> j) has outward right normal
    # In XY: if ring is CCW, moving i->j has interior to the left and exterior to the right.
    # For quad (i_front, j_front, j_back, i_back):
    #   triangle (i_front, i_back, j_back) -> cross((0,0,-dz), (dx,dy,0)) = (dy*dz, -dx*dz, 0) -> RIGHT normal!
    #   triangle (i_front, j_back, j_front) -> same outward normal!
    side_faces: List[Tuple[int, int, int]] = []
    start = 0
    for ring in rings_2d:
        m = len(ring)
        for k in range(m):
            i = start + k
            j = start + ((k + 1) % m)
            i_f, j_f = i, j
            i_b, j_b = i + n, j + n
            side_faces.append((i_f, i_b, j_b))
            side_faces.append((i_f, j_b, j_f))
        start += m

    all_faces = np.vstack([f_front, f_back, np.asarray(side_faces, dtype=np.int64)])
    mesh = trimesh.Trimesh(vertices=vertices, faces=all_faces, process=False)

    # Double-check positive signed volume for watertight orientation
    if mesh.is_watertight and mesh.volume < 0:
        mesh.invert()

    uv: Optional[np.ndarray] = None
    if uv_bounds is not None:
        xmin, ymin, xmax, ymax = uv_bounds
        span_x = max(xmax - xmin, 1e-8)
        span_y = max(ymax - ymin, 1e-8)
        u = np.clip((vertices[:, 0] - xmin) / span_x, 0.0, 1.0)
        v = np.clip((vertices[:, 1] - ymin) / span_y, 0.0, 1.0)
        uv = np.column_stack([u, v])

    return mesh, uv


def extrude_geometry_to_parts(
    geom,
    z_min: float,
    z_max: float,
    material_key: str,
    uv_bounds: Optional[Tuple[float, float, float, float]] = None,
) -> List[TaggedPart]:
    """Extrude a Polygon/MultiPolygon/GeometryCollection into TaggedPart entries."""
    parts: List[TaggedPart] = []
    for poly in extract_polygons(geom):
        m, uv = extrude_polygon_2d(poly, z_min=z_min, z_max=z_max, uv_bounds=uv_bounds)
        if m is not None and len(m.faces) > 0:
            parts.append(TaggedPart(mesh=m, material_key=material_key, local_uv=uv))
    return parts


def concatenate_parts(parts: Iterable[TaggedPart], material_key: str) -> Optional[TaggedPart]:
    """Merge multiple TaggedParts sharing the same material_key into a single TaggedPart."""
    pts = list(parts)
    if not pts:
        return None
    if len(pts) == 1:
        return TaggedPart(
            mesh=pts[0].mesh.copy(),
            material_key=material_key,
            local_uv=pts[0].local_uv.copy() if pts[0].local_uv is not None else None,
        )

    verts_list = []
    faces_list = []
    uvs_list = []
    offset = 0
    has_uv = all(p.local_uv is not None for p in pts)
    for p in pts:
        verts_list.append(p.mesh.vertices)
        faces_list.append(p.mesh.faces + offset)
        if has_uv and p.local_uv is not None:
            uvs_list.append(p.local_uv)
        offset += len(p.mesh.vertices)

    merged = trimesh.Trimesh(
        vertices=np.vstack(verts_list),
        faces=np.vstack(faces_list),
        process=False,
    )
    merged_uv = np.vstack(uvs_list) if has_uv else None
    return TaggedPart(mesh=merged, material_key=material_key, local_uv=merged_uv)


def translate_parts(parts: Sequence[TaggedPart], dx: float = 0.0, dy: float = 0.0, dz: float = 0.0) -> None:
    """Translate all TaggedPart meshes in-place."""
    if abs(dx) < 1e-12 and abs(dy) < 1e-12 and abs(dz) < 1e-12:
        return
    shift = np.array([dx, dy, dz], dtype=np.float64)
    for p in parts:
        p.mesh.vertices = p.mesh.vertices + shift


def build_rings_with_evenodd_parity(rings: Sequence[np.ndarray]) -> List[Polygon]:
    """Convert unordered 2D glyph/contour rings into valid Shapely Polygons with holes using containment parity.

    Works identically for TTF (clockwise outer) and OTF/CFF (counter-clockwise outer) fonts.
    """
    raw_polys: List[Polygon] = []
    for r in rings:
        cr = clean_ring_coords(r)
        if len(cr) < 3:
            continue
        p = Polygon(cr)
        if not p.is_valid:
            p = p.buffer(0)
        for sp in extract_polygons(p):
            if sp.area > 1e-8:
                raw_polys.append(sp)

    if not raw_polys:
        return []

    # Sort largest area first
    raw_polys.sort(key=lambda p: p.area, reverse=True)
    n = len(raw_polys)
    parents: List[int] = [-1] * n
    depths: List[int] = [0] * n

    for i in range(n):
        rep = raw_polys[i].representative_point()
        parent_idx = -1
        for j in range(i - 1, -1, -1):
            if raw_polys[j].contains(rep) or raw_polys[j].buffer(1e-7).contains(rep):
                parent_idx = j
                break
        parents[i] = parent_idx
        depths[i] = (depths[parent_idx] + 1) if parent_idx >= 0 else 0

    result: List[Polygon] = []
    for i in range(n):
        if depths[i] % 2 == 0:
            # Outer shell
            holes = [
                list(raw_polys[k].exterior.coords)
                for k in range(n)
                if parents[k] == i and depths[k] == depths[i] + 1
            ]
            poly = Polygon(raw_polys[i].exterior.coords, holes=holes)
            if not poly.is_valid:
                poly = poly.buffer(0)
            result.extend(extract_polygons(poly))

    if not result:
        return []
    merged = unary_union(result)
    return extract_polygons(merged)


def build_glyph_polygons_nonzero(rings: Sequence[np.ndarray], is_ttf: bool = True) -> List[Polygon]:
    """Convert 2D glyph contour rings using non-zero winding union/difference.

    Properly merges overlapping same-direction contours (e.g. variable/instantiated Inter & Roboto
    't'/'f' crossbars) instead of XOR-punching holes via even-odd parity, while preserving counter
    holes (e.g. 'o', 'e', 'a') and nested islands (e.g. '®', '©').
    """
    items: List[Tuple[float, Polygon]] = []
    for r in rings:
        cr = clean_ring_coords(r)
        if len(cr) < 3:
            continue
        sa = _signed_area_2d(cr)
        if abs(sa) <= 1e-8:
            continue
        p = Polygon(cr)
        if not p.is_valid:
            p = p.buffer(0)
        for sp in extract_polygons(p):
            if sp.area > 1e-8:
                items.append((sa, sp))

    if not items:
        return []

    # Largest ring establishes authoritative outer winding sign (CW=-1 for TTF, CCW=+1 for CFF)
    items.sort(key=lambda t: t[1].area, reverse=True)
    largest_sign = 1.0 if items[0][0] >= 0.0 else -1.0
    _ = is_ttf  # Largest ring handles both TTF/OTF and any inverted-winding imported fonts cleanly

    outers = [p for sa, p in items if sa * largest_sign > 0.0]
    holes = [p for sa, p in items if sa * largest_sign < 0.0]

    if not outers:
        return extract_polygons(unary_union([p for _, p in items]))

    # Separate nested islands (e.g., symbols inside counters) from top-level outers
    top_outers: List[Polygon] = []
    nested_outers: List[Polygon] = []
    for op in outers:
        rep = op.representative_point()
        if any(h.area > op.area and (h.contains(rep) or h.buffer(1e-7).contains(rep)) for h in holes):
            nested_outers.append(op)
        else:
            top_outers.append(op)

    if not top_outers:
        top_outers = outers
        nested_outers = []

    top_holes: List[Polygon] = []
    nested_holes: List[Polygon] = []
    for hp in holes:
        rep = hp.representative_point()
        if any(no.area > hp.area and (no.contains(rep) or no.buffer(1e-7).contains(rep)) for no in nested_outers):
            nested_holes.append(hp)
        else:
            top_holes.append(hp)

    geom = unary_union(top_outers)
    if top_holes:
        geom = geom.difference(unary_union(top_holes))
    if nested_outers:
        nested_geom = unary_union(nested_outers)
        if nested_holes:
            nested_geom = nested_geom.difference(unary_union(nested_holes))
        geom = geom.union(nested_geom)
    return extract_polygons(geom)


def compute_auto_smooth_corner_normals(
    mesh: trimesh.Trimesh,
    crease_angle_deg: float = 42.0,
) -> np.ndarray:
    """Compute per-face-corner auto-smooth normals (shape: F, 3, 3).

    Smooths adjacent faces whose dihedral angle is <= crease_angle_deg (e.g. curved iMessage rims)
    while keeping sharp edges (e.g. 90-degree front/back caps & crisp text edges) razor flat!
    """
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    fnorm = np.asarray(mesh.face_normals, dtype=np.float64)
    n_faces = len(faces)
    if n_faces == 0:
        return np.empty((0, 3, 3), dtype=np.float64)

    cos_thresh = float(np.cos(np.deg2rad(crease_angle_deg)))
    # Group vertex indices by quantized spatial position so split caps/sides still share smoothly if within angle
    q_verts = np.round(verts * 1e5).astype(np.int64)
    pos_to_faces: dict[tuple[int, int, int], List[int]] = {}
    for fi in range(n_faces):
        for c in range(3):
            key = (int(q_verts[faces[fi, c], 0]), int(q_verts[faces[fi, c], 1]), int(q_verts[faces[fi, c], 2]))
            pos_to_faces.setdefault(key, []).append(fi)

    corner_normals = np.empty((n_faces, 3, 3), dtype=np.float64)
    for fi in range(n_faces):
        nf = fnorm[fi]
        for c in range(3):
            vi = faces[fi, c]
            key = (int(q_verts[vi, 0]), int(q_verts[vi, 1]), int(q_verts[vi, 2]))
            inc = pos_to_faces[key]
            acc = nf.copy()
            for fj in inc:
                if fj == fi:
                    continue
                nj = fnorm[fj]
                if float(np.dot(nf, nj)) >= cos_thresh:
                    acc += nj
            length = float(np.linalg.norm(acc))
            corner_normals[fi, c] = (acc / length) if length > 1e-12 else nf

    return corner_normals


def build_auto_smooth_split_mesh(
    mesh: trimesh.Trimesh,
    uvs: np.ndarray,
    crease_angle_deg: float = 42.0,
) -> trimesh.Trimesh:
    """Create a GLB-ready mesh with 42-deg auto-smooth vertex normals (exact same triangle count!)."""
    corner_normals = compute_auto_smooth_corner_normals(mesh, crease_angle_deg=crease_angle_deg)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    n_faces = len(faces)

    # Deduplicate (pos_idx, quantized_normal) pairs so vertex count stays compact
    new_verts: List[np.ndarray] = []
    new_uvs: List[np.ndarray] = []
    new_norms: List[np.ndarray] = []
    new_faces = np.empty((n_faces, 3), dtype=np.int64)
    cache: dict[tuple[int, int, int, int], int] = {}

    for fi in range(n_faces):
        for c in range(3):
            vi = int(faces[fi, c])
            nm = corner_normals[fi, c]
            nq = (vi, int(round(nm[0] * 1000)), int(round(nm[1] * 1000)), int(round(nm[2] * 1000)))
            idx = cache.get(nq)
            if idx is None:
                idx = len(new_verts)
                cache[nq] = idx
                new_verts.append(verts[vi])
                new_uvs.append(uvs[vi])
                new_norms.append(nm)
            new_faces[fi, c] = idx

    mat = getattr(mesh.visual, "material", None)
    if isinstance(mat, trimesh.visual.material.PBRMaterial):
        visual = trimesh.visual.TextureVisuals(
            uv=np.asarray(new_uvs, dtype=np.float64),
            material=mat,
        )
    else:
        atlas_img = getattr(mesh.visual, "image", None)
        visual = trimesh.visual.TextureVisuals(
            uv=np.asarray(new_uvs, dtype=np.float64),
            image=atlas_img,
            material=mat,
        )
    out = trimesh.Trimesh(
        vertices=np.asarray(new_verts, dtype=np.float64),
        faces=new_faces,
        vertex_normals=np.asarray(new_norms, dtype=np.float64),
        visual=visual,
        process=False,
    )
    return out


def audit_mesh_health(mesh: trimesh.Trimesh) -> dict[str, int]:
    """Audit merged accessory geometry for degenerate faces, open/non-manifold edges, and coplanar Z overlaps."""
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if len(faces) == 0:
        return {
            "triangles": 0,
            "vertices": len(verts),
            "degenerate_faces": 0,
            "boundary_edges": 0,
            "non_manifold_edges": 0,
            "coplanar_z_overlap_planes": 0,
        }

    areas = np.asarray(mesh.area_faces, dtype=np.float64)
    degen = int(np.sum(areas < 1e-10))

    q = np.round(verts * 1e5).astype(np.int64)
    edges: dict[tuple[tuple[int, int, int], tuple[int, int, int]], int] = {}
    for f in faces:
        for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            ka = (int(q[a, 0]), int(q[a, 1]), int(q[a, 2]))
            kb = (int(q[b, 0]), int(q[b, 1]), int(q[b, 2]))
            if ka == kb:
                continue
            ek = (ka, kb) if ka < kb else (kb, ka)
            edges[ek] = edges.get(ek, 0) + 1

    boundary = sum(1 for c in edges.values() if c == 1)
    non_manifold = sum(1 for c in edges.values() if c > 2)

    # Detect distinct sub-parts sharing the exact same front/back Z plane inside overlapping XY boxes
    fn = np.asarray(mesh.face_normals, dtype=np.float64)
    coplanar_overlaps = 0
    for z_mask in (fn[:, 2] > 0.9, fn[:, 2] < -0.9):
        sub_faces = faces[z_mask]
        if len(sub_faces) < 2:
            continue
        zc = np.round(np.mean(verts[sub_faces, 2], axis=1), 5)
        for z_val in np.unique(zc):
            f_z = sub_faces[zc == z_val]
            # Check pairwise 2D centroid overlap among distinct disconnected planes with non-zero face intersection
            # Fast bounding-box check via vertex-edge adjacency count: interior shared edges appear twice.
            # Coplanar duplicate sheets have duplicate triangle normals & overlapping centroids.
            tri_pts = verts[f_z]
            tri_2d_area = 0.5 * np.abs(
                (tri_pts[:, 1, 0] - tri_pts[:, 0, 0]) * (tri_pts[:, 2, 1] - tri_pts[:, 0, 1])
                - (tri_pts[:, 2, 0] - tri_pts[:, 0, 0]) * (tri_pts[:, 1, 1] - tri_pts[:, 0, 1])
            )
            valid_f = f_z[tri_2d_area > 1e-9]
            if len(valid_f) < 2:
                continue
            # Check if two faces on the exact same z_val share identical quantized triangle vertices (exact overlap)
            seen_tris: set[tuple[tuple[int, int, int], ...]] = set()
            dup = False
            for tf in valid_f:
                tk = tuple(sorted((int(q[tf[0], 0]), int(q[tf[0], 1]), int(q[tf[0], 2])) for _ in (0,)) + sorted(((int(q[tf[1], 0]), int(q[tf[1], 1]), int(q[tf[1], 2])), (int(q[tf[2], 0]), int(q[tf[2], 1]), int(q[tf[2], 2])))))
                tk = tuple(sorted(((int(q[tf[i], 0]), int(q[tf[i], 1]), int(q[tf[i], 2])) for i in range(3))))
                if tk in seen_tris:
                    dup = True
                    break
                seen_tris.add(tk)
            if dup:
                coplanar_overlaps += 1

    return {
        "triangles": int(len(faces)),
        "vertices": int(len(verts)),
        "degenerate_faces": degen,
        "boundary_edges": int(boundary),
        "non_manifold_edges": int(non_manifold),
        "coplanar_z_overlap_planes": int(coplanar_overlaps),
    }
