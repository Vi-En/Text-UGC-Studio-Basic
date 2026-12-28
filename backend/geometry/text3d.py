from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np
from fontTools.pens.basePen import BasePen
from fontTools.ttLib import TTFont
from shapely.affinity import scale as shp_scale, translate as shp_translate
from shapely.geometry import Polygon
from shapely.ops import unary_union

from backend.geometry.mesh_utils import (
    TaggedPart,
    build_glyph_polygons_nonzero,
    build_rings_with_evenodd_parity,
    concatenate_parts,
    extrude_geometry_to_parts,
)


class _PolylinePen(BasePen):
    """Converts TrueType/CFF glyph outlines into sampled 2D polylines."""

    def __init__(self, glyph_set, curve_steps: int = 3):
        super().__init__(glyph_set)
        self.curve_steps = max(1, int(curve_steps))
        self.contours: List[List[Tuple[float, float]]] = []
        self._current: List[Tuple[float, float]] = []

    def _moveTo(self, pt):
        if self._current:
            self.contours.append(self._current)
        self._current = [(float(pt[0]), float(pt[1]))]

    def _lineTo(self, pt):
        self._current.append((float(pt[0]), float(pt[1])))

    def _curveToOne(self, pt1, pt2, pt3):
        if not self._current:
            return
        p0 = self._current[-1]
        for i in range(1, self.curve_steps + 1):
            t = i / self.curve_steps
            mt = 1.0 - t
            x = (
                mt**3 * p0[0]
                + 3 * mt**2 * t * pt1[0]
                + 3 * mt * t**2 * pt2[0]
                + t**3 * pt3[0]
            )
            y = (
                mt**3 * p0[1]
                + 3 * mt**2 * t * pt1[1]
                + 3 * mt * t**2 * pt2[1]
                + t**3 * pt3[1]
            )
            self._current.append((float(x), float(y)))

    def _qCurveToOne(self, pt1, pt2):
        if not self._current:
            return
        p0 = self._current[-1]
        for i in range(1, self.curve_steps + 1):
            t = i / self.curve_steps
            mt = 1.0 - t
            x = mt**2 * p0[0] + 2 * mt * t * pt1[0] + t**2 * pt2[0]
            y = mt**2 * p0[1] + 2 * mt * t * pt1[1] + t**2 * pt2[1]
            self._current.append((float(x), float(y)))

    def _closePath(self):
        if self._current:
            self.contours.append(self._current)
            self._current = []

    def _endPath(self):
        if self._current:
            self.contours.append(self._current)
            self._current = []


@dataclass
class TextLayoutResult:
    """Measured and positioned 2D text geometry ready to be extruded onto a bubble."""

    polygons: List[Polygon]
    width: float
    height: float
    lines: List[str]
    single_line_height: float = 0.0


def _wrap_text(text: str, max_chars_per_line: int = 24) -> List[str]:
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not cleaned:
        return [" "]
    raw_lines = cleaned.split("\n")
    wrapped: List[str] = []
    for raw in raw_lines:
        raw = raw.strip()
        if not raw:
            wrapped.append("")
            continue
        if len(raw) <= max_chars_per_line:
            wrapped.append(raw)
            continue
        words = raw.split()
        cur = ""
        for w in words:
            if not cur:
                cur = w
            elif len(cur) + 1 + len(w) <= max_chars_per_line:
                cur = f"{cur} {w}"
            else:
                wrapped.append(cur)
                cur = w
        if cur:
            wrapped.append(cur)
    return wrapped or [" "]


def _measure_str_width(
    text: str,
    cmap: dict,
    hmtx: dict,
    units_per_em: float,
    fallback_adv: float,
    letter_spacing: float = 0.0,
) -> float:
    total = 0.0
    for ch in text:
        g_name = cmap.get(ord(ch))
        if g_name and g_name in hmtx:
            total += float(hmtx[g_name][0])
        elif ch == " ":
            total += units_per_em * 0.30
        else:
            total += fallback_adv
    if len(text) > 1 and abs(letter_spacing) > 1e-8:
        total += float(len(text) - 1) * float(letter_spacing) * units_per_em
    return total


def measure_text_natural_width(
    text: str,
    font_path: Path,
    font_size: float,
    text_scale_x: float = 1.0,
    letter_spacing: float = 0.0,
) -> float:
    """Measure the un-wrapped maximum paragraph width of `text` in studs using font advance metrics."""
    font = TTFont(str(font_path))
    try:
        units_per_em = float(font["head"].unitsPerEm or 1000.0)
        cmap = font.getBestCmap() or {}
        hmtx = font["hmtx"].metrics if "hmtx" in font else {}
        fallback_adv = units_per_em * 0.55
        raw_paras = [p.strip() for p in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
        raw_paras = [p for p in raw_paras if p] or [" "]
        max_em = max(
            _measure_str_width(p, cmap, hmtx, units_per_em, fallback_adv, letter_spacing=letter_spacing)
            for p in raw_paras
        )
        scale_x = (float(font_size) * max(0.40, float(text_scale_x))) / units_per_em
        return float(max_em * scale_x)
    finally:
        font.close()


def _balanced_wrap_paragraph(
    words: List[str],
    num_lines: int,
    cmap: dict,
    hmtx: dict,
    units_per_em: float,
    fallback_adv: float,
    letter_spacing: float = 0.0,
) -> List[str]:
    """Partition `words` into `num_lines` balanced lines using exact Dynamic Programming.

    Minimizes the maximum line width first, then variance from the mean width, then prefers
    slightly fuller earlier lines for natural top-heavy reading flow (e.g. "Darling you" / "know I...").
    """
    n = len(words)
    k = min(max(1, int(num_lines)), n)
    if k == 1 or n <= 1:
        return [" ".join(words)]
    space_w = _measure_str_width(" ", cmap, hmtx, units_per_em, fallback_adv) + float(letter_spacing) * units_per_em * 2.0
    word_ws = [
        _measure_str_width(w, cmap, hmtx, units_per_em, fallback_adv, letter_spacing=letter_spacing)
        for w in words
    ]

    line_w = [[0.0] * (n + 1) for _ in range(n)]
    for i in range(n):
        acc = 0.0
        for j in range(i + 1, n + 1):
            acc = word_ws[i] if j == i + 1 else acc + space_w + word_ws[j - 1]
            line_w[i][j] = acc

    avg = line_w[0][n] / float(k)
    inf = float("inf")
    # dp[l][j] = (max_line_w, sum_sq_dev, neg_front_weight, prev_split)
    dp = [[(inf, inf, 0.0, -1)] * (n + 1) for _ in range(k + 1)]
    dp[0][0] = (0.0, 0.0, 0.0, -1)

    for l in range(1, k + 1):
        for j in range(l, n + 1):
            best = (inf, inf, 0.0, -1)
            for i in range(l - 1, j):
                prev_mm, prev_sq, prev_fw, _ = dp[l - 1][i]
                if prev_mm == inf:
                    continue
                w = line_w[i][j]
                mm = prev_mm if prev_mm > w else w
                sq = prev_sq + (w - avg) ** 2
                # Slight bonus for fuller earlier lines when max_w & variance tie
                fw = prev_fw - w * float(k - l + 1) * 1e-4
                is_better = False
                if mm < best[0] - 1e-6:
                    is_better = True
                elif abs(mm - best[0]) <= 1e-6:
                    if sq < best[1] - 1e-6:
                        is_better = True
                    elif abs(sq - best[1]) <= 1e-6 and fw < best[2]:
                        is_better = True
                if is_better:
                    best = (mm, sq, fw, i)
            dp[l][j] = best

    lines: List[str] = []
    cur = n
    for l in range(k, 0, -1):
        prev = dp[l][cur][3]
        lines.append(" ".join(words[prev:cur]))
        cur = prev
    lines.reverse()
    return lines


def choose_thumbnail_optimal_lines(
    text: str,
    font_path: Path,
    font_size: float,
    text_scale_x: float,
    letter_spacing: float,
    line_spacing: float,
    padding_x: float,
    padding_y: float,
    border_thickness: float,
    slot_avail_w: float,
    slot_avail_h: float,
    tail_protrusion: float,
    tail_extra_h: float = 0.0,
    cutout_extra_h: float = 0.0,
    is_double_bubble: bool = False,
    allow_drop_h: float = 0.0,
    auto_condense: bool = True,
) -> List[str]:
    """Select the DP-balanced line count (1, 2, or 3) that maximizes legibility inside a
    150x150 Roblox Catalog thumbnail AND in-game distance view while staying balanced.
    """
    font = TTFont(str(font_path))
    try:
        units_per_em = float(font["head"].unitsPerEm or 1000.0)
        cmap = font.getBestCmap() or {}
        hmtx = font["hmtx"].metrics if "hmtx" in font else {}
        fallback_adv = units_per_em * 0.55
        raw_paras = [p.strip() for p in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
        raw_paras = [p for p in raw_paras if p] or [" "]

        sx = max(0.40, float(text_scale_x))
        scale_x = (float(font_size) * sx) / units_per_em
        line_h = float(font_size) * 0.902

        def eval_k(k: int):
            lines_list: List[str] = []
            for p in raw_paras:
                words = p.split()
                if k == 1 or len(words) <= 1:
                    lines_list.append(p)
                else:
                    lines_list.extend(
                        _balanced_wrap_paragraph(
                            words, min(k, len(words)), cmap, hmtx, units_per_em, fallback_adv, letter_spacing=letter_spacing
                        )
                    )
            max_em = max(
                _measure_str_width(l, cmap, hmtx, units_per_em, fallback_adv, letter_spacing=letter_spacing)
                for l in lines_list
            )
            nat_w = max_em * scale_x
            target_tw = max(0.35, slot_avail_w - 2.0 * padding_x - 2.0 * border_thickness - tail_protrusion - 0.02)
            cx = max(0.70, target_tw / nat_w) if (auto_condense and nat_w > target_tw) else 1.0
            if auto_condense and len(lines_list) == 2 and slot_avail_w >= 2.8 and nat_w > 1.95:
                cx = min(cx, max(0.82, 1.95 / nat_w))
            tw = nat_w * cx
            n_lines = len(lines_list)
            th = line_h + max(0, n_lines - 1) * (float(font_size) * float(line_spacing))
            bw = max(0.48, tw + 2.0 * padding_x + 2.0 * border_thickness + tail_protrusion)
            bh = max(0.30, th + 2.0 * padding_y + 2.0 * border_thickness + tail_extra_h)
            tot_h = bh + max(0.0, float(cutout_extra_h))
            drop_h = allow_drop_h if (n_lines >= 2 or cutout_extra_h > 0.0) else 0.0
            sc = min(1.0, slot_avail_w / bw, (slot_avail_h + drop_h) / max(tot_h, 1e-4))
            fw, fh = bw * sc, tot_h * sc
            world_h = line_h * sc
            thumb_px = 132.0 * world_h / max(fw, fh, 1e-4)
            aspect = fw / max(fh, 1e-4)
            return k, lines_list, tw, fw, fh, aspect, world_h, thumb_px

        cands = [eval_k(k) for k in (1, 2, 3)]
        c1 = cands[0]
        if is_double_bubble:
            max_tw_dbl = max(0.45, (slot_avail_w / 0.50) - 2.0 * padding_x - 2.0 * border_thickness - tail_protrusion)
            if c1[7] >= 15.0 and c1[2] <= max_tw_dbl:
                return c1[1]
        elif c1[7] >= 18.8 and c1[6] >= 0.24:
            # Short phrases (e.g. "Hello!", "Hey, darling") stay sleek 1-line pills
            return c1[1]

        c2 = cands[1]
        if c2[7] >= 17.5 and c2[6] >= 0.22 and c2[5] >= 0.85:
            # Crisp 2-line balanced pill (prevents tall 3-line towers)
            return c2[1]

        def score(c):
            _k, _ls, _tw, _fw, _fh, asp, wh, tpx = c
            return min(tpx, 28.0) + wh * 25.0 - max(0.0, 0.85 - asp) * 35.0

        return max(cands, key=score)[1]
    finally:
        font.close()


def _fit_lines_to_width(
    text: str,
    cmap: dict,
    hmtx: dict,
    units_per_em: float,
    base_font_size: float,
    max_text_width: float,
    min_font_scale: float,
    text_scale_x: float = 1.0,
    letter_spacing: float = 0.0,
) -> Tuple[List[str], float]:
    """Proportional-shrink-first text layout.

    `max_text_width` already encodes the max unscaled single-line width allowed before
    exceeding `min_font_scale`. Returning fit_scale=1.0 keeps text/padding/border/tail
    proportions identical to the Hat bubble while pipeline.py scales the whole assembly cleanly.
    """
    _ = min_font_scale  # encoded into max_text_width by pipeline.py
    fallback_adv = units_per_em * 0.55
    base_scale = (float(base_font_size) * max(0.40, float(text_scale_x))) / units_per_em
    raw_paras = [p.strip() for p in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")]
    raw_paras = [p for p in raw_paras if p] or [" "]

    max_em_w = max_text_width / max(base_scale, 1e-8)

    def max_line_em(lines_list: List[str]) -> float:
        return max(
            (_measure_str_width(l, cmap, hmtx, units_per_em, fallback_adv, letter_spacing=letter_spacing) for l in lines_list),
            default=0.0,
        )

    # 1. If every explicit paragraph fits <= max_text_width, DO NOT wrap — keep sleek Hat-style pill!
    if max_line_em(raw_paras) <= max_em_w:
        return raw_paras, 1.0

    # 2. Only wrap into minimum balanced line count once 1-line scaling would drop below min_font_scale
    candidate_lines = raw_paras
    for extra in range(1, 5):
        candidate_lines = []
        for p in raw_paras:
            words = p.split()
            pw = _measure_str_width(p, cmap, hmtx, units_per_em, fallback_adv, letter_spacing=letter_spacing)
            if pw <= max_em_w or len(words) <= 1:
                candidate_lines.append(p)
            else:
                k = min(len(words), 1 + extra)
                candidate_lines.extend(
                    _balanced_wrap_paragraph(
                        words, k, cmap, hmtx, units_per_em, fallback_adv, letter_spacing=letter_spacing
                    )
                )
        if max_line_em(candidate_lines) <= max_em_w:
            return candidate_lines, 1.0

    return candidate_lines, 1.0


def build_text_layout(
    text: str,
    font_path: Path,
    font_size: float = 0.24,
    curve_steps: int = 2,
    line_spacing: float = 1.20,
    max_chars_per_line: int = 42,
    simplify_ratio: float = 0.005,
    max_text_width: Optional[float] = None,
    min_font_scale: float = 0.72,
    text_scale_x: float = 1.0,
    text_scale_y: float = 1.0,
    letter_spacing: float = 0.0,
    forced_lines: Optional[List[str]] = None,
) -> TextLayoutResult:
    """Convert text into centered, simplified 2D Shapely polygons fitted to slot width."""
    font = TTFont(str(font_path))
    units_per_em = float(font["head"].unitsPerEm or 1000.0)
    cmap = font.getBestCmap() or {}
    glyph_set = font.getGlyphSet()
    hmtx = font["hmtx"].metrics if "hmtx" in font else {}
    sx = float(np.clip(text_scale_x, 0.40, 2.50))
    sy = float(np.clip(text_scale_y, 0.40, 2.50))
    track_em = float(np.clip(letter_spacing, -0.05, 0.25)) * units_per_em

    if forced_lines:
        lines = list(forced_lines)
        fit_scale = 1.0
    elif max_text_width is not None and max_text_width > 0.05:
        lines, fit_scale = _fit_lines_to_width(
            text=text,
            cmap=cmap,
            hmtx=hmtx,
            units_per_em=units_per_em,
            base_font_size=font_size,
            max_text_width=max_text_width,
            min_font_scale=float(np.clip(min_font_scale, 0.45, 1.0)),
            text_scale_x=sx,
            letter_spacing=float(np.clip(letter_spacing, -0.05, 0.25)),
        )
    else:
        lines = _wrap_text(text, max_chars_per_line=max_chars_per_line)
        fit_scale = 1.0

    total_chars = sum(len(l) for l in lines)
    effective_steps = max(1, int(curve_steps))
    if total_chars > 32:
        effective_steps = min(effective_steps, 1)

    eff_font_size = float(font_size) * float(fit_scale)
    scale_x = (eff_font_size * sx) / units_per_em
    scale_y = (eff_font_size * sy) / units_per_em

    all_line_polys: List[Tuple[List[Polygon], float]] = []
    fallback_glyph_name = ".notdef" if ".notdef" in glyph_set else None
    space_advance = units_per_em * 0.30
    is_ttf = "glyf" in font

    for line in lines:
        cursor_x = 0.0
        line_polys: List[Polygon] = []
        for idx_ch, ch in enumerate(line):
            if idx_ch > 0:
                cursor_x += track_em
            if ch == " ":
                g_name = cmap.get(ord(" "))
                adv = hmtx[g_name][0] if g_name and g_name in hmtx else space_advance
                cursor_x += float(adv)
                continue
            g_name = cmap.get(ord(ch)) or fallback_glyph_name
            if not g_name or g_name not in glyph_set:
                cursor_x += space_advance
                continue
            adv = float(hmtx[g_name][0]) if g_name in hmtx else units_per_em * 0.55

            pen = _PolylinePen(glyph_set, curve_steps=effective_steps)
            try:
                glyph_set[g_name].draw(pen)
            except Exception:
                cursor_x += adv
                continue

            rings = [np.asarray(c, dtype=np.float64) for c in pen.contours if len(c) >= 3]
            if rings:
                glyph_polys = build_glyph_polygons_nonzero(rings, is_ttf=is_ttf)
                for gp in glyph_polys:
                    line_polys.append(shp_translate(gp, xoff=cursor_x, yoff=0.0))
            cursor_x += adv

        all_line_polys.append((line_polys, cursor_x))

    # Measure max single-line glyph height in studs (used for live distance readability grading)
    single_line_h = 0.0
    for lpolys, _ in all_line_polys:
        if not lpolys:
            continue
        ly_min = min(p.bounds[1] for p in lpolys)
        ly_max = max(p.bounds[3] for p in lpolys)
        single_line_h = max(single_line_h, float(ly_max - ly_min) * scale_y)

    # Position lines vertically and horizontally centered around (0, 0)
    positioned: List[Polygon] = []
    num_lines = len(all_line_polys)
    line_h = units_per_em * line_spacing

    for idx, (lpolys, line_adv) in enumerate(all_line_polys):
        y_off = (num_lines - 1 - idx) * line_h
        x_off = -line_adv / 2.0
        for p in lpolys:
            positioned.append(shp_translate(p, xoff=x_off, yoff=y_off))

    font.close()

    if not positioned:
        return TextLayoutResult(polygons=[], width=0.0, height=0.0, lines=lines)

    scaled = [shp_scale(p, xfact=scale_x, yfact=scale_y, origin=(0.0, 0.0)) for p in positioned]

    # Gentle Douglas-Peucker glyph simplification cuts redundant Impact collinear points by ~50%
    # while keeping letterforms sharp and reserving triangle budget for smooth bubbles & cutouts.
    tol = float(font_size) * min(sx, sy) * float(max(0.0, simplify_ratio))
    if tol > 1e-6:
        simplified: List[Polygon] = []
        for p in scaled:
            sp = p.simplify(tol, preserve_topology=True)
            if sp.is_empty or sp.area < p.area * 0.45:
                simplified.append(p)
            else:
                if not sp.is_valid:
                    sp = sp.buffer(0)
                if sp.is_empty or sp.geom_type not in ("Polygon", "MultiPolygon"):
                    simplified.append(p)
                elif sp.geom_type == "MultiPolygon":
                    simplified.extend([g for g in sp.geoms if g.area > 1e-8])
                else:
                    simplified.append(sp)
        if simplified:
            scaled = simplified

    u = unary_union(scaled)
    minx, miny, maxx, maxy = u.bounds
    cx = (minx + maxx) / 2.0
    cy = (miny + maxy) / 2.0
    centered = [shp_translate(p, xoff=-cx, yoff=-cy) for p in scaled]

    return TextLayoutResult(
        polygons=centered,
        width=float(maxx - minx),
        height=float(maxy - miny),
        lines=lines,
        single_line_height=float(single_line_h or (maxy - miny)),
    )


def extrude_text_layout(
    layout: TextLayoutResult,
    center_x: float,
    center_y: float,
    front_z: float,
    text_depth: float,
    material_key: str,
    embed_depth: float = 0.002,
) -> Optional[TaggedPart]:
    """Extrude a wafer-thin watertight TextLayoutResult fused cleanly onto front_z."""
    if not layout.polygons:
        return None

    safe_embed = min(float(embed_depth), max(0.001, float(front_z) * 0.35))
    z_min = float(front_z) - safe_embed
    z_max = float(front_z) + max(0.002, float(text_depth))
    parts: List[TaggedPart] = []

    for poly in layout.polygons:
        moved = shp_translate(poly, xoff=center_x, yoff=center_y)
        parts.extend(extrude_geometry_to_parts(moved, z_min=z_min, z_max=z_max, material_key=material_key))

    return concatenate_parts(parts, material_key=material_key)
