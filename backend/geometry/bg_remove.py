from __future__ import annotations

import hashlib
import os
import threading
from collections import OrderedDict, deque
from io import BytesIO
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from backend.config import RMBG_MODEL_PATH

try:
    import onnxruntime as _ort  # type: ignore

    HAS_ORT = True
except Exception:
    _ort = None
    HAS_ORT = False

try:
    import rembg as _rembg  # type: ignore

    _HAS_LEGACY_REMBG = True
except Exception:
    _rembg = None
    _HAS_LEGACY_REMBG = False

HAS_AI_MATTING = bool(HAS_ORT and RMBG_MODEL_PATH.exists())
HAS_REMBG = bool(HAS_AI_MATTING or _HAS_LEGACY_REMBG)

_ORT_LOCK = threading.Lock()
_ORT_SESSION = None
_PROB_CACHE: "OrderedDict[str, np.ndarray]" = OrderedDict()
_PROB_CACHE_MAX = 8

ALPHA_CUTOFF = 140


def _get_rmbg_session():
    """Thread-safe lazy singleton for bundled BRIA RMBG-1.4 ONNX Runtime CPU session."""
    global _ORT_SESSION
    if _ORT_SESSION is not None:
        return _ORT_SESSION
    if not HAS_ORT or _ort is None or not RMBG_MODEL_PATH.exists():
        return None
    with _ORT_LOCK:
        if _ORT_SESSION is None:
            opts = _ort.SessionOptions()
            opts.intra_op_num_threads = min(8, os.cpu_count() or 4)
            opts.graph_optimization_level = _ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            _ORT_SESSION = _ort.InferenceSession(
                str(RMBG_MODEL_PATH),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
    return _ORT_SESSION


def _guided_filter_gray(guide_01: np.ndarray, src_01: np.ndarray, radius: int = 4, eps: float = 1e-3) -> np.ndarray:
    """Fast pure-OpenCV guided filter snapping neural alpha probability edges to native image edges."""
    k = (radius * 2 + 1, radius * 2 + 1)
    mean_I = cv2.boxFilter(guide_01, cv2.CV_32F, k)
    mean_p = cv2.boxFilter(src_01, cv2.CV_32F, k)
    mean_Ip = cv2.boxFilter(guide_01 * src_01, cv2.CV_32F, k)
    cov_Ip = mean_Ip - mean_I * mean_p
    mean_II = cv2.boxFilter(guide_01 * guide_01, cv2.CV_32F, k)
    var_I = mean_II - mean_I * mean_I
    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I
    mean_a = cv2.boxFilter(a, cv2.CV_32F, k)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, k)
    return np.clip(mean_a * guide_01 + mean_b, 0.0, 1.0)


def _guided_filter_rgb(guide_rgb_01: np.ndarray, src_01: np.ndarray, radius: int = 4, eps: float = 1e-3) -> np.ndarray:
    """Fast vectorized 3-channel RGB guided filter snapping alpha edges using BOTH luminance & chroma.

    Solves the per-pixel 3x3 covariance linear system via closed-form symmetric cofactor inverse
    (zero Python loops), locking crisply onto white-on-white trims, ribbons, and hair strands.
    """
    k = (radius * 2 + 1, radius * 2 + 1)
    I_r = guide_rgb_01[:, :, 0]
    I_g = guide_rgb_01[:, :, 1]
    I_b = guide_rgb_01[:, :, 2]

    mean_Ir = cv2.boxFilter(I_r, cv2.CV_32F, k)
    mean_Ig = cv2.boxFilter(I_g, cv2.CV_32F, k)
    mean_Ib = cv2.boxFilter(I_b, cv2.CV_32F, k)
    mean_p = cv2.boxFilter(src_01, cv2.CV_32F, k)

    cov_Irp = cv2.boxFilter(I_r * src_01, cv2.CV_32F, k) - mean_Ir * mean_p
    cov_Igp = cv2.boxFilter(I_g * src_01, cv2.CV_32F, k) - mean_Ig * mean_p
    cov_Ibp = cv2.boxFilter(I_b * src_01, cv2.CV_32F, k) - mean_Ib * mean_p

    # Symmetric 3x3 covariance matrix Sigma + eps * I
    s_rr = cv2.boxFilter(I_r * I_r, cv2.CV_32F, k) - mean_Ir * mean_Ir + eps
    s_rg = cv2.boxFilter(I_r * I_g, cv2.CV_32F, k) - mean_Ir * mean_Ig
    s_rb = cv2.boxFilter(I_r * I_b, cv2.CV_32F, k) - mean_Ir * mean_Ib
    s_gg = cv2.boxFilter(I_g * I_g, cv2.CV_32F, k) - mean_Ig * mean_Ig + eps
    s_gb = cv2.boxFilter(I_g * I_b, cv2.CV_32F, k) - mean_Ig * mean_Ib
    s_bb = cv2.boxFilter(I_b * I_b, cv2.CV_32F, k) - mean_Ib * mean_Ib + eps

    # Symmetric cofactors & determinant
    c_rr = s_gg * s_bb - s_gb * s_gb
    c_rg = s_rb * s_gb - s_rg * s_bb
    c_rb = s_rg * s_gb - s_rb * s_gg
    c_gg = s_rr * s_bb - s_rb * s_rb
    c_gb = s_rg * s_rb - s_rr * s_gb
    c_bb = s_rr * s_gg - s_rg * s_rg

    det = s_rr * c_rr + s_rg * c_rg + s_rb * c_rb
    inv_det = 1.0 / np.maximum(det, 1e-12)

    a_r = (c_rr * cov_Irp + c_rg * cov_Igp + c_rb * cov_Ibp) * inv_det
    a_g = (c_rg * cov_Irp + c_gg * cov_Igp + c_gb * cov_Ibp) * inv_det
    a_b = (c_rb * cov_Irp + c_gb * cov_Igp + c_bb * cov_Ibp) * inv_det
    b = mean_p - a_r * mean_Ir - a_g * mean_Ig - a_b * mean_Ib

    mean_ar = cv2.boxFilter(a_r, cv2.CV_32F, k)
    mean_ag = cv2.boxFilter(a_g, cv2.CV_32F, k)
    mean_ab = cv2.boxFilter(a_b, cv2.CV_32F, k)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, k)

    return np.clip(mean_ar * I_r + mean_ag * I_g + mean_ab * I_b + mean_b, 0.0, 1.0)


def _ai_rmbg_prob_map(rgb: np.ndarray) -> np.ndarray:
    """Run local BRIA RMBG-1.4 FP16 ONNX segmentation (1024x1024) + RGB color-aware guided filter.

    Caches the last 8 probability maps by image SHA-256 so Sensitivity tweaks re-threshold in < 20ms.
    """
    h, w = rgb.shape[:2]
    digest = hashlib.sha256()
    digest.update(f"fp16_v1:{h}x{w}:".encode("ascii"))
    digest.update(np.ascontiguousarray(rgb).data)
    key = digest.hexdigest()

    cached = _PROB_CACHE.get(key)
    if cached is not None:
        _PROB_CACHE.move_to_end(key)
        return cached

    sess = _get_rmbg_session()
    if sess is None:
        raise RuntimeError("RMBG-1.4 ONNX model or onnxruntime is unavailable.")

    # Official RMBG-1.4 preprocessing: 1024x1024 bilinear, (x / 255.0 - 0.5) / 1.0, NCHW
    inp_meta = sess.get_inputs()[0]
    inp_dtype = np.float16 if "float16" in str(inp_meta.type) else np.float32
    resized = cv2.resize(rgb, (1024, 1024), interpolation=cv2.INTER_LINEAR)
    inp = (resized.astype(np.float32) / 255.0) - 0.5
    blob = np.transpose(inp, (2, 0, 1))[None, :, :, :].astype(inp_dtype)

    input_name = inp_meta.name
    output_name = sess.get_outputs()[0].name
    raw_out = sess.run([output_name], {input_name: blob})[0]
    mask = np.squeeze(raw_out).astype(np.float32)

    m_min, m_max = float(mask.min()), float(mask.max())
    if m_min < -0.05 or m_max > 1.05:
        mask = (mask - m_min) / max(m_max - m_min, 1e-6)
    else:
        mask = np.clip(mask, 0.0, 1.0)

    if mask.shape[0] != h or mask.shape[1] != w:
        interp = cv2.INTER_LINEAR if max(h, w) >= 1024 else cv2.INTER_AREA
        mask = cv2.resize(mask, (w, h), interpolation=interp)

    # RGB guided filter snaps neural silhouette sharply using both luminance and color contrast
    guide_rgb = rgb.astype(np.float32) / 255.0
    refined = _guided_filter_rgb(guide_rgb, mask, radius=4, eps=1e-3)

    _PROB_CACHE[key] = refined
    _PROB_CACHE.move_to_end(key)
    while len(_PROB_CACHE) > _PROB_CACHE_MAX:
        _PROB_CACHE.popitem(last=False)

    return refined


def _ai_rmbg_fg_mask(rgb: np.ndarray, sensitivity: float = 0.35) -> np.ndarray:
    """Hardened 4-stage RMBG-1.4 FP16 post-processing.

    - Stage A: Studio backdrop detection via portrait-safe upper-perimeter CIE Lab mode clustering.
    - Stage B: Exterior flat-backdrop noise suppression (removes stray corner clouds without
               touching high-confidence white gloves/headdress).
    - Stage C: Protected interior enclosure (prevents white aprons, skirts, and clothing pockets
               enclosed inside the subject silhouette from ever being punched out).
    - Stage D: High-confidence connectivity filter + conservative 1-px chroma-gated halo trim.
    """
    h, w = rgb.shape[:2]
    prob = _ai_rmbg_prob_map(rgb)
    sens = float(np.clip(sensitivity, 0.05, 0.95))
    # Default sens=0.35 -> thresh=0.455 (balanced hair wisps + clean solid silhouettes)
    thresh = float(np.clip(0.28 + sens * 0.50, 0.15, 0.85))
    fg = (prob >= thresh).astype(np.uint8) * 255

    # Stage A: Studio backdrop analysis
    lab_f32 = cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    bg_lab, bg_rgb, inlier_ratio, bg_sigma = _analyze_perimeter_bg(rgb, lab_f32)
    is_flat_studio = (inlier_ratio >= 0.55) and (bg_sigma <= 2.2)

    dist_lab = np.linalg.norm(lab_f32 - bg_lab[None, None, :], axis=2)
    dist_rgb = np.linalg.norm(rgb.astype(np.float32) - bg_rgb[None, None, :], axis=2)

    # Stage B: Exterior flat-backdrop noise suppression
    if is_flat_studio:
        bg_lab_tol = max(3.2, bg_sigma * 2.2)
        cand_bg = (dist_lab <= bg_lab_tol) & (dist_rgb <= 11.0)
        seed_mask = np.zeros((h, w), dtype=bool)
        seed_mask[0, :] = cand_bg[0, :]
        seed_mask[-1, :] = cand_bg[-1, :]
        seed_mask[:, 0] = cand_bg[:, 0]
        seed_mask[:, -1] = cand_bg[:, -1]
        if np.any(seed_mask):
            _, blbls = cv2.connectedComponents(cand_bg.astype(np.uint8), connectivity=4)
            s_lbls = np.unique(blbls[seed_mask])
            s_lbls = s_lbls[s_lbls > 0]
            ext_bg = np.isin(blbls, s_lbls)
            fg[ext_bg & (prob < 0.88)] = 0

    # Stage C: Protected interior enclosure (anti-skirt/apron hole guard)
    fg_area = max(1, int(np.count_nonzero(fg)))
    bg_u8 = (fg == 0).astype(np.uint8)
    n_bg, bg_labels, bg_stats, _ = cv2.connectedComponentsWithStats(bg_u8, connectivity=4)
    if n_bg > 1:
        border_lbls = set(
            int(v)
            for v in np.unique(
                np.concatenate([bg_labels[0, :], bg_labels[-1, :], bg_labels[:, 0], bg_labels[:, -1]])
            )
            if v > 0
        )
        for lbl in range(1, n_bg):
            if lbl in border_lbls:
                continue
            area = int(bg_stats[lbl, cv2.CC_STAT_AREA])
            hole_mask = bg_labels == lbl
            h_probs = prob[hole_mask]
            mean_p = float(h_probs.mean())
            med_p = float(np.median(h_probs))
            if is_flat_studio:
                match_mask = (dist_lab[hole_mask] <= max(4.5, bg_sigma * 3.0)) & (dist_rgb[hole_mask] <= 14.0)
                match_ratio = float(np.mean(match_mask))
                is_true_gap = (match_ratio >= 0.72) and (med_p < 0.20) and (area >= max(80, int(fg_area * 0.004)))
                if not is_true_gap:
                    fg[hole_mask] = 255
            else:
                if area <= max(250, int(fg_area * 0.025)) and mean_p >= 0.14:
                    fg[hole_mask] = 255

    # Stage D: High-confidence connectivity filter + conservative 1-px chroma-gated halo trim
    num_labels, fg_labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        main_idx = int(np.argmax(areas)) + 1
        max_area = int(areas.max())
        min_sec_area = max(40, int(max_area * 0.005))
        min_sec_prob = max(0.68, thresh + 0.18)
        keep = np.zeros_like(fg)
        keep[fg_labels == main_idx] = 255
        for lbl in range(1, num_labels):
            if lbl == main_idx:
                continue
            c_area = int(stats[lbl, cv2.CC_STAT_AREA])
            if c_area < min_sec_area:
                continue
            cm = fg_labels == lbl
            if float(prob[cm].mean()) < min_sec_prob:
                continue
            if is_flat_studio and float(np.median(dist_lab[cm])) <= 6.0:
                continue
            keep[cm] = 255
        fg = keep

    if is_flat_studio:
        bg_bool = fg == 0
        dist_ab = np.hypot(lab_f32[:, :, 1] - bg_lab[1], lab_f32[:, :, 2] - bg_lab[2])
        dist_L = np.abs(lab_f32[:, :, 0] - bg_lab[0])
        k3 = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        dil1 = cv2.dilate(bg_bool.astype(np.uint8), k3, iterations=1) > 0
        trim = dil1 & (~bg_bool) & (prob < min(0.82, thresh + 0.10)) & (dist_ab <= 3.0) & (dist_L <= 8.0)
        fg[trim] = 0

    return fg


def _resize_if_large(img: Image.Image, max_dim: int = 2048) -> Image.Image:
    """Only downscale strictly when larger than max_dim; use non-ringing BOX/AREA filtering."""
    w, h = img.size
    if max(w, h) <= max_dim:
        return img
    scale = max_dim / float(max(w, h))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    arr = np.asarray(img.convert("RGBA"), dtype=np.uint8)
    resized = cv2.resize(arr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return Image.fromarray(resized, mode="RGBA")


def _apply_normalized_crop(
    img: Image.Image,
    crop: Optional[Tuple[float, float, float, float]],
) -> Image.Image:
    if crop is None:
        return img
    x0f, y0f, x1f, y1f = crop
    x0f = float(np.clip(x0f, 0.0, 0.98))
    y0f = float(np.clip(y0f, 0.0, 0.98))
    x1f = float(np.clip(x1f, x0f + 0.02, 1.0))
    y1f = float(np.clip(y1f, y0f + 0.02, 1.0))
    w, h = img.size
    box = (
        int(round(x0f * w)),
        int(round(y0f * h)),
        max(int(round(x0f * w)) + 4, int(round(x1f * w))),
        max(int(round(y0f * h)) + 4, int(round(y1f * h))),
    )
    return img.crop(box)


def _crop_to_alpha(rgba: np.ndarray, pad: int = 1, alpha_thresh: int = ALPHA_CUTOFF) -> np.ndarray:
    """Strictly crop an RGBA image around its true opaque subject pixels with zero ghost margin."""
    out = rgba.copy()
    alpha = out[:, :, 3]
    # Hard-zero semi-transparent haze below alpha_thresh so no background dust remains
    out[alpha < alpha_thresh, 3] = 0
    ys, xs = np.where(out[:, :, 3] >= alpha_thresh)
    if len(xs) == 0 or len(ys) == 0:
        return out
    h, w = alpha.shape
    x0 = max(0, int(xs.min()) - pad)
    y0 = max(0, int(ys.min()) - pad)
    x1 = min(w, int(xs.max()) + 1 + pad)
    y1 = min(h, int(ys.max()) + 1 + pad)
    return out[y0:y1, x0:x1].copy()


def _border_color_std(rgb: np.ndarray) -> float:
    h, w = rgb.shape[:2]
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    border = np.vstack([lab[0, :, :], lab[h - 1, :, :], lab[:, 0, :], lab[:, w - 1, :]])
    return float(np.mean(np.std(border, axis=0)))


def _analyze_perimeter_bg(
    rgb: np.ndarray,
    lab_f32: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Identify the dominant background color mode on portrait-safe perimeter strips.

    Prioritizes the top strip + upper 72% of left/right columns (where studio/solid backgrounds
    live on portraits/busts whose shoulders touch the bottom corners), falling back to the full
    perimeter if the upper perimeter has no dominant cluster.

    Returns (bg_lab, bg_rgb, inlier_ratio, bg_sigma).
    """
    h, w = rgb.shape[:2]
    edge_h = max(1, int(h * 0.72))
    strip = min(3, max(1, min(h, w) // 8))

    upper_lab = np.vstack(
        [
            lab_f32[:strip, :, :].reshape(-1, 3),
            lab_f32[:edge_h, :strip, :].reshape(-1, 3),
            lab_f32[:edge_h, -strip:, :].reshape(-1, 3),
        ]
    )
    upper_rgb = np.vstack(
        [
            rgb[:strip, :, :].reshape(-1, 3),
            rgb[:edge_h, :strip, :].reshape(-1, 3),
            rgb[:edge_h, -strip:, :].reshape(-1, 3),
        ]
    )

    def _fit_mode(pts_lab: np.ndarray, pts_rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float, float]:
        bins = np.round(pts_lab / 3.0).astype(np.int32)
        _, inv, counts = np.unique(bins, axis=0, return_inverse=True, return_counts=True)
        top_idx = int(np.argmax(counts))
        mode_c = np.median(pts_lab[inv == top_idx], axis=0)
        d_pts = np.linalg.norm(pts_lab - mode_c[None, :], axis=1)
        inlier_mask = d_pts <= 6.5
        inliers = pts_lab[inlier_mask]
        ratio = float(np.count_nonzero(inlier_mask)) / max(1, len(pts_lab))
        if len(inliers) >= 12:
            bg_l = np.median(inliers, axis=0).astype(np.float32)
            bg_r = np.median(pts_rgb[inlier_mask], axis=0).astype(np.float32)
            mad = float(np.median(np.linalg.norm(inliers - bg_l[None, :], axis=1)))
        else:
            bg_l = mode_c.astype(np.float32)
            bg_r = np.median(pts_rgb, axis=0).astype(np.float32)
            mad = 5.0
        sigma = max(0.8, mad * 1.4826)
        return bg_l, bg_r, ratio, sigma

    bg_lab, bg_rgb, ratio, sigma = _fit_mode(upper_lab, upper_rgb)
    if ratio < 0.35:
        full_lab = np.vstack(
            [
                lab_f32[:strip, :, :].reshape(-1, 3),
                lab_f32[-strip:, :, :].reshape(-1, 3),
                lab_f32[:, :strip, :].reshape(-1, 3),
                lab_f32[:, -strip:, :].reshape(-1, 3),
            ]
        )
        full_rgb = np.vstack(
            [
                rgb[:strip, :, :].reshape(-1, 3),
                rgb[-strip:, :, :].reshape(-1, 3),
                rgb[:, :strip, :].reshape(-1, 3),
                rgb[:, -strip:, :].reshape(-1, 3),
            ]
        )
        f_lab, f_rgb, f_ratio, f_sigma = _fit_mode(full_lab, full_rgb)
        if f_ratio > ratio:
            return f_lab, f_rgb, f_ratio, f_sigma

    return bg_lab, bg_rgb, ratio, sigma


def _valid_edge_runs(mask_1d: np.ndarray, min_run: int) -> np.ndarray:
    """Keep only contiguous True runs of length >= min_run along a 1D image edge."""
    out = np.zeros_like(mask_1d, dtype=bool)
    if not np.any(mask_1d):
        return out
    padded = np.concatenate(([False], mask_1d, [False]))
    diff = np.diff(padded.astype(np.int8))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]
    for s, e in zip(starts, ends):
        if (e - s) >= min_run:
            out[s:e] = True
    return out


def _floodfill_border_bg_mask(rgb: np.ndarray, sensitivity: float = 0.35) -> np.ndarray:
    """Fast vectorized studio/portrait-safe foreground mask (255=fg, 0=bg).

    Uses true perceptual CIE Lab float32 mode clustering on the upper perimeter so dark/bright
    clothing touching the bottom corners NEVER poisons background seeds. Protects interior
    dark features (eyes, collar crevices) via exterior-only 4-connected seeding, and performs
    chroma-gated hair/JPEG halo de-fringing without eroding clothing or skin.
    """
    h, w = rgb.shape[:2]
    lab_f32 = cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    bg_lab, bg_rgb, inlier_ratio, bg_sigma = _analyze_perimeter_bg(rgb, lab_f32)
    sens = float(np.clip(sensitivity, 0.05, 0.95))

    dist_lab = np.linalg.norm(lab_f32 - bg_lab[None, None, :], axis=2)
    dist_rgb = np.linalg.norm(rgb.astype(np.float32) - bg_rgb[None, None, :], axis=2)
    dist_L = np.abs(lab_f32[:, :, 0] - bg_lab[0])
    dist_ab = np.hypot(lab_f32[:, :, 1] - bg_lab[1], lab_f32[:, :, 2] - bg_lab[2])

    is_flat_studio = (inlier_ratio >= 0.55) and (bg_sigma <= 1.8)
    core_lab_tol = max(3.5, bg_sigma * 2.5 + sens * (9.0 if is_flat_studio else 16.0))
    core_rgb_tol = max(10.0, (8.0 if is_flat_studio else 14.0) + sens * (22.0 if is_flat_studio else 34.0))
    cand_core = (dist_lab <= core_lab_tol) & (dist_rgb <= core_rgb_tol)

    if is_flat_studio:
        cand_bg = cand_core
    else:
        grad = np.zeros((h, w), dtype=np.float32)
        for ch in range(3):
            c_f = rgb[:, :, ch].astype(np.float32)
            gx = cv2.Scharr(c_f, cv2.CV_32F, 1, 0) / 16.0
            gy = cv2.Scharr(c_f, cv2.CV_32F, 0, 1) / 16.0
            grad = np.maximum(grad, np.hypot(gx, gy))
        grad_lab_tol = max(12.0, bg_sigma * 3.5 + sens * 22.0)
        cand_bg = cand_core | ((dist_lab <= grad_lab_tol) & (dist_ab <= 5.5 + sens * 7.0) & (grad <= 3.5))

    # Safe contiguous-run perimeter seeding (protecting bottom clothing folds touching the edge)
    seed_mask = np.zeros((h, w), dtype=bool)
    min_run_x = max(4 if w < 200 else 10, int(w * 0.04))
    min_run_y = max(4 if h < 200 else 10, int(h * 0.04))
    seed_mask[0, :] = _valid_edge_runs(cand_core[0, :], min_run_x)
    seed_mask[:, 0] = _valid_edge_runs(cand_core[:, 0], min_run_y)
    seed_mask[:, -1] = _valid_edge_runs(cand_core[:, -1], min_run_y)
    bot_core_ratio = float(np.count_nonzero(cand_core[-1, :])) / max(1, w)
    if bot_core_ratio >= 0.15:
        seed_mask[-1, :] = _valid_edge_runs(cand_core[-1, :], max(min_run_x, int(w * 0.08)))

    if not np.any(seed_mask):
        return np.full((h, w), 255, dtype=np.uint8)

    _, labels = cv2.connectedComponents(cand_bg.astype(np.uint8), connectivity=4)
    seed_lbls = np.unique(labels[seed_mask])
    seed_lbls = seed_lbls[seed_lbls > 0]
    bg = np.isin(labels, seed_lbls)

    # Chroma-aware exterior hair/JPEG halo de-fringe (never leaks into chromatic skin/clothing)
    k3 = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    chroma_gate = 4.0 + sens * 3.2
    halo_L_tol = 16.0 + sens * 26.0
    max_steps = 7 if max(h, w) >= 400 else 3
    for step in range(max_steps):
        dil = cv2.dilate(bg.astype(np.uint8), k3, iterations=1) > 0
        step_L = halo_L_tol * (1.0 - step * 0.08)
        add = dil & (~bg) & (dist_ab <= chroma_gate) & (dist_L <= step_L)
        if not np.any(add):
            break
        bg |= add

    fg = (~bg).astype(np.uint8) * 255
    num_labels, fg_labels, stats, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    if num_labels > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        max_area = int(areas.max())
        keep = np.zeros_like(fg)
        for lbl in range(1, num_labels):
            if stats[lbl, cv2.CC_STAT_AREA] >= max(24, int(max_area * 0.004)):
                keep[fg_labels == lbl] = 255
        fg = keep

    return np.where(fg >= 128, 255, 0).astype(np.uint8)


def _grabcut_photo_fg_mask(rgb: np.ndarray) -> np.ndarray:
    """Portrait-safe GrabCut fallback for textured/photographic backgrounds (runs fast <= 640px).

    Never blindly forces the bottom border to GC_BGD so portrait torsos/shoulders touching the
    bottom edge are preserved.
    """
    h, w = rgb.shape[:2]
    if h < 16 or w < 16:
        return np.full((h, w), 255, dtype=np.uint8)

    scale = min(1.0, 640.0 / float(max(h, w)))
    if scale < 1.0:
        sw, sh = max(16, int(round(w * scale))), max(16, int(round(h * scale)))
        work = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)
    else:
        work = rgb
        sw, sh = w, h

    # Seed top & upper sides as definite background, interior center as probable/definite foreground
    mask = np.full((sh, sw), cv2.GC_PR_FGD, dtype=np.uint8)
    mx = max(2, int(sw * 0.06))
    my_top = max(2, int(sh * 0.05))
    upper_h = max(4, int(sh * 0.72))
    mask[:my_top, :] = cv2.GC_BGD
    mask[:upper_h, :mx] = cv2.GC_BGD
    mask[:upper_h, -mx:] = cv2.GC_BGD
    # Soft background hint on bottom-edge left/right margins only if outside central 76%
    b_margin = max(2, int(sw * 0.12))
    mask[upper_h:, :b_margin] = cv2.GC_PR_BGD
    mask[upper_h:, -b_margin:] = cv2.GC_PR_BGD
    # Definite foreground core (center face/chest zone)
    cx0, cx1 = int(sw * 0.32), int(sw * 0.68)
    cy0, cy1 = int(sh * 0.25), int(sh * 0.88)
    if cx1 > cx0 and cy1 > cy0:
        mask[cy0:cy1, cx0:cx1] = cv2.GC_FGD

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    bgr = cv2.cvtColor(work, cv2.COLOR_RGB2BGR)
    try:
        cv2.grabCut(bgr, mask, None, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_MASK)
        out = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, k, iterations=1)
        if scale < 1.0:
            out = cv2.resize(out, (w, h), interpolation=cv2.INTER_NEAREST)
        return out
    except Exception:
        return np.full((h, w), 255, dtype=np.uint8)


def _grabcut_fg_mask(rgb: np.ndarray, sensitivity: float = 0.35) -> np.ndarray:
    """Refine foreground segmentation using portrait-safe GrabCut seeded by studio flood-fill."""
    h, w = rgb.shape[:2]
    init_fg = _floodfill_border_bg_mask(rgb, sensitivity=sensitivity)
    fg_ratio = float(np.count_nonzero(init_fg >= ALPHA_CUTOFF)) / max(1, h * w)
    if fg_ratio > 0.90 or fg_ratio < 0.03:
        return _grabcut_photo_fg_mask(rgb)

    scale = min(1.0, 640.0 / float(max(h, w)))
    if scale < 1.0:
        sw, sh = max(16, int(round(w * scale))), max(16, int(round(h * scale)))
        work = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA)
        work_fg = cv2.resize(init_fg, (sw, sh), interpolation=cv2.INTER_NEAREST)
    else:
        work = rgb
        work_fg = init_fg
        sw, sh = w, h

    # Detect whether the subject touches the bottom edge (portrait/bust) so we never erase clothing!
    bot_bg_ratio = float(np.count_nonzero(work_fg[-2:, :] < 32)) / max(1, 2 * sw)

    mask = np.where(work_fg >= ALPHA_CUTOFF, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(np.uint8)
    # Mark strictly confirmed exterior background pixels (eroded away from hair edge) as GC_BGD
    k_er = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    sure_bg = cv2.erode((work_fg < 32).astype(np.uint8), k_er, iterations=1) > 0
    if bot_bg_ratio < 0.25:
        sure_bg[-max(3, sh // 16) :, :] = False
    mask[sure_bg] = cv2.GC_BGD

    # Protect solid interior subject core as GC_FGD so dark clothing/neck shadows stay intact
    sure_fg = cv2.erode((work_fg >= ALPHA_CUTOFF).astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)), iterations=1) > 0
    mask[sure_fg] = cv2.GC_FGD

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    bgr = cv2.cvtColor(work, cv2.COLOR_RGB2BGR)
    try:
        cv2.grabCut(bgr, mask, None, bgd_model, fgd_model, 4, cv2.GC_INIT_WITH_MASK)
        out = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        if scale < 1.0:
            out = cv2.resize(out, (w, h), interpolation=cv2.INTER_NEAREST)
        return out
    except Exception:
        return init_fg


def crop_cutout_rgba(
    full_rgba_img: Image.Image,
    crop: Optional[Tuple[float, float, float, float]] = None,
) -> Image.Image:
    """Slice an already-masked full-canvas RGBA cutout without re-running background removal."""
    cropped_img = _apply_normalized_crop(full_rgba_img.convert("RGBA"), crop)
    trimmed = _crop_to_alpha(np.asarray(cropped_img, dtype=np.uint8), pad=1, alpha_thresh=ALPHA_CUTOFF)
    return _resize_if_large(Image.fromarray(trimmed, mode="RGBA"), max_dim=2048)


def remove_background(
    image_bytes: bytes,
    mode: str = "auto",
    sensitivity: float = 0.35,
    crop: Optional[Tuple[float, float, float, float]] = None,
    auto_crop: bool = True,
) -> Tuple[Image.Image, str]:
    """Automatically remove image background and optionally tightly crop to opaque silhouette."""
    img = Image.open(BytesIO(image_bytes)).convert("RGBA")
    img = _apply_normalized_crop(img, crop)
    rgba_raw = np.asarray(img, dtype=np.uint8)
    alpha_raw = rgba_raw[:, :, 3]
    transparent_ratio = float(np.count_nonzero(alpha_raw < 240)) / max(1, alpha_raw.size)

    # 1. Explicit keep_alpha or auto-detect meaningful transparency:
    # Crop to true opaque bounds FIRST so native artwork pixels are preserved without wasted downscaling!
    if mode == "keep_alpha" or (mode == "auto" and transparent_ratio > 0.02):
        if not auto_crop:
            out_raw = rgba_raw.copy()
            out_raw[out_raw[:, :, 3] < ALPHA_CUTOFF, 3] = 0
            return Image.fromarray(out_raw, mode="RGBA"), "keep_alpha"
        cropped = _crop_to_alpha(rgba_raw, pad=1, alpha_thresh=ALPHA_CUTOFF)
        out_img = _resize_if_large(Image.fromarray(cropped, mode="RGBA"), max_dim=2048)
        return out_img, "keep_alpha"

    img = _resize_if_large(img, max_dim=2048)
    rgba = np.asarray(img, dtype=np.uint8)

    rgb = rgba[:, :, :3]
    # 2. Local Neural AI Matting (BRIA RMBG-1.4 via ONNX Runtime) for auto & explicit "ai" modes
    if mode in ("ai", "auto") and (HAS_ORT and RMBG_MODEL_PATH.exists()):
        try:
            fg_mask = _ai_rmbg_fg_mask(rgb, sensitivity=sensitivity)
            if np.count_nonzero(fg_mask >= ALPHA_CUTOFF) >= 20:
                out = rgba.copy()
                out[:, :, 3] = fg_mask
                if not auto_crop:
                    out[out[:, :, 3] < ALPHA_CUTOFF, 3] = 0
                    return Image.fromarray(out, mode="RGBA"), "ai_rmbg"
                cropped = _crop_to_alpha(out, pad=1, alpha_thresh=ALPHA_CUTOFF)
                return Image.fromarray(cropped, mode="RGBA"), "ai_rmbg"
        except Exception:
            if mode == "ai":
                # Graceful fallback to studio flood-fill/GrabCut if neural session fails
                pass

    # 3. Optional legacy rembg fallback if installed
    if mode == "auto" and _HAS_LEGACY_REMBG and _rembg is not None:
        try:
            buf = BytesIO()
            img.save(buf, format="PNG")
            out_bytes = _rembg.remove(buf.getvalue())
            out_img = Image.open(BytesIO(out_bytes)).convert("RGBA")
            if not auto_crop:
                out_raw = np.asarray(out_img, dtype=np.uint8).copy()
                out_raw[out_raw[:, :, 3] < ALPHA_CUTOFF, 3] = 0
                return Image.fromarray(out_raw, mode="RGBA"), "rembg"
            out_arr = _crop_to_alpha(np.asarray(out_img, dtype=np.uint8), pad=1, alpha_thresh=ALPHA_CUTOFF)
            return Image.fromarray(out_arr, mode="RGBA"), "rembg"
        except Exception:
            pass

    if mode == "grabcut":
        fg_mask = _grabcut_fg_mask(rgb, sensitivity=sensitivity)
        engine = "grabcut"
    elif mode == "floodfill":
        fg_mask = _floodfill_border_bg_mask(rgb, sensitivity=sensitivity)
        engine = "floodfill"
    else:
        # Auto: analyze upper perimeter mode first so bright/dark clothing touching the bottom edge
        # never triggers a false GrabCut downgrade on clean studio backdrops!
        lab_f32 = cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
        _bg_lab, _bg_rgb, inlier_ratio, bg_sigma = _analyze_perimeter_bg(rgb, lab_f32)
        if inlier_ratio >= 0.35 and bg_sigma <= 6.5:
            fg_mask = _floodfill_border_bg_mask(rgb, sensitivity=sensitivity)
            engine = "floodfill"
            fg_ratio = float(np.count_nonzero(fg_mask >= ALPHA_CUTOFF)) / max(1, fg_mask.size)
            if fg_ratio > 0.94 or fg_ratio < 0.03:
                gc_mask = _grabcut_photo_fg_mask(rgb)
                gc_ratio = float(np.count_nonzero(gc_mask >= ALPHA_CUTOFF)) / max(1, gc_mask.size)
                if 0.03 <= gc_ratio <= 0.96:
                    fg_mask = gc_mask
                    engine = "grabcut_auto"
        else:
            gc_mask = _grabcut_photo_fg_mask(rgb)
            gc_ratio = float(np.count_nonzero(gc_mask >= ALPHA_CUTOFF)) / max(1, gc_mask.size)
            if 0.03 <= gc_ratio <= 0.96:
                fg_mask = gc_mask
                engine = "grabcut_auto"
            else:
                fg_mask = _floodfill_border_bg_mask(rgb, sensitivity=sensitivity)
                engine = "floodfill"

    if np.count_nonzero(fg_mask >= ALPHA_CUTOFF) < 20:
        if not auto_crop:
            out_raw = rgba.copy()
            out_raw[out_raw[:, :, 3] < ALPHA_CUTOFF, 3] = 0
            return Image.fromarray(out_raw, mode="RGBA"), "fallback_full"
        cropped = _crop_to_alpha(rgba, pad=1, alpha_thresh=ALPHA_CUTOFF)
        return Image.fromarray(cropped, mode="RGBA"), "fallback_full"

    out = rgba.copy()
    out[:, :, 3] = fg_mask
    if not auto_crop:
        out[out[:, :, 3] < ALPHA_CUTOFF, 3] = 0
        return Image.fromarray(out, mode="RGBA"), engine
    cropped = _crop_to_alpha(out, pad=1, alpha_thresh=ALPHA_CUTOFF)
    return Image.fromarray(cropped, mode="RGBA"), engine


def voronoi_dilate_rgba(
    rgba_img: Image.Image,
    alpha_thresh: int = ALPHA_CUTOFF,
    fill_rgb: Tuple[int, int, int] = (255, 255, 255),
) -> Image.Image:
    """Exact full-region Euclidean Voronoi dilation from opaque pixels (alpha >= alpha_thresh).

    Every opaque pixel stays bit-for-bit untouched while every transparent pixel across the
    entire padded tile inherits its exact nearest opaque edge color, eliminating white/dark
    fringes at every GPU mipmap level (0 through 6+).
    """
    arr = np.asarray(rgba_img.convert("RGBA"), dtype=np.uint8)
    rgb = arr[:, :, :3]
    alpha = arr[:, :, 3]
    opaque = (alpha >= alpha_thresh).astype(np.uint8)

    if np.count_nonzero(opaque) == 0:
        return Image.new("RGB", rgba_img.size, fill_rgb)
    if np.all(opaque):
        return Image.fromarray(rgb.copy(), mode="RGB")

    # distanceTransformWithLabels assigns label 1..N to each zero pixel in raster order
    inv = (1 - opaque).astype(np.uint8)
    _, labels = cv2.distanceTransformWithLabels(inv, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.where(opaque > 0)
    idx = np.clip(labels - 1, 0, len(ys) - 1)
    out = rgb[ys[idx], xs[idx]].copy()
    # Guarantee exact original RGB on all opaque pixels
    out[opaque > 0] = rgb[opaque > 0]
    return Image.fromarray(out, mode="RGB")


def dilate_edge_bleed(
    rgba_img: Image.Image,
    fill_rgb: Tuple[int, int, int] = (255, 255, 255),
    iterations: int = 18,
) -> Image.Image:
    """Dilate RGB colors outward from opaque pixels via exact Voronoi dilation (mipmap-bleed-free)."""
    _ = iterations  # retained for backwards-compatible signature; Voronoi covers full region
    return voronoi_dilate_rgba(rgba_img, alpha_thresh=ALPHA_CUTOFF, fill_rgb=fill_rgb)


def extract_dominant_colors(rgba_img: Image.Image, max_colors: int = 8) -> List[str]:
    """Extract dominant true-sRGB hex colors strictly from opaque pixels (alpha >= ALPHA_CUTOFF)."""
    arr = np.asarray(rgba_img.convert("RGBA"), dtype=np.uint8)
    opaque_rgb = arr[arr[:, :, 3] >= ALPHA_CUTOFF, :3]
    if len(opaque_rgb) == 0:
        return []

    max_samples = 16384
    if len(opaque_rgb) > max_samples:
        step = max(1, len(opaque_rgb) // max_samples)
        opaque_rgb = opaque_rgb[::step][:max_samples]

    n = len(opaque_rgb)
    width = min(128, n)
    height = (n + width - 1) // width
    total = width * height
    if total > n:
        pad = np.repeat(opaque_rgb[:1], total - n, axis=0)
        sample_arr = np.vstack([opaque_rgb, pad]).reshape((height, width, 3))
    else:
        sample_arr = opaque_rgb[:total].reshape((height, width, 3))

    sample_img = Image.fromarray(sample_arr, mode="RGB")
    n_quant = min(24, max(max_colors * 3, 12))
    quant = sample_img.quantize(colors=n_quant, method=Image.Quantize.MEDIANCUT)
    palette_raw = quant.getpalette() or []
    color_counts = quant.getcolors(maxcolors=n_quant + 4) or []
    color_counts.sort(key=lambda item: item[0], reverse=True)

    selected: List[Tuple[int, int, int]] = []
    for _count, pal_idx in color_counts:
        base = int(pal_idx) * 3
        if base + 2 >= len(palette_raw):
            continue
        rgb = (int(palette_raw[base]), int(palette_raw[base + 1]), int(palette_raw[base + 2]))
        if any(
            ((rgb[0] - s[0]) ** 2 + (rgb[1] - s[1]) ** 2 + (rgb[2] - s[2]) ** 2) ** 0.5 < 24.0
            for s in selected
        ):
            continue
        selected.append(rgb)
        if len(selected) >= max_colors:
            break

    return [f"#{r:02x}{g:02x}{b:02x}" for r, g, b in selected]
