"""Image preprocessing, letterboxing, multi-cue torso bib ROI localization, deskew, and sharpness gating."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional

import cv2
import numpy as np

from vision.types import BBox, BibLocSource, BibSide

# Crouched + upright road/criterium torso search fractions inside YOLO/RF-DETR person box.
# Covers high crouched lower-backs (0.08-0.35), mid-backs (0.25-0.50), upright lower-backs
# (0.35-0.60), and hip bibs while excluding helmets (< 0.08) and shorts/wheels (> 0.62).
_ROI_FRACTIONS: dict[str, tuple[float, float, float, float]] = {
    "auto": (0.04, 0.08, 0.96, 0.62),
    "left": (0.02, 0.08, 0.58, 0.62),
    "center": (0.20, 0.08, 0.80, 0.62),
    "right": (0.42, 0.08, 0.98, 0.62),
}

_KERNEL_CLOSE = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
_KERNEL_OPEN = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
_KERNEL_OPEN_TINY = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
_KERNEL_DILATE_5 = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))


@dataclass
class BibLocalizationResult:
    """Result of locating a race bib inside a rider's torso search ROI."""

    bib_bbox: BBox
    search_bbox: BBox
    localized: bool
    source: BibLocSource = "none"
    score: float = 0.0
    angle_deg: float = 0.0
    quad: Optional[tuple[tuple[float, float], ...]] = None


@dataclass
class PreprocessConfig:
    """Configuration for bib crop enhancement prior to OCR."""

    enable_letterbox: bool = True
    target_size: tuple[int, int] = (128, 64)  # (width, height)
    border_value: int = 114
    enable_clahe: bool = True
    clahe_clip: float = 2.0
    enable_sharpen: bool = True
    upscale_min_height: int = 32


def letterbox_image(
    image_bgr: np.ndarray,
    target_size: tuple[int, int] = (640, 640),
    color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Resize preserving aspect ratio and pad to target_size=(width, height).

    Returns ``(canvas_bgr, scale, (pad_left, pad_top))`` where ``scale`` maps
    original pixel coordinates to letterboxed coordinates:
    ``x_lb = x_orig * scale + pad_left``.
    """
    target_w, target_h = int(target_size[0]), int(target_size[1])
    if target_w <= 0 or target_h <= 0:
        raise ValueError(f"target_size must be positive (w, h), got {target_size}")

    canvas = np.full((target_h, target_w, 3), color, dtype=np.uint8)
    if image_bgr is None or image_bgr.size == 0:
        return canvas, 1.0, (0, 0)

    if image_bgr.ndim == 2:
        src = cv2.cvtColor(image_bgr, cv2.COLOR_GRAY2BGR)
    elif image_bgr.shape[2] == 4:
        src = cv2.cvtColor(image_bgr, cv2.COLOR_BGRA2BGR)
    else:
        src = image_bgr

    orig_h, orig_w = src.shape[:2]
    if orig_w == 0 or orig_h == 0:
        return canvas, 1.0, (0, 0)

    scale = min(target_w / float(orig_w), target_h / float(orig_h))
    new_w = max(1, min(target_w, int(round(orig_w * scale))))
    new_h = max(1, min(target_h, int(round(orig_h * scale))))

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(src, (new_w, new_h), interpolation=interp)

    pad_left = (target_w - new_w) // 2
    pad_top = (target_h - new_h) // 2
    canvas[pad_top : pad_top + new_h, pad_left : pad_left + new_w] = resized
    return canvas, float(scale), (int(pad_left), int(pad_top))


def unletterbox_bbox(
    bbox: BBox,
    scale: float,
    pad: tuple[int, int],
    orig_w: int,
    orig_h: int,
) -> BBox:
    """Project a bounding box from letterboxed space back into original frame pixels."""
    safe_scale = max(float(scale), 1e-8)
    pad_left, pad_top = float(pad[0]), float(pad[1])
    x1 = (bbox.x1 - pad_left) / safe_scale
    y1 = (bbox.y1 - pad_top) / safe_scale
    x2 = (bbox.x2 - pad_left) / safe_scale
    y2 = (bbox.y2 - pad_top) / safe_scale
    return BBox(x1=x1, y1=y1, x2=x2, y2=y2).clamp(orig_w, orig_h)


def compute_torso_search_roi(
    rider_bbox: BBox,
    img_w: int,
    img_h: int,
    bib_side: BibSide = "auto",
) -> BBox:
    """Compute the torso search ROI inside ``rider_bbox`` in frame pixel coordinates."""
    if bib_side not in _ROI_FRACTIONS:
        raise ValueError(
            f"Unsupported bib_side={bib_side!r}; expected one of {tuple(_ROI_FRACTIONS)}"
        )
    clamped_rider = rider_bbox.clamp(img_w, img_h)
    rw = clamped_rider.width
    rh = clamped_rider.height
    fx1, fy1, fx2, fy2 = _ROI_FRACTIONS[bib_side]
    return BBox(
        x1=clamped_rider.x1 + rw * fx1,
        y1=clamped_rider.y1 + rh * fy1,
        x2=clamped_rider.x1 + rw * fx2,
        y2=clamped_rider.y1 + rh * fy2,
    ).clamp(img_w, img_h)


def _normalize_oriented_rect(
    rect: tuple[tuple[float, float], tuple[float, float], float],
) -> tuple[float, float, float, float, float, np.ndarray]:
    """Extract upright-normalized ``(cx, cy, bib_w, bib_h, angle_deg, pts)`` from ``minAreaRect``.

    ``angle_deg`` lies in ``[-45.0, 45.0]`` and uses OpenCV's image-space sign convention:
    positive when the horizontal edge slopes down-right, so
    ``cv2.getRotationMatrix2D(center, angle_deg, 1.0)`` deskews the bib back to horizontal.
    """
    pts = cv2.boxPoints(rect).astype(np.float32)
    best_abs = 999.0
    best_angle = 0.0
    best_idx = 0
    for i in range(4):
        p0 = pts[i]
        p1 = pts[(i + 1) % 4]
        dx = float(p1[0] - p0[0])
        dy = float(p1[1] - p0[1])
        if dx < 0.0:
            dx = -dx
            dy = -dy
        elif dx == 0.0 and dy < 0.0:
            dy = -dy
        ang = math.degrees(math.atan2(dy, max(dx, 1e-6)))
        if abs(ang) < best_abs:
            best_abs = abs(ang)
            best_angle = ang
            best_idx = i

    bib_w = float(np.linalg.norm(pts[(best_idx + 1) % 4] - pts[best_idx]))
    bib_h = float(np.linalg.norm(pts[(best_idx + 2) % 4] - pts[(best_idx + 1) % 4]))
    cx = float(rect[0][0])
    cy = float(rect[0][1])
    best_angle = max(-45.0, min(45.0, best_angle))
    return cx, cy, bib_w, bib_h, best_angle, pts


def _order_quad_points(pts: np.ndarray, angle_deg: float) -> tuple[tuple[float, float], ...]:
    """Order 4 corners as ``(tl, tr, br, bl)`` in image coordinates."""
    cx = float(np.mean(pts[:, 0]))
    cy = float(np.mean(pts[:, 1]))
    rad = math.radians(angle_deg)
    ca, sa = math.cos(rad), math.sin(rad)
    # Rotate by +angle_deg (matching cv2.getRotationMatrix2D CCW) to align axes
    dx = pts[:, 0] - cx
    dy = pts[:, 1] - cy
    rx = dx * ca + dy * sa
    ry = -dx * sa + dy * ca
    order = [0, 0, 0, 0]
    for i in range(4):
        is_right = rx[i] >= 0.0
        is_bot = ry[i] >= 0.0
        if not is_right and not is_bot:
            order[0] = i
        elif is_right and not is_bot:
            order[1] = i
        elif is_right and is_bot:
            order[2] = i
        else:
            order[3] = i
    if len(set(order)) < 4:
        # Fallback: angle-sort around centroid
        angles = np.arctan2(dy, dx)
        order = np.argsort(angles).tolist()
    return tuple((float(pts[idx, 0]), float(pts[idx, 1])) for idx in order)


def _expand_oriented_quad(
    pts: np.ndarray,
    pad_x_ratio: float,
    pad_y_ratio: float,
    angle_deg: float,
) -> tuple[tuple[float, float], ...]:
    """Expand an oriented quad outward along its local horizontal/vertical axes."""
    ordered = _order_quad_points(pts, angle_deg)
    tl, tr, br, bl = (np.asarray(p, dtype=np.float32) for p in ordered)
    hx = 0.5 * ((tr - tl) + (br - bl))
    vy = 0.5 * ((bl - tl) + (br - tr))
    dx = hx * float(pad_x_ratio)
    dy = vy * float(pad_y_ratio)
    expanded = (
        tl - dx - dy,
        tr + dx - dy,
        br + dx + dy,
        bl - dx + dy,
    )
    return tuple((float(p[0]), float(p[1])) for p in expanded)


def _score_oriented_white_quads(
    mask: np.ndarray,
    gray: np.ndarray,
    roi_area: float,
    roi_h: int,
    roi_w: int,
    rider_bbox: BBox,
    ox1: float,
    oy1: float,
    bib_side: BibSide,
    velocity_x: float,
) -> tuple[float, Optional[tuple[np.ndarray, float, tuple[float, float, float, float]]]]:
    """Score oriented white-quad bib candidates inside ``mask`` using ``minAreaRect``."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_score = -1.0
    best_cand: Optional[tuple[np.ndarray, float, tuple[float, float, float, float]]] = None
    rider_h = max(1.0, rider_bbox.height)
    rider_w = max(1.0, rider_bbox.width)

    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if roi_area <= 0.0:
            continue
        area_ratio = area / roi_area
        if area_ratio < 0.015 or area_ratio > 0.72:
            continue

        rect = cv2.minAreaRect(cnt)
        cx, cy, bw, bh, angle_deg, pts = _normalize_oriented_rect(rect)
        if bw < 8.0 or bh < 8.0:
            continue

        aspect = bw / max(bh, 1e-6)
        if aspect < 0.65 or aspect > 2.85:
            continue

        rect_area = max(bw * bh, 1e-6)
        rectangularity = area / rect_area
        if rectangularity < 0.50:
            continue

        # Measure ink contrast strictly inside the contour mask so tilted jersey backgrounds don't dilute it.
        bx, by, aw, ah = cv2.boundingRect(cnt)
        x1 = max(0, bx)
        y1 = max(0, by)
        x2 = min(roi_w, bx + aw)
        y2 = min(roi_h, by + ah)
        if x2 <= x1 or y2 <= y1:
            continue

        patch_gray = gray[y1:y2, x1:x2]
        local_mask = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
        shifted_cnt = cnt.copy()
        shifted_cnt[:, 0, 0] -= x1
        shifted_cnt[:, 0, 1] -= y1
        cv2.drawContours(local_mask, [shifted_cnt], -1, 255, thickness=-1)
        inside_vals = patch_gray[local_mask > 0]
        if inside_vals.size < 16:
            continue

        mean_val = float(np.mean(inside_vals))
        contrast_std = float(np.std(inside_vals))
        dark_frac = float(np.mean(inside_vals < (mean_val - 26.0)))

        # Reject flat featureless white blobs (glare/sky/helmet highlight with no digits).
        if contrast_std < 12.0 and dark_frac < 0.02:
            continue

        # Soft vertical torso prior (crouched & upright lower-back peaks at 0.15..0.52 of rider height).
        cy_rel = (oy1 + cy - rider_bbox.y1) / rider_h
        if 0.15 <= cy_rel <= 0.52:
            vert_bonus = 0.08
        elif cy_rel < 0.11 and dark_frac < 0.05:
            vert_bonus = -0.14
        else:
            vert_bonus = 0.0

        # Soft horizontal rear-side prior when auto-detecting on laterally moving cyclists.
        horiz_bonus = 0.0
        if bib_side == "auto" and abs(velocity_x) >= 2.0:
            cx_rel = (ox1 + cx - rider_bbox.x1) / rider_w
            if (velocity_x > 0.0 and cx_rel <= 0.65) or (velocity_x < 0.0 and cx_rel >= 0.35):
                horiz_bonus = 0.06

        aspect_score = 1.0 - min(1.0, abs(aspect - 1.35) / 1.45)
        contrast_score = min(1.0, contrast_std / 52.0)
        ink_bonus = min(0.38, dark_frac * 1.55)
        area_score = min(1.0, area_ratio / 0.28)
        score = (
            0.30 * rectangularity
            + 0.28 * contrast_score
            + 0.18 * aspect_score
            + 0.14 * area_score
            + ink_bonus
            + vert_bonus
            + horiz_bonus
        )

        if score > best_score:
            best_score = score
            best_cand = (pts, angle_deg, (cx, cy, bw, bh))

    return best_score, best_cand


def _score_ink_cluster_fallback(
    gray: np.ndarray,
    s_ch: np.ndarray,
    v_ch: np.ndarray,
    roi_h: int,
    roi_w: int,
    rider_bbox: BBox,
    ox1: float,
    oy1: float,
) -> tuple[float, Optional[tuple[np.ndarray, float]]]:
    """Cue B: locate dark digit clusters on locally bright patches (light/white jerseys)."""
    if roi_h < 20 or roi_w < 20:
        return -1.0, None

    block = max(11, min(25, (min(roi_h, roi_w) // 3) | 1))
    ink = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=block,
        C=14,
    )
    bright_neutral = ((v_ch >= 115) & (s_ch <= 110)).astype(np.uint8) * 255
    bright_zone = cv2.dilate(bright_neutral, _KERNEL_DILATE_5, iterations=1)
    masked_ink = cv2.bitwise_and(ink, bright_zone)
    masked_ink = cv2.morphologyEx(masked_ink, cv2.MORPH_OPEN, _KERNEL_OPEN_TINY)

    merge_w = max(7, min(19, roi_w // 12))
    k_merge = cv2.getStructuringElement(cv2.MORPH_RECT, (merge_w, 3))
    merged = cv2.dilate(masked_ink, k_merge, iterations=1)

    contours, _ = cv2.findContours(merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    roi_area = float(roi_h * roi_w)
    rider_h = max(1.0, rider_bbox.height)

    best_score = -1.0
    best_cand: Optional[tuple[np.ndarray, float]] = None

    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < 40.0 or (area / max(roi_area, 1.0)) > 0.45:
            continue

        rect = cv2.minAreaRect(cnt)
        cx, cy, bw, bh, angle_deg, pts = _normalize_oriented_rect(rect)
        if bw < 10.0 or bh < 8.0:
            continue
        aspect = bw / max(bh, 1e-6)
        if aspect < 0.50 or aspect > 3.20:
            continue

        # Expand cluster to include surrounding white bib margin and verify bright background + ink contrast.
        exp_pts = np.asarray(_expand_oriented_quad(pts, 0.22, 0.28, angle_deg), dtype=np.float32)
        ex1 = max(0, int(math.floor(float(np.min(exp_pts[:, 0])))))
        ey1 = max(0, int(math.floor(float(np.min(exp_pts[:, 1])))))
        ex2 = min(roi_w, int(math.ceil(float(np.max(exp_pts[:, 0])))))
        ey2 = min(roi_h, int(math.ceil(float(np.max(exp_pts[:, 1])))))
        if (ex2 - ex1) < 12 or (ey2 - ey1) < 10:
            continue

        patch_gray = gray[ey1:ey2, ex1:ex2]
        patch_v = v_ch[ey1:ey2, ex1:ex2]
        patch_s = s_ch[ey1:ey2, ex1:ex2]
        p75_v = float(np.percentile(patch_v, 75))
        median_s = float(np.median(patch_s))
        contrast_std = float(np.std(patch_gray))
        if p75_v < 125.0 or median_s > 100.0 or contrast_std < 22.0:
            continue

        patch_ink = masked_ink[ey1:ey2, ex1:ex2]
        ink_density = float(np.mean(patch_ink > 0))
        if ink_density < 0.04 or ink_density > 0.55:
            continue

        cy_rel = (oy1 + cy - rider_bbox.y1) / rider_h
        if cy_rel < 0.10 or cy_rel > 0.60:
            continue

        aspect_score = 1.0 - min(1.0, abs(aspect - 1.45) / 1.75)
        contrast_score = min(1.0, contrast_std / 60.0)
        ink_score = 1.0 - min(1.0, abs(ink_density - 0.18) / 0.28)
        bright_score = min(1.0, (p75_v - 110.0) / 120.0)
        score = 0.32 * contrast_score + 0.26 * ink_score + 0.22 * aspect_score + 0.20 * bright_score
        if score > best_score:
            best_score = score
            best_cand = (exp_pts, angle_deg)

    return best_score, best_cand


def localize_bib_in_torso(
    frame_bgr: np.ndarray,
    rider_bbox: BBox,
    bib_side: BibSide = "auto",
    velocity_x: float = 0.0,
) -> BibLocalizationResult:
    """Locate a race bib inside a rider's torso using multi-cue oriented-quad CV.

    Combines:
    - Cue A: Multi-level adaptive HSV white-quad detection using ``cv2.minAreaRect``
      so 15°–35° tilted bibs are not rejected.
    - Cue B: Adaptive dark-ink cluster fallback on bright patches for white/light jerseys.
    """
    img_h, img_w = frame_bgr.shape[:2]
    search_bbox = compute_torso_search_roi(rider_bbox, img_w, img_h, bib_side=bib_side)
    roi_crop = search_bbox.crop_from(frame_bgr)
    if roi_crop.size == 0 or roi_crop.shape[0] < 8 or roi_crop.shape[1] < 8:
        return BibLocalizationResult(bib_bbox=search_bbox, search_bbox=search_bbox, localized=False, source="none")

    if roi_crop.ndim == 2:
        roi_bgr = cv2.cvtColor(roi_crop, cv2.COLOR_GRAY2BGR)
    elif roi_crop.shape[2] == 4:
        roi_bgr = cv2.cvtColor(roi_crop, cv2.COLOR_BGRA2BGR)
    else:
        roi_bgr = roi_crop

    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    s_ch = hsv[:, :, 1]
    v_ch = hsv[:, :, 2]

    p70_v = float(np.percentile(v_ch, 70))
    p80_v = float(np.percentile(v_ch, 80))
    v_thresholds: list[int] = [125]
    for raw_t in (p70_v + 10.0, p80_v + 15.0):
        thr = int(np.clip(raw_t, 110.0, 225.0))
        if thr not in v_thresholds:
            v_thresholds.append(thr)

    roi_h, roi_w = roi_bgr.shape[:2]
    roi_area = float(roi_h * roi_w)
    ox1 = float(int(np.floor(search_bbox.x1)))
    oy1 = float(int(np.floor(search_bbox.y1)))
    clamped_rider = rider_bbox.clamp(img_w, img_h)

    best_score = -1.0
    best_pts: Optional[np.ndarray] = None
    best_angle = 0.0
    best_pad = (0.12, 0.12)
    low_sat_mask = s_ch <= 95

    for v_thr in v_thresholds:
        binary = (low_sat_mask & (v_ch >= v_thr)).astype(np.uint8) * 255
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, _KERNEL_CLOSE)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, _KERNEL_OPEN)
        score, cand = _score_oriented_white_quads(
            binary,
            gray,
            roi_area,
            roi_h,
            roi_w,
            clamped_rider,
            ox1,
            oy1,
            bib_side,
            velocity_x,
        )
        if cand is not None and score > best_score:
            best_score = score
            best_pts, best_angle, _ = cand
            best_pad = (0.12, 0.12)

    # Cue B fallback for white/light jerseys or shadowed quads where Cue A missed or scored weakly.
    if best_pts is None or best_score < 0.55:
        fb_score, fb_cand = _score_ink_cluster_fallback(
            gray,
            s_ch,
            v_ch,
            roi_h,
            roi_w,
            clamped_rider,
            ox1,
            oy1,
        )
        if fb_cand is not None and (best_pts is None or fb_score > best_score + 0.05):
            best_score = fb_score
            best_pts, best_angle = fb_cand
            best_pad = (0.04, 0.04)

    if best_pts is None:
        return BibLocalizationResult(bib_bbox=search_bbox, search_bbox=search_bbox, localized=False, source="none")

    padded_roi_quad = _expand_oriented_quad(best_pts, best_pad[0], best_pad[1], best_angle)
    frame_quad = tuple(
        (max(0.0, min(float(img_w), ox1 + px)), max(0.0, min(float(img_h), oy1 + py)))
        for px, py in padded_roi_quad
    )
    xs = [p[0] for p in frame_quad]
    ys = [p[1] for p in frame_quad]
    tight_bbox = BBox(x1=min(xs), y1=min(ys), x2=max(xs), y2=max(ys)).clamp(img_w, img_h)

    if tight_bbox.width < 8.0 or tight_bbox.height < 8.0:
        return BibLocalizationResult(bib_bbox=search_bbox, search_bbox=search_bbox, localized=False, source="none")

    return BibLocalizationResult(
        bib_bbox=tight_bbox,
        search_bbox=search_bbox,
        localized=True,
        source="cv",
        score=float(max(0.0, min(1.0, best_score))),
        angle_deg=float(best_angle),
        quad=frame_quad,
    )


def extract_lower_back_bib_roi(
    frame_bgr: np.ndarray,
    rider_bbox: BBox,
    bib_side: BibSide = "auto",
) -> tuple[BBox, bool]:
    """Backward-compatible wrapper returning ``(bib_bbox, bib_localized)``."""
    res = localize_bib_in_torso(frame_bgr, rider_bbox, bib_side=bib_side)
    return res.bib_bbox, res.localized


def extract_and_deskew_bib_crop(
    frame_bgr: np.ndarray,
    bib_bbox: BBox,
    *,
    quad: Optional[tuple[tuple[float, float], ...]] = None,
    angle_deg: float = 0.0,
    min_deskew_deg: float = 4.0,
    max_deskew_deg: float = 45.0,
) -> np.ndarray:
    """Extract a bib crop and rotate it upright when ``min_deskew_deg <= |angle_deg| <= max_deskew_deg``."""
    if frame_bgr is None or frame_bgr.size == 0:
        return np.empty((0, 0, 3), dtype=np.uint8) if frame_bgr is None else frame_bgr.copy()

    abs_ang = abs(float(angle_deg))
    if abs_ang < min_deskew_deg or abs_ang > max_deskew_deg:
        return bib_bbox.crop_from(frame_bgr)

    img_h, img_w = frame_bgr.shape[:2]
    cx, cy = bib_bbox.center
    if quad is not None and len(quad) == 4:
        tl, tr, br, bl = quad
        target_w = 0.5 * (
            math.hypot(tr[0] - tl[0], tr[1] - tl[1]) + math.hypot(br[0] - bl[0], br[1] - bl[1])
        )
        target_h = 0.5 * (
            math.hypot(bl[0] - tl[0], bl[1] - tl[1]) + math.hypot(br[0] - tr[0], br[1] - tr[1])
        )
        cx = sum(p[0] for p in quad) * 0.25
        cy = sum(p[1] for p in quad) * 0.25
    else:
        target_w = bib_bbox.width
        target_h = bib_bbox.height

    if target_w < 6.0 or target_h < 6.0:
        return bib_bbox.crop_from(frame_bgr)

    ctx_half_w = max(bib_bbox.width, target_w) * 0.80
    ctx_half_h = max(bib_bbox.height, target_h) * 0.80
    px1 = max(0, int(math.floor(cx - ctx_half_w)))
    py1 = max(0, int(math.floor(cy - ctx_half_h)))
    px2 = min(img_w, int(math.ceil(cx + ctx_half_w)))
    py2 = min(img_h, int(math.ceil(cy + ctx_half_h)))
    patch = frame_bgr[py1:py2, px1:px2]
    if patch.size == 0 or patch.shape[0] < 6 or patch.shape[1] < 6:
        return bib_bbox.crop_from(frame_bgr)

    ph, pw = patch.shape[:2]
    local_cx = float(cx - px1)
    local_cy = float(cy - py1)
    rot_mat = cv2.getRotationMatrix2D((local_cx, local_cy), float(angle_deg), 1.0)
    rotated = cv2.warpAffine(
        patch,
        rot_mat,
        (pw, ph),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )

    out_w = max(4, int(round(target_w)))
    out_h = max(4, int(round(target_h)))
    cx1 = max(0, int(round(local_cx - out_w * 0.5)))
    cy1 = max(0, int(round(local_cy - out_h * 0.5)))
    cx2 = min(pw, cx1 + out_w)
    cy2 = min(ph, cy1 + out_h)
    if cx2 <= cx1 or cy2 <= cy1:
        return bib_bbox.crop_from(frame_bgr)
    return rotated[cy1:cy2, cx1:cx2]


def compute_laplacian_sharpness(crop_bgr: np.ndarray, canonical_width: int = 96) -> float:
    """Compute Laplacian variance after resizing grayscale crop to canonical_width."""
    if crop_bgr is None or crop_bgr.size == 0:
        return 0.0

    if crop_bgr.ndim == 2:
        gray = crop_bgr
    elif crop_bgr.shape[2] == 4:
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGRA2GRAY)
    else:
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)

    h, w = gray.shape[:2]
    if h < 2 or w < 2:
        return 0.0

    if canonical_width > 0 and w != canonical_width:
        target_h = max(2, int(round(h * (float(canonical_width) / float(w)))))
        interp = cv2.INTER_AREA if w > canonical_width else cv2.INTER_LINEAR
        gray = cv2.resize(gray, (int(canonical_width), target_h), interpolation=interp)

    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


class SharpnessGate:
    """Per-track rate limiter and sharpness filter gating OCR invocations."""

    def __init__(
        self,
        target_ocr_hz: float = 12.0,
        min_sharpness: float = 20.0,
        min_crop_height: int = 16,
        min_crop_width: int = 18,
        peak_override_ratio: float = 1.25,
    ) -> None:
        self.target_ocr_hz = float(target_ocr_hz)
        self.min_sharpness = float(min_sharpness)
        self.min_crop_height = int(min_crop_height)
        self.min_crop_width = int(min_crop_width)
        self.peak_override_ratio = float(peak_override_ratio)
        self._state: dict[int, tuple[float, float]] = {}  # track_id -> (last_ts_s, best_sharpness)

    def should_run_ocr(
        self,
        track_id: int,
        crop_bgr: np.ndarray,
        timestamp_s: float,
    ) -> tuple[bool, float, str]:
        """Decide whether to run OCR for ``track_id`` on ``crop_bgr``."""
        if crop_bgr is None or crop_bgr.size == 0:
            return False, 0.0, "empty_crop"

        h, w = crop_bgr.shape[:2]
        if h < self.min_crop_height or w < self.min_crop_width:
            return False, 0.0, "crop_too_small"

        sharpness = compute_laplacian_sharpness(crop_bgr)
        if sharpness < self.min_sharpness:
            return False, sharpness, "below_min_sharpness"

        prev = self._state.get(track_id)
        if prev is None:
            self._state[track_id] = (float(timestamp_s), sharpness)
            return True, sharpness, "first_sample"

        last_ts, best_sharpness = prev
        min_dt = (1.0 / self.target_ocr_hz) if self.target_ocr_hz > 0.0 else 0.0
        elapsed = float(timestamp_s) - last_ts

        if elapsed >= min_dt - 1e-6:
            self._state[track_id] = (float(timestamp_s), max(best_sharpness, sharpness))
            return True, sharpness, "rate_ok"

        if sharpness >= best_sharpness * self.peak_override_ratio:
            self._state[track_id] = (float(timestamp_s), sharpness)
            return True, sharpness, "peak_override"

        return False, sharpness, "rate_limited"

    def reset(self) -> None:
        self._state.clear()


def preprocess_bib_crop(
    crop_bgr: np.ndarray,
    config: Optional[PreprocessConfig] = None,
) -> np.ndarray:
    """Enhance a bib crop for OCR: upscale, LAB CLAHE, unsharp mask, letterbox."""
    cfg = config if config is not None else PreprocessConfig()
    if crop_bgr is None or crop_bgr.size == 0:
        return np.empty((0, 0, 3), dtype=np.uint8) if crop_bgr is None else crop_bgr.copy()

    if crop_bgr.ndim == 2:
        img = cv2.cvtColor(crop_bgr, cv2.COLOR_GRAY2BGR)
    elif crop_bgr.shape[2] == 4:
        img = cv2.cvtColor(crop_bgr, cv2.COLOR_BGRA2BGR)
    else:
        img = crop_bgr.copy()

    h, w = img.shape[:2]
    if cfg.upscale_min_height > 0 and h < cfg.upscale_min_height and h > 0:
        scale = float(cfg.upscale_min_height) / float(h)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(cfg.upscale_min_height))
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

    if cfg.enable_clahe:
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=float(cfg.clahe_clip), tileGridSize=(8, 8))
        l_enh = clahe.apply(l_ch)
        img = cv2.cvtColor(cv2.merge((l_enh, a_ch, b_ch)), cv2.COLOR_LAB2BGR)

    if cfg.enable_sharpen:
        blurred = cv2.GaussianBlur(img, (0, 0), sigmaX=1.0)
        img = cv2.addWeighted(img, 1.35, blurred, -0.35, 0)

    if cfg.enable_letterbox:
        border = int(np.clip(cfg.border_value, 0, 255))
        img, _, _ = letterbox_image(
            img,
            target_size=cfg.target_size,
            color=(border, border, border),
        )

    return img


def compute_frame_plate_search_roi(
    bicycle_bbox: BBox,
    rider_bbox: Optional[BBox],
    img_w: int,
    img_h: int,
) -> BBox:
    """Compute the under-saddle / top-tube search ROI for FFC/UCI bike frame plates."""
    clamped_bike = bicycle_bbox.clamp(img_w, img_h)
    bw = clamped_bike.width
    bh = clamped_bike.height
    x1 = clamped_bike.x1 + 0.15 * bw
    x2 = clamped_bike.x1 + 0.85 * bw
    y1 = clamped_bike.y1
    y2 = clamped_bike.y1 + 0.55 * bh
    if rider_bbox is not None:
        # Extend slightly upward toward the saddle post if rider box overlaps above bike top.
        y1 = min(y1, max(0.0, rider_bbox.y1 + 0.55 * rider_bbox.height))
    return BBox(x1=x1, y1=y1, x2=x2, y2=y2).clamp(img_w, img_h)


def localize_frame_plate(
    frame_bgr: np.ndarray,
    bicycle_bbox: BBox,
    rider_bbox: Optional[BBox] = None,
) -> BibLocalizationResult:
    """Locate an under-saddle/top-tube race frame plate inside ``bicycle_bbox``."""
    img_h, img_w = frame_bgr.shape[:2]
    search_bbox = compute_frame_plate_search_roi(bicycle_bbox, rider_bbox, img_w, img_h)
    roi_crop = search_bbox.crop_from(frame_bgr)
    if roi_crop.size == 0 or roi_crop.shape[0] < 10 or roi_crop.shape[1] < 10:
        return BibLocalizationResult(
            bib_bbox=search_bbox,
            search_bbox=search_bbox,
            localized=False,
            source="none",
        )

    if roi_crop.ndim == 2:
        roi_bgr = cv2.cvtColor(roi_crop, cv2.COLOR_GRAY2BGR)
    elif roi_crop.shape[2] == 4:
        roi_bgr = cv2.cvtColor(roi_crop, cv2.COLOR_BGRA2BGR)
    else:
        roi_bgr = roi_crop

    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
    s_ch = hsv[:, :, 1]
    v_ch = hsv[:, :, 2]

    roi_h, roi_w = roi_bgr.shape[:2]
    roi_area = float(roi_h * roi_w)
    ox1 = float(int(np.floor(search_bbox.x1)))
    oy1 = float(int(np.floor(search_bbox.y1)))
    ref_box = rider_bbox.clamp(img_w, img_h) if rider_bbox is not None else bicycle_bbox.clamp(img_w, img_h)

    best_score = -1.0
    best_pts: Optional[np.ndarray] = None
    best_angle = 0.0
    low_sat = s_ch <= 105
    for v_thr in (120, 155):
        binary = (low_sat & (v_ch >= v_thr)).astype(np.uint8) * 255
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, _KERNEL_CLOSE)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, _KERNEL_OPEN)
        score, cand = _score_oriented_white_quads(
            binary,
            gray,
            roi_area,
            roi_h,
            roi_w,
            ref_box,
            ox1,
            oy1,
            "auto",
            0.0,
        )
        if cand is not None and score > best_score:
            best_score = score
            best_pts, best_angle, _ = cand

    if best_pts is None:
        return BibLocalizationResult(
            bib_bbox=search_bbox,
            search_bbox=search_bbox,
            localized=False,
            source="none",
        )

    padded_roi_quad = _expand_oriented_quad(best_pts, 0.12, 0.12, best_angle)
    frame_quad = tuple(
        (max(0.0, min(float(img_w), ox1 + px)), max(0.0, min(float(img_h), oy1 + py)))
        for px, py in padded_roi_quad
    )
    xs = [p[0] for p in frame_quad]
    ys = [p[1] for p in frame_quad]
    tight_bbox = BBox(x1=min(xs), y1=min(ys), x2=max(xs), y2=max(ys)).clamp(img_w, img_h)
    if tight_bbox.width < 8.0 or tight_bbox.height < 8.0:
        return BibLocalizationResult(
            bib_bbox=search_bbox,
            search_bbox=search_bbox,
            localized=False,
            source="none",
        )

    return BibLocalizationResult(
        bib_bbox=tight_bbox,
        search_bbox=search_bbox,
        localized=True,
        source="plate",
        score=float(max(0.0, min(1.0, best_score))),
        angle_deg=float(best_angle),
        quad=frame_quad,
    )


def generate_refinement_variants(
    raw_crop_bgr: np.ndarray,
    base_config: Optional[PreprocessConfig] = None,
) -> list[np.ndarray]:
    """Generate targeted Pass-2 OCR crop variants (high-contrast wide + mild +/-8 deg deskew)."""
    if raw_crop_bgr is None or raw_crop_bgr.size == 0:
        return []
    cfg = base_config if base_config is not None else PreprocessConfig()
    variants: list[np.ndarray] = []

    # Variant 1: stronger CLAHE + wider target aspect for dense 3-4 digit bibs.
    high_contrast_cfg = PreprocessConfig(
        enable_letterbox=cfg.enable_letterbox,
        target_size=(max(160, cfg.target_size[0]), max(64, cfg.target_size[1])),
        border_value=cfg.border_value,
        enable_clahe=True,
        clahe_clip=max(3.5, cfg.clahe_clip),
        enable_sharpen=True,
        upscale_min_height=max(40, cfg.upscale_min_height),
    )
    variants.append(preprocess_bib_crop(raw_crop_bgr, high_contrast_cfg))

    # Variants 2 & 3: +/- 8 degree rotation sweep for slightly tilted lower-back/hip bibs.
    h, w = raw_crop_bgr.shape[:2]
    if h >= 8 and w >= 8:
        center = (w * 0.5, h * 0.5)
        for angle in (-8.0, 8.0):
            rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
            rotated = cv2.warpAffine(
                raw_crop_bgr,
                rot_mat,
                (w, h),
                flags=cv2.INTER_CUBIC,
                borderMode=cv2.BORDER_REPLICATE,
            )
            variants.append(preprocess_bib_crop(rotated, cfg))

    return variants
