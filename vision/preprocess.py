"""Image preprocessing, letterboxing, lower-back bib ROI extraction, and sharpness gating."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from vision.types import BBox, BibSide

_ROI_FRACTIONS: dict[str, tuple[float, float, float, float]] = {
    "auto": (0.10, 0.28, 0.90, 0.74),
    "left": (0.04, 0.30, 0.58, 0.74),
    "center": (0.22, 0.30, 0.78, 0.74),
    "right": (0.42, 0.30, 0.96, 0.74),
}

_KERNEL_CLOSE = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
_KERNEL_OPEN = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))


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


def _score_bib_contours(
    mask: np.ndarray,
    gray: np.ndarray,
    roi_area: float,
) -> tuple[float, Optional[tuple[int, int, int, int]]]:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best_score = -1.0
    best_rect: Optional[tuple[int, int, int, int]] = None

    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if roi_area <= 0.0:
            continue
        area_ratio = area / roi_area
        if area_ratio < 0.03 or area_ratio > 0.70:
            continue

        x, y, w, h = cv2.boundingRect(cnt)
        if w < 6 or h < 6:
            continue

        aspect = float(w) / float(h)
        if aspect < 0.70 or aspect > 2.60:
            continue

        rect_area = float(w * h)
        rectangularity = area / max(rect_area, 1e-6)
        if rectangularity < 0.50:
            continue

        patch = gray[y : y + h, x : x + w]
        if patch.size == 0:
            continue

        contrast_std = float(np.std(patch))
        mean_val = float(np.mean(patch))
        dark_frac = float(np.mean(patch < (mean_val - 28.0)))

        # Favor bright white quads that contain crisp dark digits (contrast + rectangularity).
        aspect_score = 1.0 - min(1.0, abs(aspect - 1.35) / 1.35)
        contrast_score = min(1.0, contrast_std / 55.0)
        ink_bonus = min(0.35, dark_frac * 1.4)
        score = (
            0.35 * rectangularity
            + 0.30 * contrast_score
            + 0.20 * aspect_score
            + 0.15 * min(1.0, area_ratio / 0.35)
            + ink_bonus
        )

        if score > best_score:
            best_score = score
            best_rect = (x, y, w, h)

    return best_score, best_rect


def extract_lower_back_bib_roi(
    frame_bgr: np.ndarray,
    rider_bbox: BBox,
    bib_side: BibSide = "auto",
) -> tuple[BBox, bool]:
    """Extract the lower-back bib region and optionally tighten to a white quad.

    Returns ``(bib_bbox, bib_localized)`` in frame pixel coordinates.
    """
    if bib_side not in _ROI_FRACTIONS:
        raise ValueError(
            f"Unsupported bib_side={bib_side!r}; expected one of {tuple(_ROI_FRACTIONS)}"
        )

    img_h, img_w = frame_bgr.shape[:2]
    clamped_rider = rider_bbox.clamp(img_w, img_h)
    rw = clamped_rider.width
    rh = clamped_rider.height

    fx1, fy1, fx2, fy2 = _ROI_FRACTIONS[bib_side]
    roi_bbox = BBox(
        x1=clamped_rider.x1 + rw * fx1,
        y1=clamped_rider.y1 + rh * fy1,
        x2=clamped_rider.x1 + rw * fx2,
        y2=clamped_rider.y1 + rh * fy2,
    ).clamp(img_w, img_h)

    roi_crop = roi_bbox.crop_from(frame_bgr)
    if roi_crop.size == 0 or roi_crop.shape[0] < 8 or roi_crop.shape[1] < 8:
        return roi_bbox, False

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

    p75_v = float(np.percentile(v_ch, 75))
    adaptive_v = int(np.clip(p75_v + 15.0, 115.0, 225.0))
    v_thresholds = [135]
    if adaptive_v != 135:
        v_thresholds.append(adaptive_v)

    roi_h, roi_w = roi_bgr.shape[:2]
    roi_area = float(roi_h * roi_w)

    best_score = -1.0
    best_rect: Optional[tuple[int, int, int, int]] = None
    low_sat_mask = s_ch <= 80

    for v_thr in v_thresholds:
        binary = (low_sat_mask & (v_ch >= v_thr)).astype(np.uint8) * 255
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, _KERNEL_CLOSE)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, _KERNEL_OPEN)
        score, rect = _score_bib_contours(binary, gray, roi_area)
        if rect is not None and score > best_score:
            best_score = score
            best_rect = rect

    if best_rect is None:
        return roi_bbox, False

    bx, by, bw, bh = best_rect
    pad_x = 0.12 * float(bw)
    pad_y = 0.12 * float(bh)

    ox1 = float(int(np.floor(roi_bbox.x1)))
    oy1 = float(int(np.floor(roi_bbox.y1)))
    tight_bbox = BBox(
        x1=ox1 + bx - pad_x,
        y1=oy1 + by - pad_y,
        x2=ox1 + bx + bw + pad_x,
        y2=oy1 + by + bh + pad_y,
    ).clamp(img_w, img_h)

    if tight_bbox.width < 8 or tight_bbox.height < 8:
        return roi_bbox, False

    return tight_bbox, True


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
