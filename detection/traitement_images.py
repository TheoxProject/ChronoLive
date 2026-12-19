"""JPEG decoding, back-bib localization, sharpness scoring, rider-bike matching, and HUD drawing."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Iterable, Optional

import cv2
import numpy as np

from buffer_frames import FramePacket
from config_detection import (
    BIB_MAX_DIGITS,
    BIB_MIN_DIGITS,
    BIB_OCR_MIN_CONFIDENCE,
    BIB_ROI_PRESET,
    BIB_ROI_PRESETS,
)


@dataclass(frozen=True, slots=True)
class BibObservation:
    """Raw single-frame OCR observation (not yet stabilized)."""

    number: Optional[str]
    confidence: float
    raw_text: str = ""
    fast_path: bool = False


def rotate_frame(frame: np.ndarray, rotation_degrees: int) -> np.ndarray:
    """Rotate frame clockwise according to Android Camera2 orientation metadata."""
    if rotation_degrees == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if rotation_degrees == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    if rotation_degrees == 270:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return frame


def decode_frame(packet: FramePacket) -> Optional[np.ndarray]:
    """Decode and orient a JPEG FramePacket to BGR, returning None on invalid JPEG."""
    jpeg_array = np.frombuffer(packet.jpeg_bytes, dtype=np.uint8)
    frame = cv2.imdecode(jpeg_array, cv2.IMREAD_COLOR)
    if frame is None:
        return None
    return rotate_frame(frame, packet.rotation_degrees)


def extract_bib_roi_with_box(
    frame: np.ndarray,
    bbox: tuple[float, float, float, float] | list[float],
    preset: str = BIB_ROI_PRESET,
) -> tuple[Optional[np.ndarray], Optional[tuple[int, int, int, int]]]:
    """Extract the lower-back/torso ROI and return ``(roi_bgr, (left, top, right, bottom))``."""
    image_height, image_width = frame.shape[:2]
    x1, y1, x2, y2 = (float(value) for value in bbox)
    width = x2 - x1
    height = y2 - y1
    if width <= 10 or height <= 20:
        return None, None

    x_min_frac, x_max_frac, y_min_frac, y_max_frac = BIB_ROI_PRESETS.get(
        preset,
        BIB_ROI_PRESETS[BIB_ROI_PRESET],
    )
    left = max(0, min(image_width - 1, int(x1 + width * x_min_frac)))
    right = max(0, min(image_width, int(x1 + width * x_max_frac)))
    top = max(0, min(image_height - 1, int(y1 + height * y_min_frac)))
    bottom = max(0, min(image_height, int(y1 + height * y_max_frac)))
    if right <= left or bottom <= top:
        return None, None

    roi = frame[top:bottom, left:right]
    if roi.size == 0:
        return None, None
    return roi, (left, top, right, bottom)


def extract_bib_roi(
    frame: np.ndarray,
    bbox: tuple[float, float, float, float] | list[float],
    preset: str = BIB_ROI_PRESET,
) -> Optional[np.ndarray]:
    """Extract the rider bib search region according to the configured posture preset."""
    roi, _box = extract_bib_roi_with_box(frame, bbox, preset=preset)
    return roi


def compute_sharpness_score(crop_bgr: Optional[np.ndarray]) -> float:
    """Compute a fast Laplacian-variance sharpness metric for motion-blur gating."""
    if crop_bgr is None or crop_bgr.size == 0:
        return 0.0
    height, width = crop_bgr.shape[:2]
    if height < 8 or width < 8:
        return 0.0

    sample = crop_bgr
    if width > 320:
        scale = 320.0 / float(width)
        sample = cv2.resize(
            crop_bgr,
            (320, max(8, int(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    gray = cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def locate_bib_plate(
    back_roi_bgr: np.ndarray,
) -> tuple[Optional[np.ndarray], Optional[tuple[int, int, int, int]]]:
    """Locate a high-contrast light/white rectangular bib plate on a cyclist's back.

    Returns ``(plate_crop, (x1, y1, x2, y2))`` relative to ``back_roi_bgr``, or
    ``(None, None)`` when no distinct bib patch is found (e.g. uniform background).
    """
    if back_roi_bgr is None or back_roi_bgr.size == 0:
        return None, None
    roi_h, roi_w = back_roi_bgr.shape[:2]
    if roi_h < 20 or roi_w < 20:
        return None, None

    hsv = cv2.cvtColor(back_roi_bgr, cv2.COLOR_BGR2HSV)
    # Light/white bib paper: low saturation, high brightness.
    light_mask = cv2.inRange(
        hsv,
        np.array([0, 0, 150], dtype=np.uint8),
        np.array([180, 75, 255], dtype=np.uint8),
    )

    roi_area = float(roi_h * roi_w)
    white_ratio = float(cv2.countNonZero(light_mask)) / roi_area
    # If almost nothing or almost everything is bright, skip localization and use full ROI.
    if white_ratio < 0.03 or white_ratio > 0.85:
        return None, None

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    cleaned = cv2.morphologyEx(light_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None, None

    best_score = -1.0
    best_box: Optional[tuple[int, int, int, int]] = None
    roi_cx = roi_w * 0.5
    roi_cy = roi_h * 0.55

    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = float(w * h)
        area_ratio = area / roi_area
        if area_ratio < 0.04 or area_ratio > 0.85:
            continue
        aspect = float(w) / max(1.0, float(h))
        if aspect < 0.55 or aspect > 3.2:
            continue
        rectangularity = cv2.contourArea(contour) / max(1.0, area)
        if rectangularity < 0.45:
            continue

        cx = x + w * 0.5
        cy = y + h * 0.5
        dist_norm = ((cx - roi_cx) / max(1.0, roi_w)) ** 2 + (
            (cy - roi_cy) / max(1.0, roi_h)
        ) ** 2
        score = area_ratio * rectangularity - 0.35 * dist_norm
        if score > best_score:
            best_score = score
            pad_x = max(4, int(w * 0.08))
            pad_y = max(4, int(h * 0.08))
            bx1 = max(0, x - pad_x)
            by1 = max(0, y - pad_y)
            bx2 = min(roi_w, x + w + pad_x)
            by2 = min(roi_h, y + h + pad_y)
            best_box = (bx1, by1, bx2, by2)

    if best_box is None:
        return None, None

    bx1, by1, bx2, by2 = best_box
    crop = back_roi_bgr[by1:by2, bx1:bx2]
    if crop.size == 0 or crop.shape[0] < 12 or crop.shape[1] < 12:
        return None, None
    return crop, best_box


def _enlarge_for_ocr(roi: np.ndarray, *, max_upscale_width: int = 96) -> np.ndarray:
    """Gently upscale only ultra-tiny crops for legacy RGB OCR readers."""
    height, width = roi.shape[:2]
    if height < 1 or width < 1:
        return roi
    if width >= max_upscale_width or height >= 48:
        return roi
    scale = min(2.5, 128.0 / float(width))
    new_w = max(width, int(round(width * scale)))
    new_h = max(height, int(round(height * scale)))
    return cv2.resize(
        roi,
        (new_w, new_h),
        interpolation=cv2.INTER_LINEAR,
    )


def _enhance_contrast_for_ocr(roi_bgr: np.ndarray) -> np.ndarray:
    """Apply gentle CLAHE luminance enhancement for backlit or shadowed jerseys."""
    lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    enhanced_l = clahe.apply(l_channel)
    merged = cv2.merge((enhanced_l, a_channel, b_channel))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def _parse_ocr_results(
    results: object,
    *,
    min_confidence: float,
    min_digits: int,
    max_digits: int,
) -> BibObservation:
    """Parse OCR engine detections into a single best numeric BibObservation."""
    candidates: list[tuple[str, float, str, float]] = []
    for item in results or []:
        if not isinstance(item, (tuple, list)) or len(item) != 3:
            continue
        try:
            confidence = float(item[2])
        except (TypeError, ValueError):
            continue
        if not isfinite(confidence) or confidence < min_confidence:
            continue

        raw_text = str(item[1]).strip()
        digits = "".join(character for character in raw_text if character.isdigit())
        if not digits or len(digits) > max_digits:
            continue

        box_left = 0.0
        try:
            points = np.asarray(item[0], dtype=np.float32).reshape(-1, 2)
            if len(points) >= 4:
                box_left = float(points[:, 0].min())
        except (TypeError, ValueError):
            pass
        candidates.append((digits, confidence, raw_text, box_left))

    if not candidates:
        return BibObservation(None, 0.0, "")

    multi_digit = [candidate for candidate in candidates if len(candidate[0]) >= 2]
    if multi_digit:
        number, confidence, raw_text, _ = max(
            multi_digit,
            key=lambda candidate: candidate[1],
        )
        if min_digits <= len(number) <= max_digits:
            return BibObservation(number, confidence, raw_text)

    single_digits = [candidate for candidate in candidates if len(candidate[0]) == 1]
    if len(single_digits) >= 2:
        single_digits.sort(key=lambda candidate: candidate[3])
        combined = "".join(candidate[0] for candidate in single_digits)
        combined_confidence = sum(candidate[1] for candidate in single_digits) / len(
            single_digits
        )
        if min_digits <= len(combined) <= max_digits and combined_confidence >= min_confidence:
            raw_text = "".join(candidate[2] for candidate in single_digits)
            return BibObservation(combined, combined_confidence, raw_text)

    number, confidence, raw_text, _ = max(
        candidates,
        key=lambda candidate: candidate[1],
    )
    if min_digits <= len(number) <= max_digits:
        return BibObservation(number, confidence, raw_text)
    return BibObservation(None, 0.0, "")


def _run_ocr_on_crop(
    crop_bgr: np.ndarray,
    ocr_reader: object,
    *,
    min_confidence: float,
    min_digits: int,
    max_digits: int,
    enhance_contrast: bool = False,
) -> BibObservation:
    """Run digit-only OCR on a single BGR crop without wasteful resizing."""
    prepared = _enhance_contrast_for_ocr(crop_bgr) if enhance_contrast else crop_bgr
    expects_bgr = bool(getattr(ocr_reader, "expects_bgr", False))
    if expects_bgr:
        # RapidOCR handles its own internal resize and accepts native BGR directly.
        ocr_input = prepared
    else:
        enlarged = _enlarge_for_ocr(prepared)
        ocr_input = cv2.cvtColor(enlarged, cv2.COLOR_BGR2RGB)
    results = ocr_reader.readtext(
        ocr_input,
        detail=1,
        paragraph=False,
        allowlist="0123456789",
        decoder="greedy",
        batch_size=1,
        workers=0,
        text_threshold=0.5,
        low_text=0.3,
        link_threshold=0.3,
        min_size=10,
        mag_ratio=1.0,
    )
    return _parse_ocr_results(
        results,
        min_confidence=min_confidence,
        min_digits=min_digits,
        max_digits=max_digits,
    )


def read_bib_from_crop(
    roi_bgr: Optional[np.ndarray],
    ocr_reader: object,
    min_confidence: float = BIB_OCR_MIN_CONFIDENCE,
    min_digits: int = BIB_MIN_DIGITS,
    max_digits: int = BIB_MAX_DIGITS,
    *,
    use_plate_locator: bool = True,
) -> BibObservation:
    """Run Rec-only fast path on localized plate, then at most one Det+Rec pass."""
    if roi_bgr is None or roi_bgr.shape[0] * roi_bgr.shape[1] < 100:
        return BibObservation(None, 0.0, "")

    plate_crop: Optional[np.ndarray] = None
    if use_plate_locator:
        plate_crop, _plate_box = locate_bib_plate(roi_bgr)

    # Fast path: skip text detection entirely when a distinct white bib plate was found.
    supports_rec_only = bool(getattr(ocr_reader, "supports_rec_only", False))
    read_rec_only = getattr(ocr_reader, "read_rec_only", None)
    if plate_crop is not None and supports_rec_only and callable(read_rec_only):
        rec_results = read_rec_only(plate_crop)
        rec_obs = _parse_ocr_results(
            rec_results,
            min_confidence=min_confidence,
            min_digits=min_digits,
            max_digits=max_digits,
        )
        if rec_obs.number is not None:
            return BibObservation(
                rec_obs.number,
                rec_obs.confidence,
                rec_obs.raw_text,
                fast_path=True,
            )

    # Single Det+Rec fallback (no 2nd full-ROI pass and no 3rd CLAHE retry).
    target_crop = plate_crop if plate_crop is not None else roi_bgr
    return _run_ocr_on_crop(
        target_crop,
        ocr_reader,
        min_confidence=min_confidence,
        min_digits=min_digits,
        max_digits=max_digits,
        enhance_contrast=False,
    )


def read_bib_number(
    frame: np.ndarray,
    bbox: tuple[float, float, float, float] | list[float],
    ocr_reader: object,
    min_confidence: float = BIB_OCR_MIN_CONFIDENCE,
    min_digits: int = BIB_MIN_DIGITS,
    max_digits: int = BIB_MAX_DIGITS,
    *,
    preset: str = BIB_ROI_PRESET,
    use_plate_locator: bool = True,
) -> BibObservation:
    """Extract the back/torso ROI from ``frame`` and read the bib digits."""
    roi = extract_bib_roi(frame, bbox, preset=preset)
    return read_bib_from_crop(
        roi,
        ocr_reader,
        min_confidence=min_confidence,
        min_digits=min_digits,
        max_digits=max_digits,
        use_plate_locator=use_plate_locator,
    )


def associate_riders_and_bicycles(
    persons: list[dict[str, object]],
    bicycles: list[dict[str, object]],
) -> list[dict[str, object]]:
    """Match detected COCO ``person`` boxes with nearby/overlapping ``bicycle`` boxes.

    Mutates and returns ``persons`` with ``bike_matched`` (bool) and ``bicycle_bbox``.
    Tuned for rear / 3/4 rear views where the bicycle frame and rear wheel sit
    overlapping or immediately below the rider's torso and legs.
    """
    if not bicycles:
        for person in persons:
            person["bike_matched"] = False
            person["bicycle_bbox"] = None
        return persons

    for person in persons:
        px1, py1, px2, py2 = (float(v) for v in person["bbox"])
        pw = max(1.0, px2 - px1)
        ph = max(1.0, py2 - py1)
        person_area = pw * ph

        best_bike_bbox: Optional[list[float]] = None
        best_score = 0.0

        for bike in bicycles:
            bx1, by1, bx2, by2 = (float(v) for v in bike["bbox"])
            bw = max(1.0, bx2 - bx1)
            bh = max(1.0, by2 - by1)

            inter_x1 = max(px1, bx1)
            inter_y1 = max(py1, by1)
            inter_x2 = min(px2, bx2)
            inter_y2 = min(py2, by2)
            inter_w = max(0.0, inter_x2 - inter_x1)
            inter_h = max(0.0, inter_y2 - inter_y1)
            inter_area = inter_w * inter_h
            union_area = person_area + bw * bh - inter_area
            iou = inter_area / max(1.0, union_area)
            person_overlap = inter_area / max(1.0, person_area)

            horiz_overlap = inter_w / max(1.0, min(pw, bw))
            bike_below_upper_torso = by1 >= (py1 + ph * 0.10) and by1 <= (py2 + ph * 0.35)
            bike_center_x = (bx1 + bx2) * 0.5
            center_aligned = (px1 - pw * 0.25) <= bike_center_x <= (px2 + pw * 0.25)

            matched = False
            score = iou + person_overlap
            if iou >= 0.05 or person_overlap >= 0.08:
                matched = True
            elif horiz_overlap >= 0.30 and bike_below_upper_torso and center_aligned:
                matched = True
                score += horiz_overlap * 0.5

            if matched and score > best_score:
                best_score = score
                best_bike_bbox = [bx1, by1, bx2, by2]

        person["bike_matched"] = best_bike_bbox is not None
        person["bicycle_bbox"] = best_bike_bbox

    return persons


def _draw_label_pill(
    image: np.ndarray,
    text: str,
    origin_x: int,
    origin_y: int,
    color: tuple[int, int, int],
) -> None:
    """Draw a legible dark pill behind annotation text."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.52
    thickness = 2
    (text_w, text_h), baseline = cv2.getTextSize(text, font, scale, thickness)
    pad_x = 6
    pad_y = 4
    box_x1 = max(0, origin_x)
    box_y2 = max(text_h + pad_y * 2, origin_y)
    box_y1 = max(0, box_y2 - text_h - pad_y * 2)
    box_x2 = min(image.shape[1], box_x1 + text_w + pad_x * 2)

    cv2.rectangle(image, (box_x1, box_y1), (box_x2, box_y2), (12, 20, 32), -1)
    cv2.rectangle(image, (box_x1, box_y1), (box_x2, box_y2), color, 1)
    cv2.putText(
        image,
        text,
        (box_x1 + pad_x, box_y2 - pad_y - baseline // 2),
        font,
        scale,
        color,
        thickness,
        cv2.LINE_AA,
    )


def draw_detections(
    frame: np.ndarray,
    detections: list[dict[str, object]],
    *,
    roi_zone: Optional[tuple[float, float, float, float]] = None,
    show_bib_roi: bool = False,
    show_bicycles: bool = True,
    bicycles: Iterable[dict[str, object]] = (),
) -> np.ndarray:
    """Annotate frame with optional ROI zone, bicycles, riders, and stabilized bib labels."""
    annotated = frame.copy()
    img_h, img_w = annotated.shape[:2]

    if roi_zone is not None:
        rx1 = max(0, min(img_w - 1, int(roi_zone[0] * img_w)))
        ry1 = max(0, min(img_h - 1, int(roi_zone[1] * img_h)))
        rx2 = max(0, min(img_w - 1, int(roi_zone[2] * img_w)))
        ry2 = max(0, min(img_h - 1, int(roi_zone[3] * img_h)))
        if rx2 > rx1 + 4 and ry2 > ry1 + 4:
            cv2.rectangle(annotated, (rx1, ry1), (rx2, ry2), (248, 189, 56), 2)
            _draw_label_pill(
                annotated,
                "ZONE DETECTION",
                rx1 + 4,
                max(24, ry1 + 22),
                (248, 189, 56),
            )

    if show_bicycles:
        for bike in bicycles:
            bx1, by1, bx2, by2 = (int(value) for value in bike["bbox"])
            cv2.rectangle(annotated, (bx1, by1), (bx2, by2), (210, 175, 45), 1)

    for detection in detections:
        x1, y1, x2, y2 = (int(value) for value in detection["bbox"])
        track_id = detection.get("track_id")
        person_confidence = float(detection.get("confidence", 0.0))
        bib_number = detection.get("bib_number")
        bib_stable = bool(detection.get("bib_stable", False))
        bib_confidence = float(detection.get("bib_confidence", 0.0))
        is_rider = bool(detection.get("is_rider", True))

        if show_bib_roi and detection.get("bib_roi_box"):
            rx1, ry1, rx2, ry2 = (int(v) for v in detection["bib_roi_box"])
            cv2.rectangle(annotated, (rx1, ry1), (rx2, ry2), (220, 120, 240), 1)

        role_tag = "COUREUR" if is_rider else "PERSONNE"
        label = role_tag
        if track_id is not None:
            label += f" #{track_id}"
        if bib_number:
            prefix = "DOSSARD" if bib_stable else "DOSSARD ?"
            label += f" · {prefix} {bib_number} ({bib_confidence:.0%})"
        elif is_rider:
            label += " · LECTURE..."
        label += f" · {person_confidence:.0%}"

        if bib_stable:
            box_color = (70, 220, 90)
        elif bib_number:
            box_color = (0, 195, 255)
        elif is_rider:
            box_color = (240, 185, 60)
        else:
            box_color = (145, 155, 170)

        cv2.rectangle(annotated, (x1, y1), (x2, y2), box_color, 2)
        _draw_label_pill(annotated, label, max(4, x1), max(24, y1 - 6), box_color)
    return annotated
