"""Décodage des JPEG, extraction du torse et lecture OCR des dossards."""

from __future__ import annotations

import re
from dataclasses import dataclass
from math import isfinite
from typing import Optional

import cv2
import numpy as np

from buffer_frames import FramePacket
from config_detection import (
    BIB_MAX_DIGITS,
    BIB_MIN_DIGITS,
    BIB_OCR_MIN_CONFIDENCE,
)


@dataclass(frozen=True, slots=True)
class BibObservation:
    """Lecture brute issue d'une image ; elle n'est pas forcément confirmée."""

    number: Optional[str]
    confidence: float
    raw_text: str = ""


def rotate_frame(frame: np.ndarray, rotation_degrees: int) -> np.ndarray:
    if rotation_degrees == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if rotation_degrees == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    if rotation_degrees == 270:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return frame


def decode_frame(packet: FramePacket) -> Optional[np.ndarray]:
    """Décode et oriente l'image en BGR. None si le JPEG est invalide."""

    jpeg_array = np.frombuffer(packet.jpeg_bytes, dtype=np.uint8)
    frame = cv2.imdecode(jpeg_array, cv2.IMREAD_COLOR)
    if frame is None:
        return None
    return rotate_frame(frame, packet.rotation_degrees)


def extract_bib_roi(
    frame: np.ndarray,
    bbox: tuple[float, float, float, float] | list[float],
) -> Optional[np.ndarray]:
    """Extrait la région approximative du torse, selon le prototype historique.

    La région est définie relativement à la boîte PERSONNE. Elle ne constitue
    pas encore une détection spécialisée du rectangle du dossard.
    """

    image_height, image_width = frame.shape[:2]
    x1, y1, x2, y2 = (float(value) for value in bbox)
    width = x2 - x1
    height = y2 - y1
    if width <= 10 or height <= 20:
        return None

    left = max(0, min(image_width - 1, int(x1 + width * 0.10)))
    right = max(0, min(image_width, int(x2 - width * 0.10)))
    top = max(0, min(image_height - 1, int(y1 + height * 0.20)))
    bottom = max(0, min(image_height, int(y1 + height * 0.75)))
    if right <= left or bottom <= top:
        return None

    roi = frame[top:bottom, left:right]
    if roi.size == 0:
        return None
    return roi


def _enlarge_for_ocr(roi: np.ndarray) -> np.ndarray:
    """Agrandit la ROI ×2, comme dans le traitement OCR historique."""

    height, width = roi.shape[:2]
    if height < 1 or width < 1:
        return roi
    return cv2.resize(
        roi,
        None,
        fx=2.0,
        fy=2.0,
        interpolation=cv2.INTER_CUBIC,
    )


def read_bib_number(
    frame: np.ndarray,
    bbox: tuple[float, float, float, float] | list[float],
    ocr_reader: object,
    min_confidence: float = BIB_OCR_MIN_CONFIDENCE,
    min_digits: int = BIB_MIN_DIGITS,
    max_digits: int = BIB_MAX_DIGITS,
) -> BibObservation:
    """Lit des chiffres dans la ROI du torse avec les paramètres EasyOCR historiques.

    Le lecteur doit être créé une seule fois au démarrage. Une absence de lecture
    est renvoyée comme number=None ; aucun numéro n'est déduit sans détection OCR.
    """

    roi = extract_bib_roi(frame, bbox)
    if roi is None or roi.shape[0] * roi.shape[1] < 100:
        return BibObservation(None, 0.0, "")

    roi = _enlarge_for_ocr(roi)
    roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
    results = ocr_reader.readtext(
        roi_rgb,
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

    # Première priorité : un candidat déjà composé de plusieurs chiffres.
    multi_digit = [candidate for candidate in candidates if len(candidate[0]) >= 2]
    if multi_digit:
        number, confidence, raw_text, _ = max(
            multi_digit,
            key=lambda candidate: candidate[1],
        )
        if min_digits <= len(number) <= max_digits:
            return BibObservation(number, confidence, raw_text)

    # EasyOCR peut découper un numéro en plusieurs boîtes à un chiffre.
    single_digits = [candidate for candidate in candidates if len(candidate[0]) == 1]
    if len(single_digits) >= 2:
        single_digits.sort(key=lambda candidate: candidate[3])
        combined = "".join(candidate[0] for candidate in single_digits)
        combined_confidence = sum(candidate[1] for candidate in single_digits) / len(single_digits)
        if min_digits <= len(combined) <= max_digits and combined_confidence >= min_confidence:
            raw_text = "".join(candidate[2] for candidate in single_digits)
            return BibObservation(combined, combined_confidence, raw_text)

    # Dernier recours : conserver le meilleur chiffre seul si aucun numéro complet
    # n'a été détecté. La stabilisation demandera plusieurs observations concordantes.
    number, confidence, raw_text, _ = max(
        candidates,
        key=lambda candidate: candidate[1],
    )
    if min_digits <= len(number) <= max_digits:
        return BibObservation(number, confidence, raw_text)
    return BibObservation(None, 0.0, "")


def draw_detections(
    frame: np.ndarray,
    detections: list[dict[str, object]],
) -> np.ndarray:
    """Dessine les boîtes PERSONNE, Track ID et numéro de dossard lu."""

    annotated = frame.copy()
    for detection in detections:
        x1, y1, x2, y2 = (int(value) for value in detection["bbox"])
        track_id = detection.get("track_id")
        person_confidence = float(detection.get("confidence", 0.0))
        bib_number = detection.get("bib_number")
        bib_stable = bool(detection.get("bib_stable", False))
        bib_confidence = float(detection.get("bib_confidence", 0.0))

        label = "PERSONNE"
        if track_id is not None:
            label += f" · Track {track_id}"
        if bib_number:
            prefix = "DOSSARD" if bib_stable else "DOSSARD ?"
            label += f" · {prefix} {bib_number}"
            label += f" ({bib_confidence:.0%})"
        else:
            label += " · DOSSARD NON LU"
        label += f" · YOLO {person_confidence:.0%}"

        # Vert = numéro stabilisé sur plusieurs images ; orange = lecture provisoire.
        box_color = (70, 220, 90) if bib_stable else (0, 200, 255)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), box_color, 2)
        text_y = max(22, y1 - 8)
        cv2.putText(
            annotated,
            label,
            (max(4, x1), text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            box_color,
            2,
            cv2.LINE_AA,
        )
    return annotated
