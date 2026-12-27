"""RF-DETR detector backend (Apache-2.0) with lazy imports and graceful fallback."""

from __future__ import annotations

import time
from typing import Any, Optional

import cv2
import numpy as np

from vision.detectors.base import BibDetectorBackend
from vision.preprocess import localize_bib_in_torso
from vision.types import (
    BBox,
    BackendStatus,
    BibSide,
    ComputeDevice,
    Detection,
    normalize_compute_device,
    select_torch_device,
)

_VARIANT_TO_CLASS: dict[str, str] = {
    "rfdetr_nano": "RFDETRNano",
    "rfdetr_small": "RFDETRSmall",
}


def _get_process_rss_mb() -> Optional[float]:
    try:
        import psutil  # noqa: PLC0415

        return float(psutil.Process().memory_info().rss) / (1024.0 * 1024.0)
    except Exception:
        return None


def _bbox_iou(a: BBox, b: BBox) -> float:
    x1 = max(a.x1, b.x1)
    y1 = max(a.y1, b.y1)
    x2 = min(a.x2, b.x2)
    y2 = min(a.y2, b.y2)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = a.area + b.area - inter
    return float(inter / union) if union > 0.0 else 0.0


class RFDETRBibDetector(BibDetectorBackend):
    """RF-DETR Nano / Small detector backend."""

    def __init__(
        self,
        variant: str = "rfdetr_nano",
        bib_side: BibSide = "auto",
        conf_thresh: float = 0.25,
        device: ComputeDevice = "auto",
    ) -> None:
        if variant not in _VARIANT_TO_CLASS:
            raise ValueError(
                f"Unsupported RF-DETR variant {variant!r}; expected one of {tuple(_VARIANT_TO_CLASS)}"
            )
        self.variant = variant
        self.name = variant
        self.bib_side: BibSide = bib_side
        self.conf_thresh = float(conf_thresh)
        self.requested_device: ComputeDevice = normalize_compute_device(device)
        self.runtime = "rfdetr-pytorch"
        self.license = "Apache-2.0"

        self._device = "cpu"
        self._model: Any = None
        self._loaded = False

    def is_available(self) -> tuple[bool, Optional[str]]:
        try:
            import rfdetr  # noqa: PLC0415
        except Exception as exc:
            return False, f"rfdetr import failed: {exc}"

        cls_name = _VARIANT_TO_CLASS[self.variant]
        if not hasattr(rfdetr, cls_name):
            return False, f"rfdetr module does not expose {cls_name}"

        return True, None

    def load(self) -> BackendStatus:
        ok, reason = self.is_available()
        if not ok:
            return BackendStatus(
                name=self.name,
                kind="detector",
                status="unavailable",
                device="cpu",
                runtime=self.runtime,
                license=self.license,
                reason=reason,
            )

        ram_before = _get_process_rss_mb()
        t0 = time.perf_counter()
        vram_peak_mb: Optional[float] = None

        try:
            import rfdetr  # noqa: PLC0415

            self._device = select_torch_device(self.requested_device)
            cls_obj = getattr(rfdetr, _VARIANT_TO_CLASS[self.variant])
            try:
                self._model = cls_obj(device=self._device)
            except TypeError:
                self._model = cls_obj()

            self._loaded = True
            cold_start_ms = (time.perf_counter() - t0) * 1000.0
            ram_after = _get_process_rss_mb()
            ram_delta = (
                max(0.0, ram_after - ram_before)
                if (ram_before is not None and ram_after is not None)
                else None
            )

            if self._device == "cuda":
                try:
                    import torch  # noqa: PLC0415

                    vram_peak_mb = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
                except Exception:
                    vram_peak_mb = None

            return BackendStatus(
                name=self.name,
                kind="detector",
                status="available",
                device=self._device,
                runtime=self.runtime,
                license=self.license,
                cold_start_ms=float(cold_start_ms),
                ram_delta_mb=ram_delta,
                vram_peak_mb=vram_peak_mb,
            )
        except Exception as exc:
            self._loaded = False
            self._model = None
            return BackendStatus(
                name=self.name,
                kind="detector",
                status="unavailable",
                device=self._device,
                runtime=self.runtime,
                license=self.license,
                reason=f"{type(exc).__name__}: {exc}",
            )

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        if not self._loaded:
            raise RuntimeError(f"Detector {self.name!r} is not loaded; call load() first.")
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        orig_h, orig_w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        sv_dets = self._model.predict(rgb, threshold=self.conf_thresh)

        xyxy = getattr(sv_dets, "xyxy", None)
        confs = getattr(sv_dets, "confidence", None)
        class_ids = getattr(sv_dets, "class_id", None)
        data = getattr(sv_dets, "data", None) or {}
        class_names_arr = data.get("class_name")

        if xyxy is None or len(xyxy) == 0:
            return []

        persons: list[tuple[BBox, float]] = []
        bicycles: list[tuple[BBox, float]] = []

        for idx in range(len(xyxy)):
            conf = float(confs[idx]) if confs is not None else 0.0
            if conf < self.conf_thresh:
                continue
            cls_id = int(class_ids[idx]) if class_ids is not None else -1
            label = ""
            if class_names_arr is not None and idx < len(class_names_arr):
                label = str(class_names_arr[idx]).strip().lower()

            is_person = label == "person" or (not label and cls_id == 1)
            is_bike = label == "bicycle" or (not label and cls_id == 2)
            if not is_person and not is_bike:
                continue

            x1, y1, x2, y2 = xyxy[idx]
            box = BBox(float(x1), float(y1), float(x2), float(y2)).clamp(orig_w, orig_h)
            if box.width < 2 or box.height < 2:
                continue
            if is_person:
                persons.append((box, conf))
            else:
                bicycles.append((box, conf))

        detections: list[Detection] = []
        for rider_box, conf in persons:
            best_bike_iou = max((_bbox_iou(rider_box, b) for b, _ in bicycles), default=0.0)
            has_bike = best_bike_iou >= 0.05
            adj_conf = min(1.0, conf + 0.05) if has_bike else conf
            loc = localize_bib_in_torso(
                frame_bgr,
                rider_box,
                bib_side=self.bib_side,
            )
            detections.append(
                Detection(
                    bbox=loc.bib_bbox,
                    confidence=float(adj_conf),
                    class_id=0,
                    class_name="person",
                    rider_bbox=rider_box,
                    bib_localized=loc.localized,
                    search_bbox=loc.search_bbox,
                    bib_quad=loc.quad,
                    bib_angle_deg=loc.angle_deg,
                    bib_loc_source=loc.source,
                    bib_loc_score=loc.score,
                    metadata={
                        "raw_confidence": float(conf),
                        "has_bicycle": has_bike,
                        "bicycle_iou": float(best_bike_iou),
                        "detector": self.name,
                    },
                )
            )
        return detections

    def close(self) -> None:
        self._model = None
        self._loaded = False
