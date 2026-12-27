"""YOLO (PyTorch / OpenVINO) detector backend with strict letterboxing."""

from __future__ import annotations

import os
import shutil
import time
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

from vision.detectors.base import BibDetectorBackend
from vision.preprocess import letterbox_image, localize_bib_in_torso, unletterbox_bbox
from vision.types import (
    BBox,
    BackendStatus,
    BibSide,
    ComputeDevice,
    Detection,
    normalize_compute_device,
    select_torch_device,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]

_VARIANT_TO_WEIGHT: dict[str, str] = {
    "yolo26n": "yolo26n.pt",
    "yolo26s": "yolo26s.pt",
    "yolo11n": "yolo11n.pt",
    "yolo26n_openvino": "yolo26n.pt",
    "yolo26s_openvino": "yolo26s.pt",
    "yolo11n_openvino": "yolo11n.pt",
}

_COCO_PERSON = 0
_COCO_BICYCLE = 1


def _resolve_default_weights_dir() -> Path:
    """Locate the first existing weights directory across ChronoLive conventions."""
    env_dir = os.getenv("CHRONOLIVE_VISION_WEIGHTS_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()

    candidates = (
        _REPO_ROOT / "detection" / "models",
        _REPO_ROOT / "vision" / "models",
        _REPO_ROOT / "weights",
        Path("weights"),
    )
    for candidate in candidates:
        if candidate.exists() and candidate.is_dir():
            if any(candidate.iterdir()):
                return candidate
    return _REPO_ROOT / "detection" / "models"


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


def _is_bicycle_associated(person: BBox, bike: BBox) -> tuple[bool, float]:
    iou = _bbox_iou(person, bike)
    if iou >= 0.05:
        return True, iou

    pcx, pcy = person.center
    bcx, bcy = bike.center
    horiz_ok = abs(pcx - bcx) <= 0.65 * max(person.width, bike.width)
    # Bicycle typically sits beneath or overlapping the rider's lower half.
    vert_ok = bike.y1 <= person.y2 + 0.35 * person.height and bcy >= pcy - 0.15 * person.height
    return (horiz_ok and vert_ok), iou


class YOLOBibDetector(BibDetectorBackend):
    """Ultralytics YOLO26 / YOLO11 detector (PyTorch or OpenVINO IR)."""

    def __init__(
        self,
        variant: str = "yolo26n",
        bib_side: BibSide = "auto",
        imgsz: int = 640,
        conf_thresh: float = 0.15,
        weights_dir: Optional[str | Path] = None,
        device: ComputeDevice = "auto",
    ) -> None:
        if variant not in _VARIANT_TO_WEIGHT:
            raise ValueError(
                f"Unsupported YOLO variant {variant!r}; expected one of {tuple(_VARIANT_TO_WEIGHT)}"
            )
        self.variant = variant
        self.name = variant
        self.bib_side: BibSide = bib_side
        self.imgsz = int(imgsz)
        self.conf_thresh = float(conf_thresh)
        self.requested_device: ComputeDevice = normalize_compute_device(device)
        self.weights_dir = (
            Path(weights_dir) if weights_dir is not None else _resolve_default_weights_dir()
        )
        self._is_openvino = variant.endswith("_openvino")
        self._base_weight_name = _VARIANT_TO_WEIGHT[variant]
        self._base_stem = Path(self._base_weight_name).stem
        self.runtime = "openvino" if self._is_openvino else "ultralytics-pytorch"
        self.license = "AGPL-3.0"

        self._device = "cpu"
        self._model: Any = None
        self._ov_compiled: Any = None
        self._ov_output: Any = None
        self._ov_mode: bool = False
        self._loaded = False

    def _openvino_model_dir(self) -> Path:
        return self.weights_dir / f"{self._base_stem}_openvino_model"

    def _find_openvino_xml(self) -> Optional[Path]:
        model_dir = self._openvino_model_dir()
        if not model_dir.exists():
            return None
        xml_files = sorted(model_dir.glob("*.xml"))
        return xml_files[0] if xml_files else None

    def is_available(self) -> tuple[bool, Optional[str]]:
        if self._is_openvino:
            try:
                import openvino  # noqa: F401, PLC0415
            except Exception as exc:
                return False, f"openvino import failed: {exc}"
            # If the exported OpenVINO IR already exists on disk, ultralytics is not required.
            if self._find_openvino_xml() is not None:
                return True, None
            try:
                import ultralytics  # noqa: F401, PLC0415
            except Exception as exc:
                return (
                    False,
                    f"OpenVINO IR missing under {self._openvino_model_dir()} and ultralytics import failed: {exc}",
                )
            return True, None

        try:
            import ultralytics  # noqa: F401, PLC0415
        except Exception as exc:
            return False, f"ultralytics import failed: {exc}"

        try:
            import torch  # noqa: F401, PLC0415
        except Exception as exc:
            return False, f"torch import failed: {exc}"

        return True, None

    def _ensure_openvino_ir(self) -> Path:
        xml_path = self._find_openvino_xml()
        if xml_path is not None:
            return xml_path

        from ultralytics import YOLO  # noqa: PLC0415

        self.weights_dir.mkdir(parents=True, exist_ok=True)
        pt_path = self.weights_dir / self._base_weight_name
        model_source = str(pt_path) if pt_path.exists() else self._base_weight_name

        # Never alias yolo11n as yolo26n — load the exact requested weight file.
        model = YOLO(model_source)
        exported_raw = model.export(format="openvino", imgsz=self.imgsz)
        exported_path = Path(str(exported_raw))
        target_dir = self._openvino_model_dir()

        if exported_path.exists() and exported_path.resolve() != target_dir.resolve():
            if target_dir.exists():
                shutil.rmtree(target_dir)
            if exported_path.is_dir():
                shutil.move(str(exported_path), str(target_dir))
            else:
                target_dir.mkdir(parents=True, exist_ok=True)
                shutil.move(str(exported_path), str(target_dir / exported_path.name))

        xml_path = self._find_openvino_xml()
        if xml_path is None:
            if exported_path.is_dir():
                fallback_xml = sorted(exported_path.glob("*.xml"))
                if fallback_xml:
                    return fallback_xml[0]
            raise FileNotFoundError(
                f"OpenVINO IR (.xml) not found after export under {target_dir}"
            )
        return xml_path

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
        status_reason: Optional[str] = None

        try:
            if self._is_openvino:
                import openvino as ov  # noqa: PLC0415

                xml_path = self._ensure_openvino_ir()
                core = ov.Core()
                cache_dir = self.weights_dir / ".ov_cache"
                try:
                    cache_dir.mkdir(parents=True, exist_ok=True)
                    core.set_property({"CACHE_DIR": str(cache_dir)})
                except Exception:
                    pass

                ov_model = core.read_model(str(xml_path))
                avail = [str(d).upper() for d in getattr(core, "available_devices", ["CPU"])]
                has_gpu = any(d == "GPU" or d.startswith("GPU.") for d in avail)

                if self.requested_device == "cpu":
                    target_ov = "CPU"
                elif self.requested_device == "gpu":
                    if has_gpu:
                        target_ov = "GPU"
                    else:
                        target_ov = "CPU"
                        status_reason = "GPU OpenVINO indisponible ; repli sur CPU."
                else:
                    target_ov = "AUTO" if has_gpu else "CPU"

                try:
                    self._ov_compiled = core.compile_model(ov_model, target_ov)
                    self._device = target_ov.lower()
                except Exception as ov_exc:
                    if target_ov != "CPU":
                        self._ov_compiled = core.compile_model(ov_model, "CPU")
                        self._device = "cpu"
                        status_reason = f"Repli CPU ({target_ov} a échoué : {ov_exc})"
                    else:
                        raise

                self._ov_output = self._ov_compiled.output(0)
                self._ov_mode = True
                self._loaded = True
            else:
                import torch  # noqa: PLC0415
                from ultralytics import YOLO  # noqa: PLC0415

                self._device = select_torch_device(self.requested_device)
                if self._device == "cuda":
                    try:
                        torch.cuda.reset_peak_memory_stats()
                    except Exception:
                        pass

                self.weights_dir.mkdir(parents=True, exist_ok=True)
                pt_path = self.weights_dir / self._base_weight_name
                if pt_path.exists():
                    model = YOLO(str(pt_path))
                else:
                    cwd_pt = Path(self._base_weight_name)
                    if cwd_pt.exists():
                        model = YOLO(str(cwd_pt))
                    else:
                        model = YOLO(str(pt_path))

                model.to(self._device)
                self._model = model
                self._ov_mode = False
                self._loaded = True

                if self._device == "cuda":
                    try:
                        vram_peak_mb = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
                    except Exception:
                        vram_peak_mb = None

            cold_start_ms = (time.perf_counter() - t0) * 1000.0
            ram_after = _get_process_rss_mb()
            ram_delta = (
                max(0.0, ram_after - ram_before)
                if (ram_before is not None and ram_after is not None)
                else None
            )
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
                reason=status_reason,
            )
        except Exception as exc:
            self._loaded = False
            self._model = None
            self._ov_compiled = None
            return BackendStatus(
                name=self.name,
                kind="detector",
                status="unavailable",
                device=self._device,
                runtime=self.runtime,
                license=self.license,
                reason=f"{type(exc).__name__}: {exc}",
            )

    def _decode_openvino_output(
        self,
        raw_output: np.ndarray,
        scale: float,
        pad: tuple[int, int],
        orig_w: int,
        orig_h: int,
    ) -> tuple[list[tuple[BBox, float]], list[tuple[BBox, float]]]:
        persons: list[tuple[BBox, float]] = []
        bicycles: list[tuple[BBox, float]] = []

        out = np.asarray(raw_output)
        if out.ndim == 3:
            out = out[0]
        if out.ndim != 2 or out.size == 0:
            return persons, bicycles

        # End-to-end NMS-free YOLO26 format: (N, 6) -> [x1, y1, x2, y2, score, class_id]
        if out.shape[1] == 6:
            for row in out:
                conf = float(row[4])
                cls_id = int(round(float(row[5])))
                if conf < self.conf_thresh or cls_id not in (_COCO_PERSON, _COCO_BICYCLE):
                    continue
                lb_box = BBox(float(row[0]), float(row[1]), float(row[2]), float(row[3]))
                orig_box = unletterbox_bbox(lb_box, scale, pad, orig_w, orig_h)
                if orig_box.width < 2 or orig_box.height < 2:
                    continue
                if cls_id == _COCO_PERSON:
                    persons.append((orig_box, conf))
                else:
                    bicycles.append((orig_box, conf))
            return persons, bicycles

        # Standard Ultralytics format: (4 + C, N) -> transpose to (N, 4 + C)
        preds = out.T if out.shape[0] < out.shape[1] else out
        if preds.shape[1] <= 5:
            return persons, bicycles

        cls_scores = preds[:, 4:]
        cls_ids = np.argmax(cls_scores, axis=1)
        confs = cls_scores[np.arange(len(preds)), cls_ids]
        keep_mask = (confs >= self.conf_thresh) & (
            (cls_ids == _COCO_PERSON) | (cls_ids == _COCO_BICYCLE)
        )
        if not np.any(keep_mask):
            return persons, bicycles

        kept_preds = preds[keep_mask]
        kept_cls = cls_ids[keep_mask]
        kept_confs = confs[keep_mask]

        cx = kept_preds[:, 0]
        cy = kept_preds[:, 1]
        bw = kept_preds[:, 2]
        bh = kept_preds[:, 3]
        x1 = cx - 0.5 * bw
        y1 = cy - 0.5 * bh

        boxes_xywh = np.stack([x1, y1, bw, bh], axis=1).tolist()
        scores_list = kept_confs.astype(float).tolist()

        # Class-aware NMS
        for target_cls, target_list in ((_COCO_PERSON, persons), (_COCO_BICYCLE, bicycles)):
            cls_indices = np.where(kept_cls == target_cls)[0].tolist()
            if not cls_indices:
                continue
            cls_boxes = [boxes_xywh[i] for i in cls_indices]
            cls_scores_list = [scores_list[i] for i in cls_indices]
            nms_idx = cv2.dnn.NMSBoxes(cls_boxes, cls_scores_list, self.conf_thresh, 0.45)
            if len(nms_idx) == 0:
                continue
            for idx in np.asarray(nms_idx).flatten().tolist():
                bx, by, w, h = cls_boxes[idx]
                lb_box = BBox(float(bx), float(by), float(bx + w), float(by + h))
                orig_box = unletterbox_bbox(lb_box, scale, pad, orig_w, orig_h)
                if orig_box.width < 2 or orig_box.height < 2:
                    continue
                target_list.append((orig_box, float(cls_scores_list[idx])))

        return persons, bicycles

    def _build_detections(
        self,
        frame_bgr: np.ndarray,
        persons: list[tuple[BBox, float]],
        bicycles: list[tuple[BBox, float]],
    ) -> list[Detection]:
        detections: list[Detection] = []
        for rider_box, conf in persons:
            has_bike = False
            best_bike_iou = -1.0
            best_bike_box: Optional[BBox] = None
            for bike_box, _ in bicycles:
                assoc, iou = _is_bicycle_associated(rider_box, bike_box)
                if assoc:
                    has_bike = True
                    if iou > best_bike_iou or best_bike_box is None:
                        best_bike_iou = iou
                        best_bike_box = bike_box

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
                    class_id=_COCO_PERSON,
                    class_name="person",
                    rider_bbox=rider_box,
                    bicycle_bbox=best_bike_box,
                    bib_localized=loc.localized,
                    search_bbox=loc.search_bbox,
                    bib_quad=loc.quad,
                    bib_angle_deg=loc.angle_deg,
                    bib_loc_source=loc.source,
                    bib_loc_score=loc.score,
                    metadata={
                        "raw_confidence": float(conf),
                        "has_bicycle": has_bike,
                        "bicycle_iou": float(max(0.0, best_bike_iou)),
                        "detector": self.name,
                    },
                )
            )
        return detections

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        if not self._loaded:
            raise RuntimeError(f"Detector {self.name!r} is not loaded; call load() first.")
        if frame_bgr is None or frame_bgr.size == 0:
            return []

        orig_h, orig_w = frame_bgr.shape[:2]
        lb_img, scale, pad = letterbox_image(
            frame_bgr,
            target_size=(self.imgsz, self.imgsz),
            color=(114, 114, 114),
        )

        if self._ov_mode:
            rgb = cv2.cvtColor(lb_img, cv2.COLOR_BGR2RGB)
            blob = np.transpose(rgb.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]
            result = self._ov_compiled([blob])[self._ov_output]
            persons, bicycles = self._decode_openvino_output(result, scale, pad, orig_w, orig_h)
            return self._build_detections(frame_bgr, persons, bicycles)

        results = self._model.predict(
            source=lb_img,
            imgsz=self.imgsz,
            conf=self.conf_thresh,
            classes=[_COCO_PERSON, _COCO_BICYCLE],
            device=self._device,
            verbose=False,
        )

        persons: list[tuple[BBox, float]] = []
        bicycles: list[tuple[BBox, float]] = []
        if results:
            boxes = results[0].boxes
            if boxes is not None and len(boxes) > 0:
                xyxy_arr = boxes.xyxy.detach().cpu().numpy()
                conf_arr = boxes.conf.detach().cpu().numpy()
                cls_arr = boxes.cls.detach().cpu().numpy().astype(int)
                for coords, conf, cls_id in zip(xyxy_arr, conf_arr, cls_arr):
                    lb_box = BBox(
                        float(coords[0]),
                        float(coords[1]),
                        float(coords[2]),
                        float(coords[3]),
                    )
                    orig_box = unletterbox_bbox(lb_box, scale, pad, orig_w, orig_h)
                    if orig_box.width < 2 or orig_box.height < 2:
                        continue
                    if int(cls_id) == _COCO_PERSON:
                        persons.append((orig_box, float(conf)))
                    elif int(cls_id) == _COCO_BICYCLE:
                        bicycles.append((orig_box, float(conf)))

        return self._build_detections(frame_bgr, persons, bicycles)

    def close(self) -> None:
        self._model = None
        self._ov_compiled = None
        self._ov_output = None
        self._loaded = False
