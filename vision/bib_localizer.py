"""Hybrid bib OCR window localizer: CV -> per-track EMA memory -> optional RapidOCR det.

Strictly lazy regarding ML/CV libraries: zero third-party imports execute at module
import time so ChronoLive core startup stays lightweight.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Optional

from vision.types import BBox, BibSide, ComputeDevice, TrackState, normalize_compute_device


def _bbox_iou(a: BBox, b: BBox) -> float:
    x1 = max(a.x1, b.x1)
    y1 = max(a.y1, b.y1)
    x2 = min(a.x2, b.x2)
    y2 = min(a.y2, b.y2)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = a.area + b.area - inter
    return float(inter / union) if union > 0.0 else 0.0


@dataclass
class _MemEntry:
    rel_box: tuple[float, float, float, float]  # (rx1, ry1, rx2, ry2) inside rider_bbox
    angle_deg: float
    last_frame_idx: int
    last_score: float
    hits: int = 1


class TrackBibMemory:
    """EMA-smoothed relative bib position memory keyed by ``track_id``."""

    def __init__(self, ema_alpha: float = 0.45, max_stale_frames: int = 6) -> None:
        self.ema_alpha = float(ema_alpha)
        self.max_stale_frames = int(max_stale_frames)
        self._entries: dict[int, _MemEntry] = {}

    def update(
        self,
        track_id: int,
        rider_bbox: BBox,
        bib_bbox: BBox,
        angle_deg: float,
        score: float,
        frame_idx: int,
    ) -> None:
        rw = max(1.0, rider_bbox.width)
        rh = max(1.0, rider_bbox.height)
        rx1 = max(0.0, min(1.0, (bib_bbox.x1 - rider_bbox.x1) / rw))
        ry1 = max(0.0, min(1.0, (bib_bbox.y1 - rider_bbox.y1) / rh))
        rx2 = max(rx1, min(1.0, (bib_bbox.x2 - rider_bbox.x1) / rw))
        ry2 = max(ry1, min(1.0, (bib_bbox.y2 - rider_bbox.y1) / rh))
        if (rx2 - rx1) < 0.04 or (ry2 - ry1) < 0.03:
            return

        prev = self._entries.get(track_id)
        if prev is None:
            self._entries[track_id] = _MemEntry(
                rel_box=(rx1, ry1, rx2, ry2),
                angle_deg=float(angle_deg),
                last_frame_idx=int(frame_idx),
                last_score=float(score),
                hits=1,
            )
            return

        prev_b = BBox(*prev.rel_box)
        curr_b = BBox(rx1, ry1, rx2, ry2)
        if _bbox_iou(prev_b, curr_b) >= 0.25:
            a = self.ema_alpha
            blended = (
                (1.0 - a) * prev.rel_box[0] + a * rx1,
                (1.0 - a) * prev.rel_box[1] + a * ry1,
                (1.0 - a) * prev.rel_box[2] + a * rx2,
                (1.0 - a) * prev.rel_box[3] + a * ry2,
            )
            new_ang = (1.0 - a) * prev.angle_deg + a * float(angle_deg)
            prev.rel_box = blended
            prev.angle_deg = new_ang
            prev.hits += 1
        else:
            prev.rel_box = (rx1, ry1, rx2, ry2)
            prev.angle_deg = float(angle_deg)
            prev.hits = 1

        prev.last_frame_idx = int(frame_idx)
        prev.last_score = float(score)

    def predict(
        self,
        track_id: int,
        rider_bbox: BBox,
        frame_idx: int,
        img_w: int,
        img_h: int,
        search_bbox: BBox,
    ) -> Optional[Any]:
        from vision.preprocess import BibLocalizationResult  # noqa: PLC0415

        entry = self._entries.get(track_id)
        if entry is None:
            return None
        age = int(frame_idx) - entry.last_frame_idx
        if age <= 0 or age > self.max_stale_frames:
            return None

        rx1, ry1, rx2, ry2 = entry.rel_box
        rw = rider_bbox.width
        rh = rider_bbox.height
        pred_box = BBox(
            x1=rider_bbox.x1 + rx1 * rw,
            y1=rider_bbox.y1 + ry1 * rh,
            x2=rider_bbox.x1 + rx2 * rw,
            y2=rider_bbox.y1 + ry2 * rh,
        ).clamp(img_w, img_h)
        if pred_box.width < 8.0 or pred_box.height < 8.0:
            return None

        decay = max(0.25, 1.0 - 0.12 * age)
        return BibLocalizationResult(
            bib_bbox=pred_box,
            search_bbox=search_bbox,
            localized=True,
            source="mem",
            score=float(entry.last_score * decay),
            angle_deg=float(entry.angle_deg),
            quad=None,
        )

    def drop(self, track_id: int) -> None:
        self._entries.pop(int(track_id), None)

    def reset(self) -> None:
        self._entries.clear()


def _pick_enum_member(enum_cls: Any, preferred_names: tuple[str, ...]) -> Optional[Any]:
    if enum_cls is None:
        return None
    for name in preferred_names:
        if hasattr(enum_cls, name):
            return getattr(enum_cls, name)
    lookup = {m.name.upper(): m for m in enum_cls}
    for name in preferred_names:
        if name.upper() in lookup:
            return lookup[name.upper()]
    return None


class RapidOCRTextBoxLocalizer:
    """Optional lazy detection-only RapidOCR wrapper (``use_det=True, use_cls=False, use_rec=False``).

    Separate from ``vision.ocr.rapidocr_backend.RapidOCRBackend``, which stays strictly
    recognition-only. Gracefully disables itself if RapidOCR or its mobile ``det`` model
    cannot be initialized (e.g., offline environment without cached weights).
    """

    def __init__(
        self,
        engine_type: str = "openvino",
        max_hz_per_track: float = 4.0,
        device: ComputeDevice = "auto",
    ) -> None:
        self.engine_type = engine_type.strip().lower()
        self.max_hz_per_track = float(max_hz_per_track)
        self.requested_device: ComputeDevice = normalize_compute_device(device)
        self._engine: Any = None
        self._init_attempted = False
        self._unavailable_reason: Optional[str] = None
        self._last_call_ts: dict[int, float] = {}

    @property
    def unavailable_reason(self) -> Optional[str]:
        return self._unavailable_reason

    def _ensure_loaded(self) -> bool:
        if self._engine is not None:
            return True
        if self._init_attempted:
            return False
        self._init_attempted = True

        try:
            import rapidocr  # noqa: PLC0415
            from rapidocr import RapidOCR  # noqa: PLC0415
        except Exception as exc:
            self._unavailable_reason = f"rapidocr unavailable: {exc}"
            return False

        engine_enum = getattr(rapidocr, "EngineType", None)
        ocr_version_enum = getattr(rapidocr, "OCRVersion", None)
        model_type_enum = getattr(rapidocr, "ModelType", None)
        if engine_enum is None:
            try:
                from rapidocr.utils.typings import EngineType, ModelType, OCRVersion  # noqa: PLC0415

                engine_enum = EngineType
                ocr_version_enum = OCRVersion
                model_type_enum = ModelType
            except Exception:
                pass

        preferred_engines = (
            ("OPENVINO", "ONNXRUNTIME")
            if self.engine_type == "openvino"
            else ("ONNXRUNTIME", "OPENVINO")
        )
        last_err: Optional[Exception] = None
        for eng_name in preferred_engines:
            eng_val = _pick_enum_member(engine_enum, (eng_name,))
            if eng_val is None:
                continue
            ver_candidates = [
                _pick_enum_member(ocr_version_enum, ("PPOCRV5",)),
                _pick_enum_member(ocr_version_enum, ("PPOCRV4",)),
                None,
            ]
            mt_val = _pick_enum_member(model_type_enum, ("MOBILE",))
            for ver_val in ver_candidates:
                params: dict[str, Any] = {
                    "Global.use_det": True,
                    "Global.use_cls": False,
                    "Global.use_rec": False,
                    "Det.engine_type": eng_val,
                }
                if eng_name == "ONNXRUNTIME":
                    if self.requested_device == "cpu":
                        params["EngineConfig.onnxruntime.use_cuda"] = False
                    else:
                        try:
                            import onnxruntime as ort  # noqa: PLC0415

                            providers = list(ort.get_available_providers())
                        except Exception:
                            providers = []
                        if "CUDAExecutionProvider" in providers:
                            params["EngineConfig.onnxruntime.use_cuda"] = True
                        elif self.requested_device == "gpu" and "DmlExecutionProvider" in providers:
                            params["EngineConfig.onnxruntime.use_dml"] = True
                        else:
                            params["EngineConfig.onnxruntime.use_cuda"] = False
                if ver_val is not None:
                    params["Det.ocr_version"] = ver_val
                if mt_val is not None:
                    params["Det.model_type"] = mt_val
                try:
                    self._engine = RapidOCR(params=params)
                    self._unavailable_reason = None
                    return True
                except Exception as exc:
                    last_err = exc

        self._unavailable_reason = f"RapidOCR det init failed: {last_err}"
        return False

    def localize(
        self,
        frame_bgr: Any,
        search_bbox: BBox,
        rider_bbox: BBox,
        track_id: int,
        timestamp_s: float,
    ) -> Optional[Any]:
        min_dt = (1.0 / self.max_hz_per_track) if self.max_hz_per_track > 0.0 else 0.0
        prev_ts = self._last_call_ts.get(int(track_id))
        if prev_ts is not None and (float(timestamp_s) - prev_ts) < (min_dt - 1e-6):
            return None
        if not self._ensure_loaded():
            return None

        crop = search_bbox.crop_from(frame_bgr)
        if crop.size == 0 or crop.shape[0] < 24 or crop.shape[1] < 24:
            return None

        self._last_call_ts[int(track_id)] = float(timestamp_s)

        import cv2  # noqa: PLC0415
        import numpy as np  # noqa: PLC0415
        from vision.preprocess import BibLocalizationResult, _expand_oriented_quad  # noqa: PLC0415

        try:
            det_out = self._engine(crop, use_det=True, use_cls=False, use_rec=False)
        except Exception as exc:
            self._unavailable_reason = f"RapidOCR det error: {exc}"
            return None

        boxes = getattr(det_out, "boxes", None)
        scores = getattr(det_out, "scores", None)
        if boxes is None or len(boxes) == 0:
            return None

        img_h, img_w = frame_bgr.shape[:2]
        roi_h, roi_w = crop.shape[:2]
        ox1 = float(int(np.floor(search_bbox.x1)))
        oy1 = float(int(np.floor(search_bbox.y1)))
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV) if crop.ndim == 3 else None

        best_score = -1.0
        best_pts: Optional[np.ndarray] = None
        best_angle = 0.0

        for idx, poly in enumerate(boxes):
            pts = np.asarray(poly, dtype=np.float32).reshape(-1, 2)
            if pts.shape != (4, 2):
                continue

            # Compute horizontal edge angle normalized to [-45, 45].
            top_dx = float(pts[1, 0] - pts[0, 0])
            top_dy = float(pts[1, 1] - pts[0, 1])
            if top_dx < 0.0:
                top_dx, top_dy = -top_dx, -top_dy
            angle_deg = math.degrees(math.atan2(top_dy, max(top_dx, 1e-6)))
            while angle_deg > 45.0:
                angle_deg -= 90.0
            while angle_deg < -45.0:
                angle_deg += 90.0

            w = float(np.linalg.norm(pts[1] - pts[0]))
            h = float(np.linalg.norm(pts[3] - pts[0]))
            if w < 10.0 or h < 8.0:
                continue
            aspect = w / max(h, 1e-6)
            if aspect < 0.55 or aspect > 3.5:
                continue

            bx1 = max(0, int(math.floor(float(np.min(pts[:, 0])))))
            by1 = max(0, int(math.floor(float(np.min(pts[:, 1])))))
            bx2 = min(roi_w, int(math.ceil(float(np.max(pts[:, 0])))))
            by2 = min(roi_h, int(math.ceil(float(np.max(pts[:, 1])))))
            if bx2 <= bx1 or by2 <= by1:
                continue

            patch_gray = gray[by1:by2, bx1:bx2]
            if patch_gray.size < 20:
                continue
            contrast_std = float(np.std(patch_gray))
            if contrast_std < 18.0:
                continue
            if hsv is not None:
                p75_v = float(np.percentile(hsv[by1:by2, bx1:bx2, 2], 75))
                if p75_v < 110.0:
                    continue

            det_conf = float(scores[idx]) if (scores is not None and idx < len(scores)) else 0.5
            cy_rel = (oy1 + float(np.mean(pts[:, 1])) - rider_bbox.y1) / max(1.0, rider_bbox.height)
            torso_bonus = 0.12 if 0.14 <= cy_rel <= 0.56 else 0.0
            score = 0.50 * det_conf + 0.30 * min(1.0, contrast_std / 55.0) + torso_bonus
            if score > best_score:
                best_score = score
                best_pts = pts
                best_angle = angle_deg

        if best_pts is None:
            return None

        padded_roi_quad = _expand_oriented_quad(best_pts, 0.15, 0.18, best_angle)
        frame_quad = tuple(
            (max(0.0, min(float(img_w), ox1 + px)), max(0.0, min(float(img_h), oy1 + py)))
            for px, py in padded_roi_quad
        )
        xs = [p[0] for p in frame_quad]
        ys = [p[1] for p in frame_quad]
        tight_bbox = BBox(x1=min(xs), y1=min(ys), x2=max(xs), y2=max(ys)).clamp(img_w, img_h)
        if tight_bbox.width < 8.0 or tight_bbox.height < 8.0:
            return None

        return BibLocalizationResult(
            bib_bbox=tight_bbox,
            search_bbox=search_bbox,
            localized=True,
            source="det",
            score=float(max(0.0, min(1.0, best_score))),
            angle_deg=float(best_angle),
            quad=frame_quad,
        )

    def drop(self, track_id: int) -> None:
        self._last_call_ts.pop(int(track_id), None)

    def reset(self) -> None:
        self._last_call_ts.clear()

    def close(self) -> None:
        self._engine = None
        self._last_call_ts.clear()


class HybridBibLocalizer:
    """Three-stage localizer: Fast CV -> Track EMA Memory -> Optional Text-Box Det Fallback."""

    def __init__(
        self,
        *,
        enable_text_det_fallback: bool = False,
        text_det_localizer: Any = None,
        engine_type: str = "openvino",
        device: ComputeDevice = "auto",
        max_mem_stale_frames: int = 6,
    ) -> None:
        self.enable_text_det_fallback = bool(enable_text_det_fallback)
        self.requested_device: ComputeDevice = normalize_compute_device(device)
        self.memory = TrackBibMemory(max_stale_frames=max_mem_stale_frames)
        self._text_det = (
            text_det_localizer
            if text_det_localizer is not None
            else RapidOCRTextBoxLocalizer(engine_type=engine_type, device=self.requested_device)
        )
        self._stats: dict[str, int] = {"cv": 0, "mem": 0, "det": 0, "plate": 0, "miss": 0}

    def set_enable_text_det_fallback(self, enabled: bool) -> None:
        self.enable_text_det_fallback = bool(enabled)

    def refine_track(
        self,
        frame_bgr: Any,
        track: TrackState,
        frame_idx: int,
        timestamp_s: float,
        bib_side: BibSide = "auto",
    ) -> Any:
        from vision.preprocess import (  # noqa: PLC0415
            BibLocalizationResult,
            compute_torso_search_roi,
            localize_bib_in_torso,
            localize_frame_plate,
        )

        img_h, img_w = frame_bgr.shape[:2]
        search_bbox = (
            track.search_bbox
            if track.search_bbox is not None
            else compute_torso_search_roi(track.rider_bbox, img_w, img_h, bib_side=bib_side)
        )
        tid = int(track.track_id)

        # Stage 1a: Detector already produced a localized CV/DET bib for this frame.
        if track.bib_localized:
            src = track.bib_loc_source if track.bib_loc_source in ("cv", "det") else "cv"
            self.memory.update(tid, track.rider_bbox, track.bib_bbox, track.bib_angle_deg, 0.8, frame_idx)
            self._stats[src] = self._stats.get(src, 0) + 1
            return BibLocalizationResult(
                bib_bbox=track.bib_bbox,
                search_bbox=search_bbox,
                localized=True,
                source=src,
                score=0.8,
                angle_deg=float(track.bib_angle_deg),
                quad=track.bib_quad,
            )

        # Stage 1b: Re-run CV with horizontal velocity prior if moving laterally in auto mode.
        vx = float(track.velocity_xy[0]) if track.velocity_xy else 0.0
        if bib_side == "auto" and abs(vx) >= 2.0:
            cv_res = localize_bib_in_torso(frame_bgr, track.rider_bbox, bib_side=bib_side, velocity_x=vx)
            if cv_res.localized:
                self.memory.update(tid, track.rider_bbox, cv_res.bib_bbox, cv_res.angle_deg, cv_res.score, frame_idx)
                self._stats["cv"] += 1
                return cv_res

        # Stage 2: Per-track EMA memory (bridges brief blur/occlusion frames).
        mem_res = self.memory.predict(tid, track.rider_bbox, frame_idx, img_w, img_h, search_bbox)
        if mem_res is not None:
            self._stats["mem"] += 1
            return mem_res

        # Stage 3: Optional lazy RapidOCR text-box detector fallback (rate-limited per track).
        if self.enable_text_det_fallback and self._text_det is not None:
            det_res = self._text_det.localize(frame_bgr, search_bbox, track.rider_bbox, tid, timestamp_s)
            if det_res is not None and det_res.localized:
                self.memory.update(tid, track.rider_bbox, det_res.bib_bbox, det_res.angle_deg, det_res.score, frame_idx)
                self._stats["det"] += 1
                return det_res

        # Stage 4: Bike frame-plate ROI fallback when torso bib is hidden & bicycle box exists.
        bike_box = getattr(track, "bicycle_bbox", None)
        if bike_box is not None:
            plate_res = localize_frame_plate(frame_bgr, bike_box, track.rider_bbox)
            if plate_res.localized:
                self._stats["plate"] = self._stats.get("plate", 0) + 1
                return plate_res

        self._stats["miss"] += 1
        return BibLocalizationResult(
            bib_bbox=search_bbox,
            search_bbox=search_bbox,
            localized=False,
            source="none",
        )

    def on_tracks_expired(self, track_ids: list[int]) -> None:
        for tid in track_ids:
            self.memory.drop(tid)
            if self._text_det is not None and hasattr(self._text_det, "drop"):
                self._text_det.drop(tid)

    def stats(self) -> dict[str, Any]:
        cv_n = self._stats.get("cv", 0)
        mem_n = self._stats.get("mem", 0)
        det_n = self._stats.get("det", 0)
        plate_n = self._stats.get("plate", 0)
        miss_n = self._stats.get("miss", 0)
        total = cv_n + mem_n + det_n + plate_n + miss_n
        hits = cv_n + mem_n + det_n + plate_n
        return {
            "cv": cv_n,
            "mem": mem_n,
            "det": det_n,
            "plate": plate_n,
            "miss": miss_n,
            "total": total,
            "hit_rate": round(float(hits) / float(total), 4) if total > 0 else 0.0,
            "text_det_enabled": self.enable_text_det_fallback,
            "text_det_unavailable": (
                getattr(self._text_det, "unavailable_reason", None)
                if self._text_det is not None
                else None
            ),
        }

    def reset(self) -> None:
        self.memory.reset()
        if self._text_det is not None and hasattr(self._text_det, "reset"):
            self._text_det.reset()
        self._stats = {"cv": 0, "mem": 0, "det": 0, "plate": 0, "miss": 0}

    def close(self) -> None:
        self.memory.reset()
        if self._text_det is not None and hasattr(self._text_det, "close"):
            self._text_det.close()
