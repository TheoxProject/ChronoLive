"""Orchestrateur du prototype de détection ChronoLive.

Lancement autonome :
    python detection_coureur.py
    python detection_coureur.py --headless --source video.mp4

Ce processus n'importe pas Flask et ne modifie pas SQLite.
"""

from __future__ import annotations

import argparse
import queue
import sys
import threading
import time
import traceback
from collections import Counter, OrderedDict, deque
from datetime import datetime
from typing import Any, Optional

import cv2
import numpy as np

from apercu_pc import DisplayFrame, LatestDisplaySlot
from async_ocr import AsyncBibOCRWorker, BibOCRJob
from buffer_frames import FrameBuffer, FramePacket
from camera_receiver import CameraReceiver
from config_detection import (
    BIB_OCR_CONFIRMED_INTERVAL_FRAMES,
    BIB_OCR_ENGINE,
    BIB_OCR_FAST_LOCK_CONFIDENCE,
    BIB_OCR_GPU,
    BIB_OCR_INTERVAL_FRAMES,
    BIB_OCR_MIN_CONFIDENCE,
    BIB_OCR_MIN_SHARPNESS,
    BIB_OCR_MODEL_PROFILE,
    BIB_OCR_STABLE_CONFIDENCE,
    BIB_OCR_STOP_AFTER_LOCK,
    BIB_OCR_WORKERS,
    BIB_ROI_PRESET,
    BIB_ROI_PRESETS,
    BIB_ROSTER_BONUS,
    BIB_STABILITY_MIN_VOTES,
    BIB_STABILITY_WINDOW,
    BRIDGE_HOST,
    BRIDGE_PORT,
    BURST_GRACE_SECONDS,
    DETECTION_FILTER_MODE,
    IDLE_DETECTION_FPS,
    RECONNECT_TIMEOUT_SECONDS,
    TRACK_ARCHIVE_MAX_ITEMS,
    YOLO_BICYCLE_CLASS,
    YOLO_CONFIDENCE,
    YOLO_DEVICE,
    YOLO_IMAGE_SIZE,
    YOLO_PERSON_CLASS,
    YOLO_TRACKER,
    resolve_model_path,
    resolve_yolo_device,
)
from ocr_engine import create_ocr_engine
from traitement_images import (
    BibObservation,
    associate_riders_and_bicycles,
    compute_sharpness_score,
    decode_frame,
    draw_detections,
    extract_bib_roi_with_box,
    read_bib_from_crop,
)
from video_source import ReplayVideoSource
from web_bridge import DetectionWebBridge


class RuntimeStats:
    """Thread-safe runtime metrics for YOLO Stage 1 and OCR Stage 2."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._analysis_times: deque[float] = deque()
        self._processing_errors = 0
        self._decode_errors = 0
        self._frames_analyzed = 0
        self._frames_idle_analyzed = 0
        self._frames_burst_analyzed = 0
        self._frames_skipped_idle = 0
        self._last_yolo_ms = 0.0
        self._last_ocr_ms = 0.0
        self._frames_with_ocr = 0
        self._ocr_errors = 0
        self._last_total_processing_ms = 0.0
        self._last_processing_latency_ms = 0.0
        self._last_error = ""
        self._last_mode = "SURVEILLANCE"
        self._last_detection_count = 0
        self._last_bicycle_count = 0
        self._last_tracks: list[dict[str, object]] = []
        self._last_analysis_sequence: Optional[int] = None
        self._last_resolution = (0, 0)

    def record_result(
        self,
        packet: FramePacket,
        mode: str,
        yolo_ms: float,
        ocr_ms: float,
        total_processing_ms: float,
        latency_ms: float,
        detections: list[dict[str, object]],
        resolution: tuple[int, int],
        bicycle_count: int = 0,
    ) -> None:
        now = time.monotonic()
        with self._lock:
            self._analysis_times.append(now)
            while self._analysis_times and now - self._analysis_times[0] > 2.0:
                self._analysis_times.popleft()
            self._frames_analyzed += 1
            if mode == "BURST":
                self._frames_burst_analyzed += 1
            else:
                self._frames_idle_analyzed += 1
            self._last_yolo_ms = yolo_ms
            if ocr_ms > 0.0:
                self._last_ocr_ms = ocr_ms
                self._frames_with_ocr += 1
            self._last_total_processing_ms = total_processing_ms
            self._last_processing_latency_ms = latency_ms
            self._last_mode = mode
            self._last_detection_count = len(detections)
            self._last_bicycle_count = bicycle_count
            self._last_tracks = [
                {
                    "track_id": detection.get("track_id"),
                    "is_rider": detection.get("is_rider", True),
                    "bib_number": detection.get("bib_number"),
                    "bib_stable": detection.get("bib_stable", False),
                    "bib_confidence": detection.get("bib_confidence", 0.0),
                }
                for detection in detections
            ]
            self._last_analysis_sequence = packet.sequence_id
            self._last_resolution = resolution

    def record_async_ocr(self, duration_ms: float) -> None:
        with self._lock:
            if duration_ms > 0.0:
                self._last_ocr_ms = duration_ms
                self._frames_with_ocr += 1

    def record_skipped_idle(self, count: int) -> None:
        with self._lock:
            self._frames_skipped_idle += max(0, int(count))

    def record_decode_error(self, message: str) -> None:
        with self._lock:
            self._decode_errors += 1
            self._last_error = message

    def record_processing_error(self, message: str) -> None:
        with self._lock:
            self._processing_errors += 1
            self._last_error = message

    def record_ocr_error(self, message: str) -> None:
        with self._lock:
            self._ocr_errors += 1
            self._last_error = message

    def clear_error(self) -> None:
        with self._lock:
            self._last_error = ""

    def snapshot(self) -> dict[str, object]:
        now = time.monotonic()
        with self._lock:
            recent = [stamp for stamp in self._analysis_times if now - stamp <= 1.0]
            return {
                "analysis_fps": float(len(recent)),
                "frames_analyzed": self._frames_analyzed,
                "frames_idle_analyzed": self._frames_idle_analyzed,
                "frames_burst_analyzed": self._frames_burst_analyzed,
                "frames_skipped_idle": self._frames_skipped_idle,
                "decode_errors": self._decode_errors,
                "processing_errors": self._processing_errors,
                "last_yolo_ms": self._last_yolo_ms,
                "last_ocr_ms": self._last_ocr_ms,
                "frames_with_ocr": self._frames_with_ocr,
                "ocr_errors": self._ocr_errors,
                "last_total_processing_ms": self._last_total_processing_ms,
                "last_processing_latency_ms": self._last_processing_latency_ms,
                "processing_error": self._last_error,
                "last_analysis_mode": self._last_mode,
                "last_detection_count": self._last_detection_count,
                "last_bicycle_count": self._last_bicycle_count,
                "last_tracks": list(self._last_tracks),
                "last_analysis_sequence": self._last_analysis_sequence,
                "resolution": (
                    f"{self._last_resolution[0]} × {self._last_resolution[1]}"
                    if self._last_resolution[0] > 0 and self._last_resolution[1] > 0
                    else "—"
                ),
            }


class BibTrackHistory:
    """Thread-safe per-Track-ID state: cyclist latch, OCR voting, and best crop."""

    def __init__(
        self,
        max_observations: int = BIB_STABILITY_WINDOW,
        track_id: Optional[int] = None,
    ) -> None:
        self._lock = threading.RLock()
        self.track_id = track_id
        self.observations: deque[tuple[str, float]] = deque(maxlen=max_observations)
        self.last_seen_ns = 0
        self.first_seen_wall_ns = 0
        self.last_seen_wall_ns = 0
        self.frames_seen = 0
        self.ocr_attempts = 0
        self.is_rider = False
        self.stable_number: Optional[str] = None
        self.stable_confidence = 0.0
        self.provisional_number: Optional[str] = None
        self.provisional_confidence = 0.0
        self.winner_votes = 0
        self.in_roster = False
        self.best_sharpness = -1.0
        self.best_crop_jpeg: Optional[bytes] = None
        self.last_bbox: Optional[list[float]] = None
        self.last_person_confidence = 0.0

    def touch(
        self,
        *,
        timestamp_ns: int,
        wall_time_ns: int,
        bbox: Optional[list[float]],
        person_confidence: float,
        is_rider_frame: bool,
    ) -> None:
        """Update live presence metadata for this track on a Stage 1 frame."""
        with self._lock:
            self.last_seen_ns = timestamp_ns
            if self.first_seen_wall_ns == 0:
                self.first_seen_wall_ns = wall_time_ns
            self.last_seen_wall_ns = wall_time_ns
            self.frames_seen += 1
            if bbox is not None:
                self.last_bbox = list(bbox)
            self.last_person_confidence = float(person_confidence)
            if is_rider_frame:
                self.is_rider = True

    def update_best_crop(self, crop_bgr: Optional[np.ndarray], sharpness: float) -> None:
        """Keep the sharpest compact back-bib JPEG thumbnail for the tracking UI."""
        if crop_bgr is None or crop_bgr.size == 0:
            return
        with self._lock:
            if self.best_crop_jpeg is not None and sharpness <= self.best_sharpness:
                return
            crop_h, crop_w = crop_bgr.shape[:2]
            sample = crop_bgr
            if crop_w > 220:
                scale = 220.0 / float(crop_w)
                sample = cv2.resize(
                    crop_bgr,
                    (220, max(16, int(crop_h * scale))),
                    interpolation=cv2.INTER_AREA,
                )
            ok, encoded = cv2.imencode(
                ".jpg",
                sample,
                [int(cv2.IMWRITE_JPEG_QUALITY), 80],
            )
            if ok:
                self.best_crop_jpeg = encoded.tobytes()
                self.best_sharpness = float(sharpness)

    def current_state(self) -> tuple[Optional[str], bool, float]:
        """Return ``(bib_number, bib_stable, bib_confidence)`` without adding a vote."""
        with self._lock:
            if self.stable_number is not None:
                return self.stable_number, True, self.stable_confidence
            return self.provisional_number, False, self.provisional_confidence

    def is_locked_for_ocr(self) -> bool:
        """Return True when the bib is strongly locked and needs no further OCR calls."""
        if not BIB_OCR_STOP_AFTER_LOCK:
            return False
        with self._lock:
            if self.stable_number is None:
                return False
            return self.in_roster or (
                self.winner_votes >= BIB_STABILITY_MIN_VOTES
                and self.stable_confidence >= 0.70
            )

    def should_throttle_ocr(self) -> bool:
        """Return True when the bib is strongly confirmed and can be checked less often."""
        with self._lock:
            return (
                self.stable_number is not None
                and self.winner_votes >= max(BIB_STABILITY_MIN_VOTES + 1, 4)
                and self.stable_confidence >= 0.75
            )

    def add(
        self,
        number: Optional[str],
        confidence: float,
        timestamp_ns: int,
        *,
        roster_bibs: Optional[set[str]] = None,
    ) -> tuple[Optional[str], bool, float]:
        """Record an OCR observation (or presence tick) and recompute consensus."""
        with self._lock:
            self.last_seen_ns = timestamp_ns
            if number and confidence >= BIB_OCR_MIN_CONFIDENCE:
                self.observations.append((str(number), float(confidence)))

            if not self.observations:
                return (
                    self.stable_number,
                    self.stable_number is not None,
                    self.stable_confidence,
                )

            vote_counts = Counter(value for value, _ in self.observations)
            active_roster = roster_bibs or set()

            def _score(item: tuple[str, int]) -> tuple[float, int, float]:
                candidate, count = item
                conf_sum = sum(
                    score for value, score in self.observations if value == candidate
                )
                bonus = BIB_ROSTER_BONUS if candidate in active_roster else 0.0
                return (float(count) + bonus, count, conf_sum)

            winner, vote_count = max(vote_counts.items(), key=_score)
            winner_confidences = [
                score for value, score in self.observations if value == winner
            ]
            average_confidence = sum(winner_confidences) / len(winner_confidences)
            self.provisional_number = winner
            self.provisional_confidence = average_confidence
            self.winner_votes = vote_count

            in_roster = winner in active_roster
            fast_roster_lock = (
                in_roster and average_confidence >= BIB_OCR_FAST_LOCK_CONFIDENCE
            )
            stable = fast_roster_lock or (
                vote_count >= BIB_STABILITY_MIN_VOTES
                and average_confidence >= BIB_OCR_STABLE_CONFIDENCE
            )

            if stable:
                self.stable_number = winner
                self.stable_confidence = average_confidence
                self.in_roster = in_roster
                return winner, True, average_confidence

            if self.stable_number is not None:
                self.in_roster = self.stable_number in active_roster
                return self.stable_number, True, self.stable_confidence

            self.in_roster = in_roster
            return winner, False, average_confidence

    def to_dict(self, *, active: bool = True) -> dict[str, Any]:
        """Serialize track state for the local web bridge and tracking page."""
        with self._lock:
            bib_number = self.stable_number or self.provisional_number
            bib_stable = self.stable_number is not None
            bib_confidence = (
                self.stable_confidence if bib_stable else self.provisional_confidence
            )
            last_wall = self.last_seen_wall_ns or self.first_seen_wall_ns
            first_wall = self.first_seen_wall_ns or last_wall
            last_clock = (
                datetime.fromtimestamp(last_wall / 1_000_000_000).strftime("%H:%M:%S.%f")[:-4]
                if last_wall > 0
                else "—"
            )
            first_clock = (
                datetime.fromtimestamp(first_wall / 1_000_000_000).strftime("%H:%M:%S")
                if first_wall > 0
                else "—"
            )
            return {
                "track_id": self.track_id,
                "active": active,
                "is_rider": self.is_rider,
                "bib_number": bib_number,
                "bib_stable": bib_stable,
                "bib_confidence": round(float(bib_confidence), 3),
                "votes": self.winner_votes,
                "required_votes": BIB_STABILITY_MIN_VOTES,
                "observations": len(self.observations),
                "ocr_attempts": self.ocr_attempts,
                "frames_seen": self.frames_seen,
                "best_sharpness": round(max(0.0, float(self.best_sharpness)), 1),
                "has_crop": self.best_crop_jpeg is not None,
                "in_roster": self.in_roster,
                "first_seen_time": first_clock,
                "last_seen_time": last_clock,
                "last_seen_wall_ns": last_wall,
                "person_confidence": round(float(self.last_person_confidence), 3),
            }


class DetectionApplication:
    """Two-stage asynchronous cyclist & back-bib detection pipeline."""

    def __init__(
        self,
        display_slot: LatestDisplaySlot,
        *,
        source: str | int = "camera",
        bridge_host: str = BRIDGE_HOST,
        bridge_port: int = BRIDGE_PORT,
        enable_bridge: bool = True,
        filter_mode: str = DETECTION_FILTER_MODE,
        ocr_engine_preference: str = BIB_OCR_ENGINE,
        ocr_model_profile: str = BIB_OCR_MODEL_PROFILE,
        model_path: Optional[str] = None,
        use_async_ocr: bool = True,
        video_loop: bool = True,
    ) -> None:
        self.display_slot = display_slot
        self.frame_buffer = FrameBuffer()
        self.source_spec = source
        if source == "camera" or source is None:
            self.receiver: Any = CameraReceiver(self.frame_buffer)
        else:
            self.receiver = ReplayVideoSource(
                self.frame_buffer,
                source,
                loop=video_loop,
            )

        self.runtime = RuntimeStats()
        self._stop_event = threading.Event()
        self._worker: Optional[threading.Thread] = None
        self._model = None
        self._ocr_reader = None
        self._ocr_engine_name = "none"
        self._ocr_engine_preference = ocr_engine_preference
        normalized_profile = (ocr_model_profile or BIB_OCR_MODEL_PROFILE).strip().lower()
        self._ocr_model_profile = (
            normalized_profile
            if normalized_profile in {"tiny", "mobile", "small"}
            else BIB_OCR_MODEL_PROFILE
        )
        self._use_async_ocr = bool(use_async_ocr)
        self._async_ocr: Optional[AsyncBibOCRWorker] = None

        self._enable_bridge = bool(enable_bridge)
        self._bridge: Optional[DetectionWebBridge] = (
            DetectionWebBridge(self, host=bridge_host, port=bridge_port)
            if self._enable_bridge
            else None
        )

        self._state_lock = threading.RLock()
        self._bib_history: dict[int, BibTrackHistory] = {}
        self._track_archive: OrderedDict[int, dict[str, Any]] = OrderedDict()
        self._track_crop_archive: OrderedDict[int, bytes] = OrderedDict()
        self._last_ocr_frame_by_track: dict[int, int] = {}
        self._active_track_ids: list[int] = []

        self._config_lock = threading.RLock()
        normalized_filter = (filter_mode or DETECTION_FILTER_MODE).strip().lower()
        self._filter_mode = (
            normalized_filter
            if normalized_filter in {"cyclists_only", "all_persons"}
            else "cyclists_only"
        )
        self._roi_zone: Optional[tuple[float, float, float, float]] = None
        self._show_bib_roi = False
        self._show_bicycles = True
        self._bib_roi_preset = BIB_ROI_PRESET
        self._roster_bibs: set[str] = set()

        self._processed_frame_count = 0
        self._last_person_seen_capture_ns: Optional[int] = None
        self._burst_disconnect_deadline_ns: Optional[int] = None
        self._last_idle_sequence = -1
        self._last_status_change = "Initialisation"
        self._model_path = resolve_model_path(model_path)
        self._yolo_device = resolve_yolo_device(self._model_path, YOLO_DEVICE)
        self._last_logged_processing_signature = ""

    def load_model(self) -> None:
        """Load the YOLO/OpenVINO model before starting video reception."""
        if not self._model_path.exists():
            raise FileNotFoundError(
                "Modèle YOLO introuvable : "
                f"{self._model_path}. Définis CHRONOLIVE_YOLO_MODEL avec son chemin."
            )
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "Le paquet ultralytics n'est pas installé dans cet environnement Python."
            ) from exc

        print(f"Chargement du modèle : {self._model_path}")
        self._model = YOLO(str(self._model_path))
        if self._yolo_device != YOLO_DEVICE:
            print(
                f"Modèle chargé ; périphérique adapté : {self._yolo_device} "
                f"(repli automatique depuis {YOLO_DEVICE} pour ce format de modèle)."
            )
        else:
            print(f"Modèle chargé ; périphérique demandé : {self._yolo_device}")

    def load_ocr_reader(self) -> None:
        """Load the primary OCR engine (RapidOCR by default, EasyOCR fallback)."""
        engine, engine_name = create_ocr_engine(
            preference=self._ocr_engine_preference,
            use_gpu=BIB_OCR_GPU,
            model_profile=self._ocr_model_profile,
        )
        self._ocr_reader = engine
        self._ocr_engine_name = engine_name
        print(f"Lecteur OCR des dossards prêt ({engine_name}).")

    def start(self) -> None:
        if self._model is None:
            raise RuntimeError("load_model() doit être appelé avant start()")
        self._stop_event.clear()

        if self._use_async_ocr and self._ocr_reader is not None:
            engine_name = getattr(self._ocr_reader, "engine_name", self._ocr_engine_name)
            if engine_name == "none":
                engine_name = "custom"
            is_rapidocr = engine_name.lower().startswith("rapidocr")
            num_workers = BIB_OCR_WORKERS if is_rapidocr else 1
            reader_factory = (
                (
                    lambda: create_ocr_engine(
                        preference="rapidocr",
                        use_gpu=BIB_OCR_GPU,
                        model_profile=self._ocr_model_profile,
                    )[0]
                )
                if num_workers > 1
                else None
            )
            self._async_ocr = AsyncBibOCRWorker(
                self._ocr_reader,
                self._on_async_ocr_result,
                engine_name=engine_name,
                num_workers=num_workers,
                reader_factory=reader_factory,
            )
            self._async_ocr.start()

        self.receiver.start()
        if self._bridge is not None:
            self._bridge.start()

        self._worker = threading.Thread(
            target=self._processing_loop,
            name="chronolive-yolo-processing",
            daemon=True,
        )
        self._worker.start()
        self._last_status_change = (
            "Démarré — en attente du S24"
            if isinstance(self.receiver, CameraReceiver)
            else "Démarré — lecture source locale"
        )

    def stop(self) -> None:
        self._stop_event.set()
        self.frame_buffer.wake_all()
        if self._bridge is not None:
            self._bridge.stop()
        self.receiver.stop()
        if self._async_ocr is not None:
            self._async_ocr.stop()
        worker = self._worker
        if worker is not None and worker.is_alive():
            worker.join(timeout=3.0)

    def get_runtime_config(self) -> dict[str, object]:
        with self._config_lock:
            return {
                "filter_mode": self._filter_mode,
                "roi_zone": list(self._roi_zone) if self._roi_zone is not None else None,
                "show_bib_roi": self._show_bib_roi,
                "show_bicycles": self._show_bicycles,
                "bib_roi_preset": self._bib_roi_preset,
                "roster_count": len(self._roster_bibs),
            }

    def update_runtime_config(self, payload: dict[str, Any]) -> dict[str, object]:
        """Update live filtering, ROI corridor, overlay flags, or roster hints."""
        with self._config_lock:
            if "filter_mode" in payload:
                mode = str(payload["filter_mode"]).strip().lower()
                if mode not in {"cyclists_only", "all_persons"}:
                    raise ValueError(
                        "filter_mode doit être 'cyclists_only' ou 'all_persons'"
                    )
                self._filter_mode = mode

            if "roi_zone" in payload:
                raw_zone = payload["roi_zone"]
                if raw_zone is None:
                    self._roi_zone = None
                else:
                    if not isinstance(raw_zone, (list, tuple)) or len(raw_zone) != 4:
                        raise ValueError("roi_zone doit contenir 4 coordonnées [x1, y1, x2, y2]")
                    x1, y1, x2, y2 = (max(0.0, min(1.0, float(v))) for v in raw_zone)
                    nx1, nx2 = min(x1, x2), max(x1, x2)
                    ny1, ny2 = min(y1, y2), max(y1, y2)
                    if (nx2 - nx1) < 0.04 or (ny2 - ny1) < 0.04:
                        raise ValueError("La zone ROI est trop petite")
                    self._roi_zone = (nx1, ny1, nx2, ny2)

            if "show_bib_roi" in payload:
                self._show_bib_roi = bool(payload["show_bib_roi"])

            if "show_bicycles" in payload:
                self._show_bicycles = bool(payload["show_bicycles"])

            if "bib_roi_preset" in payload:
                preset = str(payload["bib_roi_preset"]).strip().lower()
                if preset not in BIB_ROI_PRESETS:
                    raise ValueError("bib_roi_preset invalide")
                self._bib_roi_preset = preset

            if "roster_bibs" in payload:
                raw_bibs = payload["roster_bibs"]
                if isinstance(raw_bibs, (list, tuple, set)):
                    self._roster_bibs = {
                        str(item).strip() for item in raw_bibs if str(item).strip()
                    }

        if payload.get("clear_history"):
            with self._state_lock:
                self._track_archive.clear()
                self._track_crop_archive.clear()

        return self.get_runtime_config()

    def control_playback(self, action: str) -> dict[str, object]:
        """Pause, resume, or restart playback when running from a video source."""
        if not isinstance(self.receiver, ReplayVideoSource):
            return {
                "ok": False,
                "error": "Le contrôle de lecture n'est disponible qu'en mode fichier vidéo.",
            }
        if action == "pause":
            self.receiver.pause()
        elif action == "resume":
            self.receiver.resume()
        elif action == "restart":
            self.receiver.restart()
        else:
            return {"ok": False, "error": f"Action inconnue : {action}"}
        return {"ok": True, "playback": self.receiver.playback_snapshot()}

    def snapshot(self) -> dict[str, object]:
        result: dict[str, object] = {}
        result.update(self.receiver.metrics.snapshot())
        result.update(self.frame_buffer.snapshot())
        result.update(self.runtime.snapshot())
        result.update(self.display_slot.snapshot())
        if self._async_ocr is not None:
            ocr_snap = self._async_ocr.snapshot()
            result.update({
                "ocr_engine": ocr_snap["ocr_engine"],
                "ocr_async_active": ocr_snap["ocr_async_active"],
                "ocr_workers": ocr_snap["ocr_workers"],
                "ocr_queue_depth": ocr_snap["ocr_queue_depth"],
                "ocr_jobs_submitted": ocr_snap["ocr_jobs_submitted"],
                "ocr_jobs_completed": ocr_snap["ocr_jobs_completed"],
                "ocr_jobs_replaced": ocr_snap["ocr_jobs_replaced"],
                "ocr_rec_only_hits": ocr_snap["ocr_rec_only_hits"],
                "avg_ocr_ms": ocr_snap["avg_ocr_ms"],
                "ocr_last_error": ocr_snap["ocr_last_error"],
            })
            if float(ocr_snap["last_ocr_ms"]) > 0.0:
                result["last_ocr_ms"] = ocr_snap["last_ocr_ms"]
            result["ocr_errors"] = int(result.get("ocr_errors", 0)) + int(
                ocr_snap["ocr_errors"]
            )
        else:
            result.update({
                "ocr_engine": self._ocr_engine_name,
                "ocr_async_active": False,
                "ocr_workers": 0,
                "ocr_queue_depth": 0,
                "ocr_jobs_submitted": 0,
                "ocr_jobs_completed": 0,
                "ocr_jobs_replaced": 0,
                "ocr_rec_only_hits": 0,
                "avg_ocr_ms": 0.0,
                "ocr_last_error": "",
            })
        result["model_path"] = str(self._model_path)
        result["model_name"] = self._model_path.name
        result["requested_device"] = self._yolo_device
        result["ocr_engine_preference"] = self._ocr_engine_preference
        result["ocr_model_profile"] = self._ocr_model_profile
        result["processing_status"] = self._last_status_change
        return result

    def web_state_snapshot(self) -> dict[str, Any]:
        """Assemble the full JSON state for ``/api/state`` and ``/api/events``."""
        snap = self.snapshot()
        with self._state_lock:
            active_tracks = [
                self._bib_history[tid].to_dict(active=True)
                for tid in self._active_track_ids
                if tid in self._bib_history
            ]
            # Merge live tracks into archive view (newest first, up to 100 items).
            merged: dict[int, dict[str, Any]] = dict(self._track_archive)
            for tid, history in self._bib_history.items():
                merged[tid] = history.to_dict(active=(tid in self._active_track_ids))

        recent_tracks = sorted(
            merged.values(),
            key=lambda item: (int(item.get("last_seen_wall_ns", 0)), int(item.get("track_id") or 0)),
            reverse=True,
        )[:100]

        playback = (
            self.receiver.playback_snapshot()
            if isinstance(self.receiver, ReplayVideoSource)
            else {
                "source_type": "camera",
                "source_label": "Caméra S24 (WebSocket)",
                "paused": False,
                "loop": False,
                "frame_index": 0,
                "frame_count": 0,
                "video_fps": 0.0,
            }
        )

        # Strip non-JSON dataclass objects if any.
        last_event = snap.get("last_event")
        if last_event is not None and hasattr(last_event, "event_id"):
            snap["last_event"] = {
                "event_id": last_event.event_id,
                "first_sequence": last_event.first_sequence,
                "last_sequence": last_event.last_sequence,
                "frame_count": last_event.frame_count,
                "complete": last_event.complete,
                "reason": last_event.reason,
            }

        return {
            "online": True,
            "telemetry": snap,
            "config": self.get_runtime_config(),
            "playback": playback,
            "active_tracks": active_tracks,
            "recent_tracks": recent_tracks,
            "bridge_port": self._bridge.bound_port if self._bridge is not None else None,
        }

    def get_track_crop_jpeg(self, track_id: int) -> Optional[bytes]:
        """Return the sharpest back-bib crop JPEG stored for ``track_id``."""
        with self._state_lock:
            history = self._bib_history.get(track_id)
            if history is not None and history.best_crop_jpeg is not None:
                return history.best_crop_jpeg
            return self._track_crop_archive.get(track_id)

    def _on_async_ocr_result(
        self,
        job: BibOCRJob,
        observation: BibObservation,
        duration_ms: float,
    ) -> None:
        """Apply Stage 2 OCR result into ``BibTrackHistory`` and runtime metrics."""
        self.runtime.record_async_ocr(duration_ms)
        with self._config_lock:
            roster_bibs = set(self._roster_bibs)

        with self._state_lock:
            history = self._bib_history.get(job.track_id)
            if history is None:
                return
            history.add(
                observation.number,
                observation.confidence,
                job.timestamp_ns,
                roster_bibs=roster_bibs,
            )
            self._save_track_to_archive_locked(job.track_id, history)

    def _save_track_to_archive_locked(
        self,
        track_id: int,
        history: BibTrackHistory,
    ) -> None:
        if not history.is_rider and history.stable_number is None and history.provisional_number is None:
            return
        self._track_archive[track_id] = history.to_dict(active=False)
        self._track_archive.move_to_end(track_id)
        if history.best_crop_jpeg is not None:
            self._track_crop_archive[track_id] = history.best_crop_jpeg
            self._track_crop_archive.move_to_end(track_id)
        while len(self._track_archive) > TRACK_ARCHIVE_MAX_ITEMS:
            oldest_id, _ = self._track_archive.popitem(last=False)
            self._track_crop_archive.pop(oldest_id, None)

    def _processing_loop(self) -> None:
        interval = 1.0 / max(1, IDLE_DETECTION_FPS)
        next_idle_deadline = time.monotonic()

        while not self._stop_event.is_set():
            self._process_connection_events()
            if self.frame_buffer.has_burst:
                packet = self.frame_buffer.get_next_burst_frame(timeout=0.10)
                if packet is None:
                    if (
                        self._burst_disconnect_deadline_ns is not None
                        and time.monotonic_ns() >= self._burst_disconnect_deadline_ns
                    ):
                        self.frame_buffer.stop_burst_accepting(
                            "Délai de reconnexion expiré pendant le burst"
                        )
                        self._burst_disconnect_deadline_ns = None
                        self._last_status_change = (
                            "Délai de reconnexion expiré — finalisation du burst incomplet"
                        )
                    if self.frame_buffer.burst_needs_forced_finish():
                        snapshot = self.frame_buffer.snapshot()
                        last_sequence = int(snapshot.get("burst_last_sequence", -1))
                        summary = self.frame_buffer.finish_burst(
                            last_sequence,
                            forced_incomplete=True,
                        )
                        if summary is not None:
                            self._last_idle_sequence = summary.last_sequence
                            self._last_person_seen_capture_ns = None
                            self._burst_disconnect_deadline_ns = None
                            self._last_status_change = (
                                f"Événement {summary.event_id} incomplet — "
                                f"{summary.frame_count} images traitées"
                            )
                    continue

                processed = self._analyze_packet(packet, mode="BURST")
                if processed is None:
                    continue
                original, annotated, detections = processed

                should_end_burst = False
                if detections:
                    self._last_person_seen_capture_ns = packet.received_monotonic_ns
                elif self._last_person_seen_capture_ns is not None:
                    absence_ns = (
                        packet.received_monotonic_ns
                        - self._last_person_seen_capture_ns
                    )
                    should_end_burst = absence_ns >= int(BURST_GRACE_SECONDS * 1_000_000_000)

                if should_end_burst:
                    summary = self.frame_buffer.finish_burst(packet.sequence_id)
                    if summary is not None:
                        self._last_idle_sequence = summary.last_sequence
                        self._last_person_seen_capture_ns = None
                        self._burst_disconnect_deadline_ns = None
                        self._last_status_change = (
                            f"Événement {summary.event_id} "
                            f"{'terminé' if summary.complete else 'incomplet'} — "
                            f"{summary.frame_count} images"
                        )

                self._publish_display(packet, original, annotated)
                continue

            now = time.monotonic()
            wait_time = next_idle_deadline - now
            if wait_time > 0:
                self._stop_event.wait(wait_time)
                if self._stop_event.is_set():
                    break

            packet = self.frame_buffer.get_idle_candidate(
                after_sequence=self._last_idle_sequence,
                timeout=0.05,
            )
            next_idle_deadline = max(
                next_idle_deadline + interval,
                time.monotonic(),
            )
            if packet is None:
                continue

            skipped = max(0, packet.sequence_id - self._last_idle_sequence - 1)
            self.runtime.record_skipped_idle(skipped)
            processed = self._analyze_packet(packet, mode="SURVEILLANCE")
            if processed is None:
                self.frame_buffer.acknowledge_idle(packet.sequence_id)
                self._last_idle_sequence = packet.sequence_id
                continue
            original, annotated, detections = processed

            if detections:
                start_result = self.frame_buffer.start_burst(packet)
                self._last_person_seen_capture_ns = packet.received_monotonic_ns
                self._burst_disconnect_deadline_ns = None
                self.receiver.notify_burst_started()
                if not self.receiver.metrics.snapshot()["camera_connected"]:
                    disconnect_ns = self.receiver.last_disconnect_ns
                    if disconnect_ns is not None:
                        self._burst_disconnect_deadline_ns = (
                            disconnect_ns
                            + int(RECONNECT_TIMEOUT_SECONDS * 1_000_000_000)
                        )
                if self._burst_disconnect_deadline_ns is not None:
                    self._last_status_change = (
                        f"Burst {start_result['event_id']} déclenché à la frame "
                        f"{packet.sequence_id} — attente reconnexion"
                    )
                else:
                    self._last_status_change = (
                        f"Burst {start_result['event_id']} déclenché à la frame "
                        f"{packet.sequence_id}"
                    )
                self._last_idle_sequence = packet.sequence_id
            else:
                self.frame_buffer.acknowledge_idle(packet.sequence_id)
                self._last_idle_sequence = packet.sequence_id

            self._publish_display(packet, original, annotated)

    def _analyze_packet(
        self,
        packet: FramePacket,
        mode: str,
    ) -> Optional[tuple[object, object, list[dict[str, object]]]]:
        started = time.perf_counter()
        frame = decode_frame(packet)
        if frame is None:
            message = f"JPEG invalide à la séquence {packet.sequence_id}"
            self.runtime.record_decode_error(message)
            if self.frame_buffer.has_burst:
                self.frame_buffer.mark_burst_incomplete(message)
            return None

        self._processed_frame_count += 1
        with self._config_lock:
            filter_mode = self._filter_mode
            roi_zone = self._roi_zone
            show_bib_roi = self._show_bib_roi
            show_bicycles = self._show_bicycles
            bib_roi_preset = self._bib_roi_preset
            roster_bibs = set(self._roster_bibs)

        active_classes = (
            [YOLO_PERSON_CLASS, YOLO_BICYCLE_CLASS]
            if filter_mode == "cyclists_only"
            else [YOLO_PERSON_CLASS]
        )

        detections: list[dict[str, object]] = []
        bicycles: list[dict[str, object]] = []
        yolo_ms = 0.0
        ocr_ms = 0.0
        yolo_started = time.perf_counter()
        img_h, img_w = frame.shape[:2]
        async_active = self._async_ocr is not None and self._async_ocr.is_running

        try:
            results = self._model.track(
                frame,
                persist=True,
                classes=active_classes,
                conf=YOLO_CONFIDENCE,
                imgsz=YOLO_IMAGE_SIZE,
                device=self._yolo_device,
                tracker=YOLO_TRACKER,
                verbose=False,
            )
            yolo_ms = (time.perf_counter() - yolo_started) * 1000.0
            result = results[0]
            boxes = result.boxes
            person_items: list[dict[str, object]] = []
            legacy_no_cls = False

            if boxes is not None and len(boxes) > 0:
                coordinates = boxes.xyxy.cpu().numpy()
                confidences = boxes.conf.cpu().numpy()
                ids = boxes.id.cpu().numpy() if boxes.id is not None else None
                cls_attr = getattr(boxes, "cls", None)
                classes_arr = cls_attr.cpu().numpy() if cls_attr is not None else None
                if classes_arr is None:
                    legacy_no_cls = True

                for index, coordinates_item in enumerate(coordinates):
                    bbox = [float(value) for value in coordinates_item.tolist()]
                    conf_val = float(confidences[index])
                    cls_id = (
                        int(classes_arr[index])
                        if classes_arr is not None
                        else YOLO_PERSON_CLASS
                    )
                    if cls_id == YOLO_BICYCLE_CLASS:
                        bicycles.append({"bbox": bbox, "confidence": conf_val})
                        continue
                    if cls_id != YOLO_PERSON_CLASS:
                        continue

                    if roi_zone is not None:
                        cx_norm = ((bbox[0] + bbox[2]) * 0.5) / max(1.0, float(img_w))
                        cy_norm = ((bbox[1] + bbox[3]) * 0.5) / max(1.0, float(img_h))
                        if not (
                            roi_zone[0] <= cx_norm <= roi_zone[2]
                            and roi_zone[1] <= cy_norm <= roi_zone[3]
                        ):
                            continue

                    track_id = int(ids[index]) if ids is not None else None
                    person_items.append({
                        "bbox": bbox,
                        "track_id": track_id,
                        "confidence": conf_val,
                    })

            associate_riders_and_bicycles(person_items, bicycles)

            timestamp_ns = packet.received_monotonic_ns
            wall_ns = packet.received_wall_time_ns
            active_ids: list[int] = []

            for person in person_items:
                track_id = person["track_id"]
                bbox = person["bbox"]
                person_confidence = float(person["confidence"])
                bike_matched = bool(person.get("bike_matched", False))

                history: Optional[BibTrackHistory] = None
                with self._state_lock:
                    if track_id is not None:
                        history = self._bib_history.get(track_id)
                        if history is None:
                            history = BibTrackHistory(track_id=track_id)
                            self._bib_history[track_id] = history
                        history.touch(
                            timestamp_ns=timestamp_ns,
                            wall_time_ns=wall_ns,
                            bbox=bbox,
                            person_confidence=person_confidence,
                            is_rider_frame=(bike_matched or legacy_no_cls),
                        )
                        latched_rider = history.is_rider
                    else:
                        latched_rider = bike_matched or legacy_no_cls

                is_rider = bool(latched_rider or bike_matched or legacy_no_cls)
                if filter_mode == "cyclists_only" and not is_rider:
                    continue

                if track_id is not None:
                    active_ids.append(track_id)

                crop_bgr, bib_roi_box = extract_bib_roi_with_box(
                    frame,
                    bbox,
                    preset=bib_roi_preset,
                )
                sharpness = compute_sharpness_score(crop_bgr) if crop_bgr is not None else 0.0
                if history is not None and crop_bgr is not None:
                    history.update_best_crop(crop_bgr, sharpness)

                observation = BibObservation(None, 0.0, "")
                locked = history.is_locked_for_ocr() if history is not None else False
                throttle = history.should_throttle_ocr() if history is not None else False
                should_read_ocr = (not locked) and self._should_read_bib(
                    track_id,
                    throttle=throttle,
                )
                allow_sharp = (
                    sharpness >= BIB_OCR_MIN_SHARPNESS
                    or (history is not None and history.ocr_attempts < 2)
                    or not async_active
                )

                if (
                    self._ocr_reader is not None
                    and crop_bgr is not None
                    and should_read_ocr
                    and allow_sharp
                ):
                    if history is not None:
                        history.ocr_attempts += 1

                    if async_active and track_id is not None and self._async_ocr is not None:
                        bbox_area = max(
                            1.0,
                            (bbox[2] - bbox[0]) * (bbox[3] - bbox[1]),
                        )
                        quality_score = sharpness * (1.0 + bbox_area / 20_000.0)
                        needs_confirmation = (
                            history.stable_number is None if history is not None else True
                        )
                        self._async_ocr.submit(
                            BibOCRJob(
                                track_id=track_id,
                                sequence_id=packet.sequence_id,
                                timestamp_ns=timestamp_ns,
                                crop_bgr=crop_bgr.copy(),
                                sharpness=sharpness,
                                bbox_area=bbox_area,
                                quality_score=quality_score,
                                needs_confirmation=needs_confirmation,
                            )
                        )
                    else:
                        ocr_started = time.perf_counter()
                        try:
                            observation = read_bib_from_crop(
                                crop_bgr,
                                self._ocr_reader,
                            )
                        except Exception as exc:
                            self.runtime.record_ocr_error(
                                f"OCR dossard séquence {packet.sequence_id} : "
                                f"{type(exc).__name__}: {exc}"
                            )
                        finally:
                            ocr_ms += (time.perf_counter() - ocr_started) * 1000.0

                if history is not None:
                    if not async_active or track_id is None:
                        bib_number, bib_stable, bib_confidence = history.add(
                            observation.number,
                            observation.confidence,
                            timestamp_ns,
                            roster_bibs=roster_bibs,
                        )
                    else:
                        bib_number, bib_stable, bib_confidence = history.current_state()
                    with self._state_lock:
                        self._save_track_to_archive_locked(track_id, history)
                else:
                    bib_number = observation.number
                    bib_stable = False
                    bib_confidence = observation.confidence

                detections.append({
                    "bbox": bbox,
                    "track_id": track_id,
                    "confidence": person_confidence,
                    "is_rider": is_rider,
                    "bike_matched": bike_matched,
                    "bicycle_bbox": person.get("bicycle_bbox"),
                    "bib_roi_box": bib_roi_box,
                    "bib_number": bib_number,
                    "bib_stable": bib_stable,
                    "bib_confidence": bib_confidence,
                    "raw_bib_number": observation.number,
                    "raw_bib_confidence": observation.confidence,
                })

            with self._state_lock:
                self._active_track_ids = active_ids
            self._prune_bib_history(packet.received_monotonic_ns)

            annotated = draw_detections(
                frame,
                detections,
                roi_zone=roi_zone,
                show_bib_roi=show_bib_roi,
                show_bicycles=show_bicycles,
                bicycles=bicycles,
            )
            self.runtime.clear_error()
            self._last_logged_processing_signature = ""
        except Exception as exc:
            yolo_ms = (time.perf_counter() - yolo_started) * 1000.0
            signature = f"{type(exc).__name__}: {exc}"
            message = (
                f"Échec du traitement à la séquence {packet.sequence_id} : "
                f"{signature}"
            )
            self.runtime.record_processing_error(message)
            if self.frame_buffer.has_burst:
                self.frame_buffer.mark_burst_incomplete(message)
            if signature != self._last_logged_processing_signature:
                traceback.print_exc()
                self._last_logged_processing_signature = signature
            annotated = (
                draw_detections(
                    frame,
                    detections,
                    roi_zone=roi_zone,
                    show_bib_roi=show_bib_roi,
                    show_bicycles=show_bicycles,
                    bicycles=bicycles,
                )
                if detections
                else frame.copy()
            )

        total_ms = (time.perf_counter() - started) * 1000.0
        latency_ms = max(
            0.0,
            (time.monotonic_ns() - packet.received_monotonic_ns) / 1_000_000.0,
        )
        self.runtime.record_result(
            packet=packet,
            mode=mode,
            yolo_ms=yolo_ms,
            ocr_ms=ocr_ms,
            total_processing_ms=total_ms,
            latency_ms=latency_ms,
            detections=detections,
            resolution=(int(frame.shape[1]), int(frame.shape[0])),
            bicycle_count=len(bicycles),
        )
        return frame, annotated, detections

    def _should_read_bib(
        self,
        track_id: Optional[int],
        *,
        throttle: bool = False,
    ) -> bool:
        """Cadence OCR per Track ID (relaxed once strongly confirmed)."""
        frame_index = self._processed_frame_count
        interval = (
            BIB_OCR_CONFIRMED_INTERVAL_FRAMES
            if throttle
            else BIB_OCR_INTERVAL_FRAMES
        )
        if track_id is None:
            return (frame_index - 1) % interval == 0

        last_frame = self._last_ocr_frame_by_track.get(track_id)
        if last_frame is None or frame_index - last_frame >= interval:
            self._last_ocr_frame_by_track[track_id] = frame_index
            return True
        return False

    def _prune_bib_history(self, now_ns: int) -> None:
        expiry_ns = 30_000_000_000
        with self._state_lock:
            stale_ids = [
                track_id
                for track_id, history in self._bib_history.items()
                if history.last_seen_ns and now_ns - history.last_seen_ns > expiry_ns
            ]
            for track_id in stale_ids:
                history = self._bib_history.pop(track_id, None)
                self._last_ocr_frame_by_track.pop(track_id, None)
                if history is not None:
                    self._save_track_to_archive_locked(track_id, history)

    def _process_connection_events(self) -> None:
        """Monitor disconnections during a burst and enforce reconnect timeout."""
        while True:
            try:
                connected, event_time_ns = self.receiver.connection_events.get_nowait()
            except queue.Empty:
                break

            if connected:
                deadline_ns = self._burst_disconnect_deadline_ns
                if deadline_ns is None:
                    continue
                if event_time_ns <= deadline_ns:
                    self._burst_disconnect_deadline_ns = None
                    self._last_status_change = (
                        "Caméra reconnectée — reprise du burst ; la coupure peut "
                        "avoir laissé des images manquantes"
                    )
                else:
                    self.frame_buffer.stop_burst_accepting(
                        "Délai de reconnexion expiré pendant le burst"
                    )
                    self._burst_disconnect_deadline_ns = None
                    self._last_status_change = (
                        "Burst interrompu : reconnexion arrivée après le délai maximal"
                    )
                continue

            if not self.frame_buffer.has_burst:
                continue
            self._burst_disconnect_deadline_ns = (
                event_time_ns + int(RECONNECT_TIMEOUT_SECONDS * 1_000_000_000)
            )
            self._last_status_change = (
                f"Caméra déconnectée pendant le burst — attente de reconnexion "
                f"({RECONNECT_TIMEOUT_SECONDS:.0f} s maximum)"
            )

    def _publish_display(
        self,
        packet: FramePacket,
        original: object,
        annotated: object,
    ) -> None:
        self.display_slot.publish(DisplayFrame(
            sequence_id=packet.sequence_id,
            received_wall_time_ns=packet.received_wall_time_ns,
            original_bgr=original,
            annotated_bgr=annotated,
        ))


def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ChronoLive — détection temps réel des coureurs et dossards dorsaux",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Exécute la détection sans fenêtre Tkinter (pilotage via /detection).",
    )
    parser.add_argument(
        "--source",
        default="camera",
        help="Source vidéo : 'camera' (WebSocket S24), index webcam (ex: 0) ou chemin vidéo.",
    )
    parser.add_argument(
        "--bridge-host",
        default=BRIDGE_HOST,
        help=f"Hôte du pont HTTP local (défaut : {BRIDGE_HOST}).",
    )
    parser.add_argument(
        "--bridge-port",
        type=int,
        default=BRIDGE_PORT,
        help=f"Port du pont HTTP local (défaut : {BRIDGE_PORT}).",
    )
    parser.add_argument(
        "--no-bridge",
        action="store_true",
        help="Désactive le pont HTTP local.",
    )
    parser.add_argument(
        "--filter-mode",
        choices=["cyclists_only", "all_persons"],
        default=DETECTION_FILTER_MODE,
        help="Filtrage : cyclistes uniquement (personne+vélo) ou toutes les personnes.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Modèle YOLO à charger (nom dans detection/models/ ou chemin explicite).",
    )
    parser.add_argument(
        "--ocr-engine",
        choices=["auto", "rapidocr", "easyocr"],
        default=BIB_OCR_ENGINE,
        help="Moteur OCR des dossards.",
    )
    parser.add_argument(
        "--ocr-model-profile",
        choices=["tiny", "mobile", "small"],
        default=BIB_OCR_MODEL_PROFILE,
        help="Profil de modèle RapidOCR (tiny, mobile ou small).",
    )
    parser.add_argument(
        "--no-loop",
        action="store_true",
        help="Ne pas boucler la lecture d'un fichier vidéo.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = _parse_args(argv)
    display_slot = LatestDisplaySlot()
    application = DetectionApplication(
        display_slot,
        source=args.source,
        bridge_host=args.bridge_host,
        bridge_port=args.bridge_port,
        enable_bridge=not args.no_bridge,
        filter_mode=args.filter_mode,
        ocr_engine_preference=args.ocr_engine,
        ocr_model_profile=args.ocr_model_profile,
        model_path=args.model,
        video_loop=not args.no_loop,
    )
    try:
        application.load_model()
        application.load_ocr_reader()
    except Exception as exc:
        print(f"Impossible de démarrer ChronoLive Détection : {exc}", flush=True)
        return 2

    try:
        application.start()
    except Exception as exc:
        print(f"Impossible de lancer la source vidéo : {exc}", flush=True)
        application.stop()
        return 2

    if args.headless:
        print(
            f"Détection active en mode headless (pont http://{args.bridge_host}:{args.bridge_port}).",
            flush=True,
        )
        try:
            while True:
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
        finally:
            application.stop()
        return 0

    from apercu_pc import ApercuPC

    print("Détection active. Fermer la fenêtre pour arrêter le module.", flush=True)
    try:
        window = ApercuPC(
            display_slot=display_slot,
            status_provider=application.snapshot,
            on_close=application.stop,
        )
        window.run()
    finally:
        application.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
