"""Real-time non-blocking streaming worker wrapping BibCapturePipeline."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime
import threading
import time
from typing import Any, Callable, Optional
import uuid

from vision.sources import AndroidWebSocketSource, BoundedDropOldestQueue, OpenCVFrameSource
from vision.types import BackendStatus, BibReadEvent, BibSide

TrackEventCallback = Callable[..., None]


def _percentile(values: deque[float] | list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    idx = (len(ordered) - 1) * (float(q) / 100.0)
    lo = int(idx)
    hi = min(len(ordered) - 1, lo + 1)
    frac = idx - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _mean(values: deque[float] | list[float]) -> float:
    if not values:
        return 0.0
    return float(sum(values) / len(values))


@dataclass
class VisionWorkerConfig:
    """Runtime configuration for a single ``VisionWorker`` streaming session."""

    session_id: str = ""
    source_type: str = "camera_ws"  # "camera_ws" | "webcam" | "rtsp" | "video"
    source_value: str = ""
    detector_backend: str = "yolo26n_openvino"
    ocr_backend: str = "rapidocr_openvino"
    bib_side: BibSide = "auto"
    finish_line_y: Optional[float] = None
    roi_zone: Optional[tuple[float, float, float, float]] = None
    start_list: Optional[set[str]] = None
    track_buffer: int = 15
    queue_maxsize: int = 4
    loop_video: bool = False
    pace_video: bool = True
    anchor_wall_dt: Optional[datetime] = None
    show_bib_roi: bool = False
    camera_host: str = "0.0.0.0"
    camera_port: int = 8765

    def __post_init__(self) -> None:
        if not self.session_id:
            self.session_id = f"sess_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"


class VisionWorker:
    """Background inference worker fed by a bounded drop-oldest frame queue.

    Supports live backend lazy loading with graceful ``unavailable`` reporting,
    mandatory warmup before timing live frames, live emission on confirmation or
    line crossing, track-expiry flushing, EOF/stop flushing, hot configuration
    updates, and on-demand MJPEG rendering.
    """

    def __init__(
        self,
        config: VisionWorkerConfig,
        *,
        on_track_event: Optional[TrackEventCallback] = None,
        on_state_change: Optional[Callable[[], None]] = None,
        detector: Any = None,
        ocr_backend: Any = None,
        frame_source: Any = None,
    ) -> None:
        self.config = config
        self._on_track_event = on_track_event
        self._on_state_change = on_state_change
        self._injected_detector = detector
        self._injected_ocr = ocr_backend
        self._injected_source = frame_source

        self._lock = threading.RLock()
        self._frame_cond = threading.Condition()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self.frame_queue = BoundedDropOldestQueue(maxsize=config.queue_maxsize)
        self._frame_source: Any = None
        self._pipeline: Any = None
        self._detector: Any = None
        self._ocr: Any = None

        self._state: str = "idle"  # idle | starting | running | unavailable | completed | stopped | error
        self._last_error: str = ""
        self._warmup_ms: float = 0.0
        self._warmup_called: bool = False
        self._detector_status: Optional[BackendStatus] = None
        self._ocr_status: Optional[BackendStatus] = None

        self._det_ms: deque[float] = deque(maxlen=120)
        self._ocr_ms: deque[float] = deque(maxlen=120)
        self._e2e_ms: deque[float] = deque(maxlen=120)
        self._infer_times: deque[float] = deque()
        self._frames_processed: int = 0
        self._ocr_calls: int = 0
        self._sharpness_skips: int = 0
        self._active_tracks: list[dict[str, Any]] = []
        self._resolution: tuple[int, int] = (0, 0)

        self._emitted_sigs: dict[int, tuple[Any, ...]] = {}
        self._finalized_ids: set[int] = set()

        self._latest_raw_bgr: Any = None
        self._latest_annotated_bgr: Any = None
        self._latest_frame_seq: int = 0
        self._anchor_wall_dt: datetime = config.anchor_wall_dt or datetime.now()

    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._state in {"starting", "running"}

    def _set_state(self, state: str, error: str = "") -> None:
        with self._lock:
            self._state = state
            if error:
                self._last_error = error
        if self._on_state_change is not None:
            try:
                self._on_state_change()
            except Exception:
                pass

    def start(self) -> None:
        """Launch the background vision worker thread (non-blocking)."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._state = "starting"
            self._last_error = ""
            self._thread = threading.Thread(
                target=self._run,
                name=f"chronolive-vision-{self.config.session_id[:12]}",
                daemon=True,
            )
            self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        """Request clean shutdown, draining track flush before returning."""
        self._stop_event.set()
        self.frame_queue.close()
        src = self._frame_source
        if src is not None:
            try:
                src.stop()
            except Exception:
                pass
        thread = self._thread
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=timeout)
        with self._frame_cond:
            self._frame_cond.notify_all()

    def control_playback(self, action: str) -> dict[str, Any]:
        """Forward pause/resume/restart commands when using a video replay source."""
        src = self._frame_source
        if src is None or not hasattr(src, action):
            return {
                "ok": False,
                "error": "Le contrôle de lecture n'est disponible qu'en mode fichier vidéo.",
            }
        if action not in {"pause", "resume", "restart"}:
            return {"ok": False, "error": f"Action de lecture inconnue : {action}"}
        getattr(src, action)()
        if action == "restart":
            with self._lock:
                self._emitted_sigs.clear()
                self._finalized_ids.clear()
                if self._pipeline is not None:
                    self._pipeline.reset()
        return {"ok": True, "playback": src.playback_snapshot()}

    def update_live_config(
        self,
        *,
        bib_side: Optional[BibSide] = None,
        finish_line_y: Any = ...,
        roi_zone: Any = ...,
        start_list: Any = ...,
        show_bib_roi: Optional[bool] = None,
    ) -> None:
        """Hot-update runtime vision parameters without restarting the camera."""
        with self._lock:
            if bib_side is not None and bib_side in {"auto", "left", "center", "right"}:
                self.config.bib_side = bib_side
                if self._detector is not None and hasattr(self._detector, "bib_side"):
                    self._detector.bib_side = bib_side
                if self._pipeline is not None:
                    self._pipeline.bib_side = bib_side
            if finish_line_y is not ...:
                self.config.finish_line_y = (
                    float(finish_line_y) if finish_line_y is not None else None
                )
                if self._pipeline is not None and hasattr(self._pipeline.consensus, "set_finish_line_y"):
                    self._pipeline.consensus.set_finish_line_y(self.config.finish_line_y)
            if roi_zone is not ...:
                self.config.roi_zone = tuple(roi_zone) if roi_zone is not None else None  # type: ignore[assignment]
            if start_list is not ...:
                self.config.start_list = set(start_list) if start_list is not None else None
                if self._pipeline is not None and hasattr(self._pipeline.consensus, "set_start_list"):
                    self._pipeline.consensus.set_start_list(self.config.start_list)
            if show_bib_roi is not None:
                self.config.show_bib_roi = bool(show_bib_roi)

    def _filter_detections_by_roi(self, detections: list[Any], frame_w: int, frame_h: int) -> list[Any]:
        with self._lock:
            roi = self.config.roi_zone
        if roi is None or frame_w <= 0 or frame_h <= 0:
            return detections
        x1 = roi[0] * frame_w
        y1 = roi[1] * frame_h
        x2 = roi[2] * frame_w
        y2 = roi[3] * frame_h
        kept: list[Any] = []
        for det in detections:
            box = det.rider_bbox if getattr(det, "rider_bbox", None) is not None else det.bbox
            cx, cy = box.center
            if x1 <= cx <= x2 and y1 <= cy <= y2:
                kept.append(det)
        return kept

    def _load_backends(self) -> tuple[bool, Optional[str]]:
        if self._injected_detector is not None:
            self._detector = self._injected_detector
            if hasattr(self._detector, "load"):
                st = self._detector.load()
                if isinstance(st, BackendStatus):
                    self._detector_status = st
                    if st.status != "available":
                        return False, st.reason or f"Detector {self.config.detector_backend} unavailable"
            else:
                self._detector_status = BackendStatus(
                    name=getattr(self._detector, "name", self.config.detector_backend),
                    kind="detector",
                    status="available",
                    device="cpu",
                    runtime=getattr(self._detector, "runtime", "custom"),
                    license=getattr(self._detector, "license", "custom"),
                )
        else:
            from vision.detectors import create_detector  # noqa: PLC0415

            det = create_detector(self.config.detector_backend, bib_side=self.config.bib_side)
            st = det.load()
            self._detector_status = st
            if st.status != "available":
                return False, f"Détecteur '{self.config.detector_backend}' indisponible : {st.reason}"
            self._detector = det

        if self._injected_ocr is not None:
            self._ocr = self._injected_ocr
            if hasattr(self._ocr, "load"):
                st = self._ocr.load()
                if isinstance(st, BackendStatus):
                    self._ocr_status = st
                    if st.status != "available":
                        return False, st.reason or f"OCR {self.config.ocr_backend} unavailable"
            else:
                self._ocr_status = BackendStatus(
                    name=getattr(self._ocr, "name", self.config.ocr_backend),
                    kind="ocr",
                    status="available",
                    device="cpu",
                    runtime=getattr(self._ocr, "runtime", "custom"),
                    license=getattr(self._ocr, "license", "custom"),
                )
        else:
            from vision.ocr import create_ocr_backend  # noqa: PLC0415

            ocr = create_ocr_backend(self.config.ocr_backend)
            st = ocr.load()
            self._ocr_status = st
            if st.status != "available":
                return False, f"OCR '{self.config.ocr_backend}' indisponible : {st.reason}"
            self._ocr = ocr

        return True, None

    def _run_warmup(self) -> float:
        total_ms = 0.0
        t0 = time.perf_counter()
        if hasattr(self._detector, "warmup"):
            try:
                self._detector.warmup(shape=(720, 1280, 3), iterations=2)
            except Exception:
                pass
        if hasattr(self._ocr, "warmup"):
            try:
                self._ocr.warmup(shape=(64, 128, 3), iterations=2)
            except Exception:
                pass
        total_ms = (time.perf_counter() - t0) * 1000.0
        with self._lock:
            self._warmup_ms = float(total_ms)
            self._warmup_called = True
        return total_ms

    def _build_frame_source(self) -> Any:
        if self._injected_source is not None:
            return self._injected_source
        stype = self.config.source_type.strip().lower()
        if stype == "camera_ws":
            return AndroidWebSocketSource(
                self.frame_queue,
                host=self.config.camera_host,
                port=self.config.camera_port,
                anchor_wall_dt=self.config.anchor_wall_dt,
            )
        return OpenCVFrameSource(
            self.frame_queue,
            source_type=stype,
            source_value=self.config.source_value,
            loop=self.config.loop_video,
            pace_realtime=self.config.pace_video,
            anchor_wall_dt=self.config.anchor_wall_dt,
        )

    def _emit_track_event(self, track_id: int, *, is_final: bool) -> None:
        if self._on_track_event is None or self._pipeline is None:
            return
        if track_id in self._finalized_ids:
            return
        consensus = self._pipeline.consensus
        if not consensus.has_track(track_id):
            return

        ev: BibReadEvent = consensus.get_event(track_id)
        if not is_final:
            should_emit = (ev.status == "confirmed") or (ev.crossing_ts_s is not None)
            if not should_emit:
                return
            sig = (
                ev.status,
                ev.bib_number,
                ev.votes_count,
                round(ev.confidence, 3),
                round(ev.weighted_agreement, 3),
                ev.crossing_frame,
            )
            if self._emitted_sigs.get(track_id) == sig:
                return
            self._emitted_sigs[track_id] = sig
        else:
            self._finalized_ids.add(track_id)

        top_crops = consensus.get_top_crops(track_id, k=5)
        try:
            self._on_track_event(
                self.config.session_id,
                ev,
                top_crops,
                is_final=is_final,
                anchor_wall_dt=self._anchor_wall_dt,
            )
        except Exception:
            pass

    def _render_annotated_frame(self, frame_bgr: Any, tracks: list[dict[str, Any]]) -> Any:
        try:
            import cv2  # noqa: PLC0415
        except ImportError:
            return frame_bgr

        canvas = frame_bgr.copy()
        h, w = canvas.shape[:2]
        with self._lock:
            finish_line_y = self.config.finish_line_y
            roi = self.config.roi_zone
            show_bib_roi = self.config.show_bib_roi

        if roi is not None:
            rx1, ry1 = int(roi[0] * w), int(roi[1] * h)
            rx2, ry2 = int(roi[2] * w), int(roi[3] * h)
            cv2.rectangle(canvas, (rx1, ry1), (rx2, ry2), (245, 158, 11), 2)

        if finish_line_y is not None:
            line_px = int(round(finish_line_y * h)) if (0.0 < finish_line_y <= 1.0) else int(round(finish_line_y))
            line_px = max(0, min(h - 1, line_px))
            cv2.line(canvas, (0, line_px), (w - 1, line_px), (11, 158, 245), 3)
            cv2.putText(
                canvas,
                "LIGNE D'ARRIVEE",
                (14, max(22, line_px - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.62,
                (11, 158, 245),
                2,
                cv2.LINE_AA,
            )

        consensus = self._pipeline.consensus if self._pipeline is not None else None
        for tr in tracks:
            tid = int(tr["track_id"])
            x1, y1, x2, y2 = tr["rider_bbox"]
            ev = consensus.get_event(tid) if consensus is not None else None
            if ev is not None and ev.status == "confirmed":
                color = (105, 150, 5)  # emerald BGR
            elif ev is not None and ev.bib_number:
                color = (6, 119, 217)  # amber BGR
            else:
                color = (130, 120, 110)

            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
            if show_bib_roi:
                bx1, by1, bx2, by2 = tr["bib_bbox"]
                cv2.rectangle(canvas, (bx1, by1), (bx2, by2), (0, 215, 255), 2)

            label = f"#{tid}"
            if ev is not None and ev.bib_number:
                prefix = "D" if ev.status == "confirmed" else "D?"
                label = f"{prefix} {ev.bib_number} ({int(round(ev.confidence * 100))}%)"
            elif ev is not None:
                label = f"#{tid} ..."

            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
            ly = max(th + 8, y1)
            cv2.rectangle(canvas, (x1, ly - th - 8), (x1 + tw + 10, ly), color, -1)
            cv2.putText(
                canvas,
                label,
                (x1 + 5, ly - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.58,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        return canvas

    def _run(self) -> None:
        eof_completed = False
        try:
            ok, reason = self._load_backends()
            if not ok:
                self._set_state("unavailable", reason or "Backends vision indisponibles.")
                return

            self._run_warmup()

            from vision.consensus import TrackConsensus  # noqa: PLC0415
            from vision.pipeline import BibCapturePipeline  # noqa: PLC0415
            from vision.preprocess import PreprocessConfig, SharpnessGate  # noqa: PLC0415
            from vision.tracking import ByteTrackTracker  # noqa: PLC0415

            consensus = TrackConsensus(
                start_list=self.config.start_list,
                finish_line_y=self.config.finish_line_y,
            )
            self._pipeline = BibCapturePipeline(
                detector=self._detector,
                ocr_backend=self._ocr,
                tracker=ByteTrackTracker(track_buffer=self.config.track_buffer),
                sharpness_gate=SharpnessGate(),
                preprocess_config=PreprocessConfig(),
                consensus=consensus,
                bib_side=self.config.bib_side,
                detection_filter=self._filter_detections_by_roi,
            )

            self._frame_source = self._build_frame_source()
            self._frame_source.start()
            if hasattr(self._frame_source, "anchor_wall_dt"):
                self._anchor_wall_dt = self._frame_source.anchor_wall_dt

            self._set_state("running")

            while not self._stop_event.is_set():
                env = self.frame_queue.get(timeout=0.2)
                if env is None:
                    if self.frame_queue.is_eof and self.frame_queue.qsize == 0:
                        eof_completed = True
                        break
                    continue

                if hasattr(self._frame_source, "anchor_wall_dt"):
                    self._anchor_wall_dt = self._frame_source.anchor_wall_dt

                rec = self._pipeline.process_frame(env.frame_bgr, env.frame_idx, env.timestamp_s)

                now_mono = time.monotonic()
                h, w = env.frame_bgr.shape[:2]
                active_cards: list[dict[str, Any]] = []
                for tr in rec["tracks"]:
                    tid = int(tr["track_id"])
                    ev = self._pipeline.consensus.get_event(tid)
                    active_cards.append({
                        "track_id": tid,
                        "bib_number": ev.bib_number,
                        "status": ev.status,
                        "confidence": round(float(ev.confidence), 3),
                        "votes_count": ev.votes_count,
                        "weighted_agreement": round(float(ev.weighted_agreement), 3),
                        "in_start_list": ev.in_start_list,
                        "crossing_ts_s": ev.crossing_ts_s,
                        "best_sharpness": round(float(ev.best_sharpness), 1),
                    })
                    self._emit_track_event(tid, is_final=False)

                for expired_tid in rec.get("expired_track_ids", []):
                    self._emit_track_event(int(expired_tid), is_final=True)

                annotated = self._render_annotated_frame(env.frame_bgr, rec["tracks"])

                with self._lock:
                    self._det_ms.append(float(rec["det_ms"]))
                    for oms in rec["ocr_ms_list"]:
                        self._ocr_ms.append(float(oms))
                    self._e2e_ms.append(float(rec["e2e_ms"]))
                    self._frames_processed += 1
                    self._ocr_calls += int(rec["ocr_calls"])
                    self._sharpness_skips += int(rec["sharpness_skips"])
                    self._active_tracks = active_cards
                    self._resolution = (int(w), int(h))
                    self._infer_times.append(now_mono)
                    while self._infer_times and now_mono - self._infer_times[0] > 2.0:
                        self._infer_times.popleft()

                with self._frame_cond:
                    self._latest_raw_bgr = env.frame_bgr
                    self._latest_annotated_bgr = annotated
                    self._latest_frame_seq += 1
                    self._frame_cond.notify_all()

        except Exception as exc:
            self._set_state("error", f"{type(exc).__name__}: {exc}")
        finally:
            if self._pipeline is not None:
                for tid in self._pipeline.consensus.get_all_track_ids():
                    self._emit_track_event(int(tid), is_final=True)
            if self._frame_source is not None:
                try:
                    self._frame_source.stop()
                except Exception:
                    pass
            if self._detector is not None and hasattr(self._detector, "close"):
                try:
                    self._detector.close()
                except Exception:
                    pass
            if self._ocr is not None and hasattr(self._ocr, "close"):
                try:
                    self._ocr.close()
                except Exception:
                    pass
            with self._lock:
                cur_state = self._state
            if cur_state not in {"unavailable", "error"}:
                self._set_state("completed" if eof_completed else "stopped")
            with self._frame_cond:
                self._frame_cond.notify_all()

    def wait_for_frame(self, last_seq: int, timeout: float = 0.25) -> int:
        """Wait until a newer MJPEG frame is available or timeout expires."""
        with self._frame_cond:
            if self._latest_frame_seq == last_seq and self.is_running:
                self._frame_cond.wait(timeout=timeout)
            return self._latest_frame_seq

    def get_latest_jpeg(self, annotated: bool = True, quality: int = 75) -> Optional[bytes]:
        """Encode the latest raw or annotated frame as JPEG on demand."""
        with self._frame_cond:
            img = self._latest_annotated_bgr if annotated else self._latest_raw_bgr
            if img is None:
                return None
            frame_copy = img.copy()
        try:
            import cv2  # noqa: PLC0415

            ok, encoded = cv2.imencode(".jpg", frame_copy, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
            return encoded.tobytes() if ok else None
        except Exception:
            return None

    def snapshot(self) -> dict[str, Any]:
        """Return thread-safe worker telemetry, backend statuses, and active tracks."""
        now_mono = time.monotonic()
        with self._lock:
            recent = [ts for ts in self._infer_times if now_mono - ts <= 1.0]
            src_snap = (
                self._frame_source.playback_snapshot()
                if self._frame_source is not None and hasattr(self._frame_source, "playback_snapshot")
                else {}
            )
            cam_connected = bool(
                self._frame_source is not None and getattr(self._frame_source, "is_connected", False)
            )
            src_err = str(getattr(self._frame_source, "last_error", "") or "")

            def _status_dict(st: Optional[BackendStatus]) -> Optional[dict[str, Any]]:
                if st is None:
                    return None
                return {
                    "name": st.name,
                    "kind": st.kind,
                    "status": st.status,
                    "device": st.device,
                    "runtime": st.runtime,
                    "license": st.license,
                    "reason": st.reason,
                    "cold_start_ms": round(st.cold_start_ms, 1) if st.cold_start_ms is not None else None,
                }

            return {
                "state": self._state,
                "running": self._state in {"starting", "running"},
                "session_id": self.config.session_id,
                "source_type": self.config.source_type,
                "detector_backend": self.config.detector_backend,
                "ocr_backend": self.config.ocr_backend,
                "bib_side": self.config.bib_side,
                "finish_line_y": self.config.finish_line_y,
                "roi_zone": list(self.config.roi_zone) if self.config.roi_zone is not None else None,
                "show_bib_roi": self.config.show_bib_roi,
                "camera_connected": cam_connected,
                "last_error": self._last_error or src_err,
                "warmup_ms": round(self._warmup_ms, 1),
                "warmup_called": self._warmup_called,
                "detector_status": _status_dict(self._detector_status),
                "ocr_status": _status_dict(self._ocr_status),
                "capture_fps": float(src_snap.get("capture_fps", 0.0)),
                "inference_fps": float(len(recent)),
                "det_p50_ms": round(_percentile(self._det_ms, 50), 1),
                "det_p95_ms": round(_percentile(self._det_ms, 95), 1),
                "ocr_p50_ms": round(_percentile(self._ocr_ms, 50), 1),
                "ocr_p95_ms": round(_percentile(self._ocr_ms, 95), 1),
                "e2e_p50_ms": round(_percentile(self._e2e_ms, 50), 1),
                "e2e_p95_ms": round(_percentile(self._e2e_ms, 95), 1),
                "e2e_mean_ms": round(_mean(self._e2e_ms), 1),
                "frames_processed": self._frames_processed,
                "ocr_calls": self._ocr_calls,
                "sharpness_skips": self._sharpness_skips,
                "queue_depth": self.frame_queue.qsize,
                "queue_maxsize": self.frame_queue.maxsize,
                "frames_dropped": self.frame_queue.dropped_count,
                "resolution": (
                    f"{self._resolution[0]} × {self._resolution[1]}"
                    if self._resolution[0] > 0 and self._resolution[1] > 0
                    else str(src_snap.get("resolution", "—"))
                ),
                "playback": src_snap,
                "active_tracks": list(self._active_tracks),
            }
