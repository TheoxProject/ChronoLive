"""Optional ChronoLive module for real-time finish-line bib capture & commissaire review.

Strictly lazy regarding ML/CV libraries: never imports torch, ultralytics, rfdetr,
openvino, onnxruntime, rapidocr, cv2, numpy, scipy, or websockets at import time.
"""

from __future__ import annotations

import atexit
from datetime import datetime
import json
import os
import socket
import threading
import time
from typing import Any, Optional

from flask import (
    Blueprint,
    Response,
    jsonify,
    render_template,
    request,
    stream_with_context,
    url_for,
)

from core import ModuleSpec
from database import Session, base_est_initialisee
from models import Course
from vision.availability import probe_vision_environment
from vision.review import CONFIRMATION_MODES, CommissaireReviewEngine, REASON_BADGE_LABELS_FR

CAMERA_HOST = os.getenv("CHRONOLIVE_CAMERA_HOST", "0.0.0.0")
CAMERA_PORT = int(os.getenv("CHRONOLIVE_CAMERA_PORT", "8765"))


def _get_lan_ip() -> str:
    """Discover the primary local LAN IPv4 address for Android S24 WebSocket setup."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("10.255.255.255", 1))
            ip = sock.getsockname()[0]
            if ip and not ip.startswith("127."):
                return str(ip)
    except OSError:
        pass
    return "127.0.0.1"


def _parse_replay_anchor(raw_time: str) -> Optional[datetime]:
    """Parse an optional ``HH:MM[:SS]`` clock anchor onto today's/active race date."""
    cleaned = (raw_time or "").strip()
    if not cleaned:
        return None
    for fmt in ("%H:%M:%S.%f", "%H:%M:%S", "%H:%M"):
        try:
            parsed_t = datetime.strptime(cleaned, fmt).time()
            base_date = datetime.now().date()
            if base_est_initialisee():
                s = Session()
                try:
                    course = s.query(Course).first()
                    if course is not None and course.date is not None:
                        base_date = course.date
                finally:
                    s.close()
            return datetime.combine(base_date, parsed_t)
        except ValueError:
            continue
    raise ValueError("Heure de référence vidéo invalide (format attendu : HH:MM:SS).")


class VisionService:
    """Coordinates the lazy in-process VisionWorker and CommissaireReviewEngine."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._event_cond = threading.Condition()
        self._worker: Any = None
        self._last_start_params: dict[str, Any] = {}
        self.review = CommissaireReviewEngine(
            on_change=self._notify_sse,
            frame_lookup=self._lookup_ring_frame,
        )

    def _lookup_ring_frame(self, frame_idx: int) -> Optional[bytes]:
        worker = self.get_worker()
        if worker is None or not hasattr(worker, "get_ring_frame_jpeg"):
            return None
        return worker.get_ring_frame_jpeg(int(frame_idx))

    def _notify_sse(self) -> None:
        with self._event_cond:
            self._event_cond.notify_all()

    def wait_for_update(self, timeout: float = 0.5) -> None:
        with self._event_cond:
            self._event_cond.wait(timeout=timeout)

    def get_worker(self) -> Any:
        with self._lock:
            return self._worker

    def start_worker(
        self,
        *,
        source_type: str = "camera_ws",
        source_value: str = "",
        detector_backend: Optional[str] = None,
        ocr_backend: Optional[str] = None,
        device: Optional[str] = None,
        detector_device: Optional[str] = None,
        ocr_device: Optional[str] = None,
        bib_side: Optional[str] = None,
        loop_video: bool = False,
        pace_video: bool = True,
        replay_start_time: str = "",
        anchor_wall_dt: Optional[datetime] = None,
        show_bib_roi: bool = False,
        buffer_mode: Optional[str] = None,
        # Optional dependency injection for offline tests
        detector: Any = None,
        ocr_engine: Any = None,
        frame_source: Any = None,
    ) -> dict[str, Any]:
        """Validate configuration and start the non-blocking background VisionWorker."""
        from vision.worker import VisionWorker, VisionWorkerConfig  # noqa: PLC0415

        stype = (source_type or "camera_ws").strip().lower()
        if stype == "camera":
            stype = "camera_ws"
        if stype not in {"camera_ws", "webcam", "rtsp", "video"}:
            raise ValueError(f"Source vidéo inconnue : {source_type}")

        sval = str(source_value or "").strip().strip('"')
        if stype == "video" and frame_source is None:
            if not sval:
                raise ValueError("Veuillez indiquer le chemin du fichier vidéo MP4.")
        elif stype == "rtsp" and frame_source is None:
            if not sval:
                raise ValueError("Veuillez indiquer l'URL RTSP / HTTP du flux vidéo.")
        elif stype == "webcam":
            sval = sval or "0"

        settings = self.review.get_settings()
        if detector_backend or ocr_backend or device or detector_device or ocr_device or bib_side:
            patch: dict[str, Any] = {}
            if detector_backend:
                patch["detector_backend"] = detector_backend
            if ocr_backend:
                patch["ocr_backend"] = ocr_backend
            if device:
                patch["device"] = device
            if detector_device:
                patch["detector_device"] = detector_device
            if ocr_device:
                patch["ocr_device"] = ocr_device
            if bib_side:
                patch["bib_side"] = bib_side
            settings = self.review.update_settings(patch)

        resolved_anchor = anchor_wall_dt or _parse_replay_anchor(replay_start_time)
        roster = self.review.load_race_roster()
        start_list = set(roster.keys()) if roster else None
        roi_raw = settings.get("roi_zone")
        roi_tuple = tuple(roi_raw) if isinstance(roi_raw, list) and len(roi_raw) == 4 else None
        fl_raw = settings.get("finish_line")
        fl_tuple = (
            ((float(fl_raw[0][0]), float(fl_raw[0][1])), (float(fl_raw[1][0]), float(fl_raw[1][1])))
            if isinstance(fl_raw, list) and len(fl_raw) == 2
            else None
        )

        self.stop_worker()

        cfg = VisionWorkerConfig(
            source_type=stype,
            source_value=sval,
            detector_backend=str(settings["detector_backend"]),
            ocr_backend=str(settings["ocr_backend"]),
            detector_device=settings.get("detector_device", settings.get("device", "auto")),  # type: ignore[arg-type]
            ocr_device=settings.get("ocr_device", settings.get("device", "auto")),  # type: ignore[arg-type]
            bib_side=settings["bib_side"],  # type: ignore[arg-type]
            finish_line_y=settings.get("finish_line_y"),
            finish_line=fl_tuple,
            crossing_direction=settings.get("crossing_direction", "any"),  # type: ignore[arg-type]
            roi_zone=roi_tuple,  # type: ignore[arg-type]
            start_list=start_list,
            loop_video=bool(loop_video),
            pace_video=bool(pace_video),
            anchor_wall_dt=resolved_anchor,
            show_bib_roi=bool(show_bib_roi),
            enable_text_det_fallback=bool(settings.get("enable_text_det_fallback", True)),
            camera_host=CAMERA_HOST,
            camera_port=CAMERA_PORT,
            buffer_mode=(buffer_mode or "motion_lossless"),  # type: ignore[arg-type]
        )

        worker = VisionWorker(
            cfg,
            on_track_event=self.review.handle_track_event,
            on_state_change=self._notify_sse,
            detector=detector,
            ocr_backend=ocr_engine,
            frame_source=frame_source,
        )

        with self._lock:
            self._worker = worker
            self._last_start_params = {
                "source_type": stype,
                "source_value": sval,
                "loop_video": bool(loop_video),
                "pace_video": bool(pace_video),
                "replay_start_time": replay_start_time,
                "show_bib_roi": bool(show_bib_roi),
                "buffer_mode": buffer_mode,
            }

        worker.start()
        self._notify_sse()
        return {"ok": True, "worker": worker.snapshot()}

    def restart_worker(self, **overrides: Any) -> dict[str, Any]:
        """Stop the current worker and restart it with updated parameters."""
        with self._lock:
            params = dict(self._last_start_params)
        params.update({k: v for k, v in overrides.items() if v is not None})
        return self.start_worker(**params)

    def stop_worker(self) -> dict[str, Any]:
        """Stop any running background VisionWorker and flush remaining tracks."""
        with self._lock:
            worker = self._worker
        if worker is None:
            return {"ok": True, "was_running": False}
        worker.stop()
        self._notify_sse()
        return {"ok": True, "was_running": True, "worker": worker.snapshot()}

    def sync_live_settings(self, settings: dict[str, Any]) -> None:
        """Push hot-updated settings (bib_side, finish_line_y, roi_zone, start_list) to live worker."""
        with self._lock:
            worker = self._worker
        if worker is None or not worker.is_running:
            return
        roster = self.review.load_race_roster()
        start_list = set(roster.keys()) if roster else None
        roi_raw = settings.get("roi_zone")
        roi_tuple = tuple(roi_raw) if isinstance(roi_raw, list) and len(roi_raw) == 4 else None
        fl_raw = settings.get("finish_line")
        fl_tuple = (
            ((float(fl_raw[0][0]), float(fl_raw[0][1])), (float(fl_raw[1][0]), float(fl_raw[1][1])))
            if isinstance(fl_raw, list) and len(fl_raw) == 2
            else None
        )
        worker.update_live_config(
            bib_side=settings.get("bib_side"),
            finish_line_y=settings.get("finish_line_y"),
            finish_line=fl_tuple,
            crossing_direction=settings.get("crossing_direction", "any"),
            roi_zone=roi_tuple,
            start_list=start_list,
            enable_text_det_fallback=bool(settings.get("enable_text_det_fallback", True)),
        )
        self._notify_sse()

    def build_payload(self) -> dict[str, Any]:
        """Build the full JSON supervision payload for ``/detection/data`` and SSE."""
        with self._lock:
            worker = self._worker
        worker_snap = (
            worker.snapshot()
            if worker is not None
            else {
                "state": "idle",
                "running": False,
                "session_id": None,
                "camera_connected": False,
                "device": "auto",
                "detector_device": "auto",
                "ocr_device": "auto",
                "active_detector_device": "—",
                "active_ocr_device": "—",
                "active_device": "—",
                "stream_paused": False,
                "bib_loc_stats": {},
                "active_tracks": [],
                "playback": {},
                "buffer_mode": "motion_lossless",
                "burst_state": "idle",
                "burst_lag_s": 0.0,
                "protocol_version": "—",
                "clock_sync_synced": False,
                "clock_sync_rtt_ms": None,
                "ring_buffer_frames": 0,
                "ring_buffer_mb": 0.0,
                "last_error": "",
            }
        )
        settings = self.review.get_settings()
        env = probe_vision_environment()
        race_loaded = base_est_initialisee()
        course = _get_active_course_info() if race_loaded else None
        roster = self.review.load_race_roster() if race_loaded else {}
        review_queue = self.review.get_review_queue()
        audit_history = self.review.get_audit_history(limit=100)

        return {
            "online": bool(worker_snap.get("running")),
            "vision_env": env,
            "worker": worker_snap,
            "settings": settings,
            "race_loaded": race_loaded,
            "course": course,
            "roster_count": len(roster),
            "roster_preview": {
                bib: {
                    "rider_name": f"{info['prenom']} {info['nom']}".strip(),
                    "categorie": info["categorie"],
                    "statut": info["statut"],
                }
                for bib, info in list(roster.items())[:500]
            },
            "review_queue": review_queue,
            "pending_review_count": len(review_queue),
            "audit_history": audit_history,
            "revision": self.review.revision,
            "auto_timing_active": settings["confirmation_mode"] != "manual_only",
            "reason_labels_map": REASON_BADGE_LABELS_FR,
            "lan_ip": _get_lan_ip(),
            "camera_port": CAMERA_PORT,
            "horodatage": datetime.now().strftime("%H:%M:%S"),
        }


def _get_active_course_info() -> dict[str, Any] | None:
    if not base_est_initialisee():
        return None
    session = Session()
    try:
        course = session.query(Course).first()
        if course is None:
            return None
        return {
            "nom": course.nom,
            "lieu": course.lieu,
            "date": course.date.strftime("%d/%m/%Y") if course.date else None,
            "type_course": course.type_course,
        }
    except Exception:
        return None
    finally:
        session.close()


_service = VisionService()
atexit.register(_service.stop_worker)


detection_live_bp = Blueprint(
    "detection_live",
    __name__,
)


@detection_live_bp.route("/detection")
def detection_page():
    """Render the Vision & Keyboard-First Commissaire Review Cockpit (private port only)."""
    race_loaded = base_est_initialisee()
    course = _get_active_course_info() if race_loaded else None
    env = probe_vision_environment()
    settings = _service.review.get_settings()
    return render_template(
        "detection.html",
        race_loaded=race_loaded,
        course=course,
        back_url=url_for("dashboard.dashboard") if race_loaded else url_for("accueil"),
        back_label="← Retour au Dashboard" if race_loaded else "← Retour aux courses",
        chrono_url=url_for("chronometrage.chronometrage") if race_loaded else None,
        vision_env=env,
        settings=settings,
        confirmation_modes=CONFIRMATION_MODES,
        lan_ip=_get_lan_ip(),
        camera_port=CAMERA_PORT,
    )


@detection_live_bp.route("/detection/data")
def detection_data():
    """Return full live vision telemetry, backend availability, review queue, and audit log."""
    return jsonify(_service.build_payload())


@detection_live_bp.route("/detection/events")
def detection_events():
    """Stream live vision & review updates over SSE (private port only)."""

    @stream_with_context
    def generate():
        try:
            while True:
                payload = _service.build_payload()
                yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
                _service.wait_for_update(timeout=0.4 if payload["online"] else 1.5)
        except GeneratorExit:
            return

    return Response(
        generate(),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@detection_live_bp.route("/detection/stream/<string:mode>")
def detection_stream(mode: str):
    """Serve live annotated or raw MJPEG frames directly from the active VisionWorker."""
    if mode not in {"annotated", "raw"}:
        return jsonify({"ok": False, "error": "Mode de flux invalide."}), 404
    worker = _service.get_worker()
    if worker is None or not worker.is_running:
        return jsonify({"ok": False, "error": "Flux vidéo indisponible (moteur arrêté)."}), 503

    annotated = mode == "annotated"

    @stream_with_context
    def generate():
        last_seq = -1
        while True:
            cur_worker = _service.get_worker()
            if cur_worker is None or not cur_worker.is_running:
                break
            next_seq = cur_worker.wait_for_frame(last_seq, timeout=0.25)
            if next_seq == last_seq:
                continue
            last_seq = next_seq
            jpeg = cur_worker.get_latest_jpeg(annotated=annotated, quality=75)
            if not jpeg:
                continue
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n"
                + f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
                + jpeg
                + b"\r\n"
            )
            time.sleep(0.04)

    return Response(
        generate(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


@detection_live_bp.route("/detection/crops/<string:session_id>/<int:track_id>/<int:index>.jpg")
def detection_crop_image(session_id: str, track_id: int, index: int):
    """Serve a persisted top-5 sharpest bib crop thumbnail JPEG."""
    if "/" in session_id or "\\" in session_id or ".." in session_id:
        return ("Identifiant de session invalide", 400)
    jpeg = _service.review.get_crop_jpeg(session_id, track_id, index)
    if jpeg is None:
        return ("Miniature introuvable", 404)
    return Response(
        jpeg,
        mimetype="image/jpeg",
        headers={"Cache-Control": "no-store"},
    )


@detection_live_bp.route("/detection/ring/frame/<int:frame_idx>.jpg")
def detection_ring_frame(frame_idx: int):
    """Serve a buffered 60 FPS raw frame JPEG from the rolling ring buffer (private port only)."""
    worker = _service.get_worker()
    if worker is None or not hasattr(worker, "get_ring_frame_jpeg"):
        return ("Image hors tampon", 404)
    jpeg = worker.get_ring_frame_jpeg(frame_idx)
    if jpeg is None:
        return ("Image introuvable dans le tampon circulaire", 404)
    return Response(
        jpeg,
        mimetype="image/jpeg",
        headers={"Cache-Control": "no-store"},
    )


@detection_live_bp.route("/detection/ring/window/<int:center_frame_idx>")
def detection_ring_window(center_frame_idx: int):
    """Return chronological metadata for buffered scrub frames around ``center_frame_idx``."""
    worker = _service.get_worker()
    raw_radius = request.args.get("radius", "30")
    try:
        radius = max(1, min(300, int(raw_radius)))
    except ValueError:
        return jsonify({"ok": False, "error": "Paramètre radius invalide."}), 400
    frames = (
        worker.get_ring_window(center_frame_idx, radius=radius)
        if (worker is not None and hasattr(worker, "get_ring_window"))
        else []
    )
    return jsonify({
        "ok": True,
        "center_frame_idx": int(center_frame_idx),
        "radius": radius,
        "frames": frames,
    })


@detection_live_bp.route("/detection/worker/start", methods=["POST"])
def detection_worker_start():
    """Start the background VisionWorker for live camera or MP4 replay."""
    body = request.get_json(silent=True) or {}
    try:
        result = _service.start_worker(
            source_type=str(body.get("source_type", "camera_ws")),
            source_value=str(body.get("source_value") or body.get("video_path") or body.get("webcam_index") or ""),
            detector_backend=body.get("detector_backend"),
            ocr_backend=body.get("ocr_backend"),
            device=body.get("device"),
            detector_device=body.get("detector_device"),
            ocr_device=body.get("ocr_device"),
            bib_side=body.get("bib_side"),
            loop_video=bool(body.get("loop_video", False)),
            pace_video=bool(body.get("pace_video", True)),
            replay_start_time=str(body.get("replay_start_time", "")),
            show_bib_roi=bool(body.get("show_bib_roi", False)),
            buffer_mode=body.get("buffer_mode"),
        )
    except (FileNotFoundError, ValueError) as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 500
    return jsonify(result)


@detection_live_bp.route("/detection/worker/restart", methods=["POST"])
def detection_worker_restart():
    """Restart the VisionWorker with updated source or backend selections."""
    body = request.get_json(silent=True) or {}
    overrides = {
        key: body[key]
        for key in (
            "source_type",
            "source_value",
            "detector_backend",
            "ocr_backend",
            "device",
            "detector_device",
            "ocr_device",
            "bib_side",
            "loop_video",
            "replay_start_time",
            "show_bib_roi",
            "buffer_mode",
        )
        if key in body
    }
    try:
        return jsonify(_service.restart_worker(**overrides))
    except (FileNotFoundError, ValueError) as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 500


@detection_live_bp.route("/detection/worker/stop", methods=["POST"])
def detection_worker_stop():
    """Stop the running VisionWorker and flush remaining unfinalized tracks."""
    return jsonify(_service.stop_worker())


@detection_live_bp.route("/detection/playback", methods=["POST"])
def detection_playback():
    """Control pause/resume/restart on MP4 replay sources."""
    body = request.get_json(silent=True) or {}
    action = str(body.get("action", "")).strip().lower()
    worker = _service.get_worker()
    if worker is None:
        return jsonify({"ok": False, "error": "Moteur vision arrêté."}), 400
    result = worker.control_playback(action)
    return jsonify(result), (200 if result.get("ok") else 400)


@detection_live_bp.route("/detection/settings", methods=["POST"])
@detection_live_bp.route("/detection/config", methods=["POST"])
def detection_settings():
    """Persist vision/confirmation settings and hot-apply to any live worker without restart."""
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return jsonify({"ok": False, "error": "Corps JSON attendu."}), 400

    if body.get("clear_history"):
        removed = _service.review.clear_pending()
        return jsonify({"ok": True, "removed": removed, "settings": _service.review.get_settings()})

    try:
        settings = _service.review.update_settings(body)
        _service.sync_live_settings(settings)
        worker = _service.get_worker()
        if worker is not None and "show_bib_roi" in body:
            worker.update_live_config(show_bib_roi=bool(body["show_bib_roi"]))
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400

    return jsonify({
        "ok": True,
        "settings": settings,
        "auto_timing_active": settings["confirmation_mode"] != "manual_only",
    })


@detection_live_bp.route("/detection/review/<int:detection_id>/accept", methods=["POST"])
def detection_review_accept(detection_id: int):
    """Accept a pending detection (optionally choosing a candidate chip bib)."""
    body = request.get_json(silent=True) or {}
    bib = body.get("bib")
    try:
        record = _service.review.accept_detection(detection_id, bib_override=bib)
        return jsonify({"ok": True, "detection": record})
    except KeyError:
        return jsonify({"ok": False, "error": "Détection introuvable."}), 404
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400


@detection_live_bp.route("/detection/review/<int:detection_id>/override", methods=["POST"])
def detection_review_override(detection_id: int):
    """Override a detection's bib number and record the official arrival at the locked time."""
    body = request.get_json(silent=True) or {}
    bib = str(body.get("bib", "")).strip()
    try:
        record = _service.review.override_detection(detection_id, bib)
        return jsonify({"ok": True, "detection": record})
    except KeyError:
        return jsonify({"ok": False, "error": "Détection introuvable."}), 404
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400


@detection_live_bp.route("/detection/review/<int:detection_id>/pending_arrival", methods=["POST"])
def detection_review_pending_arrival(detection_id: int):
    """Fallback for unlisted/unready riders: create an unassociated Arrivee at locked time."""
    try:
        record = _service.review.save_pending_arrival(detection_id)
        return jsonify({"ok": True, "detection": record})
    except KeyError:
        return jsonify({"ok": False, "error": "Détection introuvable."}), 404
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400


@detection_live_bp.route("/detection/review/<int:detection_id>/dismiss", methods=["POST"])
def detection_review_dismiss(detection_id: int):
    """Dismiss a detection from the review queue (retaining it in the audit trail)."""
    try:
        record = _service.review.dismiss_detection(detection_id)
        return jsonify({"ok": True, "detection": record})
    except KeyError:
        return jsonify({"ok": False, "error": "Détection introuvable."}), 404
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400


@detection_live_bp.route("/detection/review/<int:detection_id>/revert", methods=["POST"])
def detection_review_revert(detection_id: int):
    """Revert any decided detection (including auto_accepted) back to pending_review."""
    try:
        record = _service.review.revert_detection(detection_id)
        return jsonify({"ok": True, "detection": record})
    except KeyError:
        return jsonify({"ok": False, "error": "Détection introuvable."}), 404
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400


@detection_live_bp.route("/detection/review/<int:detection_id>/relock_timestamp", methods=["POST"])
def detection_review_relock_timestamp(detection_id: int):
    """Atomically re-lock a detection's crossing timestamp from the 60 FPS scrubber."""
    body = request.get_json(silent=True) or {}
    ts_iso = body.get("timestamp_iso")
    frame_idx = body.get("frame_idx")
    try:
        parsed_fidx = int(frame_idx) if frame_idx is not None else None
        record = _service.review.relock_timestamp(
            detection_id,
            ts_iso,
            frame_idx=parsed_fidx,
        )
        return jsonify({"ok": True, "detection": record})
    except KeyError:
        return jsonify({"ok": False, "error": "Détection introuvable."}), 404
    except (TypeError, ValueError) as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400


@detection_live_bp.route("/detection/review/undo", methods=["POST"])
def detection_review_undo():
    """Undo the most recent commissaire or auto_accepted decision."""
    try:
        record = _service.review.undo_last()
    except ValueError as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    if record is None:
        return jsonify({"ok": False, "error": "Aucune action à annuler."}), 404
    return jsonify({"ok": True, "detection": record})


def _get_detection_status() -> dict[str, Any]:
    """Expose vision status and pending review metrics to /controle and /chronometrage."""
    worker = _service.get_worker()
    worker_snap = worker.snapshot() if worker is not None else {}
    settings = _service.review.get_settings()
    return {
        "worker_state": worker_snap.get("state", "idle"),
        "running": bool(worker_snap.get("running", False)),
        "camera_connected": bool(worker_snap.get("camera_connected", False)),
        "active_tracks": len(worker_snap.get("active_tracks", [])),
        "detector_backend": settings["detector_backend"],
        "ocr_backend": settings["ocr_backend"],
        "confirmation_mode": settings["confirmation_mode"],
        "auto_timing_active": settings["confirmation_mode"] != "manual_only",
        "pending_review_count": _service.review.count_pending_review(),
    }


def _on_detection_disable() -> None:
    """Cleanly stop any active VisionWorker when module is put in standby from /controle."""
    _service.stop_worker()


MODULE_SPEC = ModuleSpec(
    name="detection_live",
    blueprint=detection_live_bp,
    required=False,
    nav_label="Détection",
    nav_endpoint="detection_live.detection_page",
    nav_order=45,
    public_endpoints=frozenset(),
    capabilities=frozenset({"detection_tracking", "auto_timing"}),
    get_status=_get_detection_status,
    on_disable=_on_detection_disable,
    display_name="Détection & Validation IA",
    description=(
        "Détection temps réel des dossards (YOLO / RF-DETR + RapidOCR / PARSeq), "
        "suivi ByteTrack, horodatage de ligne et file de validation commissaire."
    ),
    icon="camera",
    allow_without_race=True,
)
