"""Optional ChronoLive module for live rider & back-bib tracking supervision.

Strictly decoupled from ML libraries: never imports ultralytics, easyocr,
openvino, rapidocr_onnxruntime, or cv2. Communicates over localhost HTTP/MJPEG/SSE
with the standalone ``detection/`` worker process.
"""

from __future__ import annotations

import atexit
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any

from flask import (
    Blueprint,
    Response,
    jsonify,
    render_template,
    request,
    stream_with_context,
    url_for,
)

from config import BASE_DIR
from core import ModuleSpec
from database import Session, base_est_initialisee
from models import Coureur, Course

BRIDGE_HOST = os.getenv("CHRONOLIVE_DETECTION_BRIDGE_HOST", "127.0.0.1")
BRIDGE_PORT = int(os.getenv("CHRONOLIVE_DETECTION_BRIDGE_PORT", "8766"))
CAMERA_PORT = int(os.getenv("CHRONOLIVE_CAMERA_PORT", "8765"))
DETECTION_SCRIPT = BASE_DIR / "detection" / "detection_coureur.py"
MODELS_DIR = BASE_DIR / "detection" / "models"
DEFAULT_YOLO_MODEL_ENV = os.getenv("CHRONOLIVE_YOLO_MODEL", "yolo26s_openvino_model")

OCR_PRESETS: tuple[dict[str, str], ...] = (
    {
        "id": "auto",
        "label": "Auto (RapidOCR tiny → EasyOCR)",
        "engine": "auto",
        "profile": "tiny",
    },
    {
        "id": "rapidocr:tiny",
        "label": "RapidOCR · tiny (rapide)",
        "engine": "rapidocr",
        "profile": "tiny",
    },
    {
        "id": "rapidocr:mobile",
        "label": "RapidOCR · mobile (équilibré)",
        "engine": "rapidocr",
        "profile": "mobile",
    },
    {
        "id": "rapidocr:small",
        "label": "RapidOCR · small (précis)",
        "engine": "rapidocr",
        "profile": "small",
    },
    {
        "id": "easyocr",
        "label": "EasyOCR",
        "engine": "easyocr",
        "profile": "tiny",
    },
)
_OCR_PRESETS_BY_ID: dict[str, dict[str, str]] = {
    preset["id"]: preset for preset in OCR_PRESETS
}
_VALID_OCR_PROFILES = frozenset({"tiny", "mobile", "small"})
_MODEL_FORMAT_RANK = {"openvino": 0, "pt": 1, "onnx": 2}


def _discover_yolo_models(models_dir: Path | None = None) -> list[dict[str, str]]:
    """Scan ``detection/models/`` for OpenVINO directories, ``.pt``, and ``.onnx`` models."""
    target_dir = models_dir if models_dir is not None else MODELS_DIR
    if not target_dir.exists() or not target_dir.is_dir():
        return []

    discovered: list[dict[str, str]] = []
    try:
        entries = list(target_dir.iterdir())
    except OSError:
        return []

    for entry in entries:
        try:
            if entry.is_dir():
                if any(entry.glob("*.xml")):
                    base_name = entry.name
                    if base_name.lower().endswith("_openvino_model"):
                        base_name = base_name[: -len("_openvino_model")]
                    discovered.append({
                        "id": entry.name,
                        "name": base_name,
                        "format": "openvino",
                        "label": f"{base_name} · OpenVINO",
                        "short_label": f"{base_name} (OpenVINO)",
                    })
                continue

            if not entry.is_file():
                continue

            suffix = entry.suffix.lower()
            if suffix == ".pt":
                discovered.append({
                    "id": entry.name,
                    "name": entry.stem,
                    "format": "pt",
                    "label": f"{entry.stem} · PyTorch (.pt)",
                    "short_label": f"{entry.stem} (.pt)",
                })
            elif suffix == ".onnx":
                discovered.append({
                    "id": entry.name,
                    "name": entry.stem,
                    "format": "onnx",
                    "label": f"{entry.stem} · ONNX (.onnx)",
                    "short_label": f"{entry.stem} (.onnx)",
                })
        except OSError:
            continue

    discovered.sort(
        key=lambda item: (
            _MODEL_FORMAT_RANK.get(item["format"], 99),
            item["id"].lower(),
        )
    )
    return discovered


def _resolve_default_yolo_model(available: list[dict[str, str]]) -> str:
    """Resolve the default YOLO model ID from environment or discovered models."""
    configured = os.getenv("CHRONOLIVE_YOLO_MODEL", DEFAULT_YOLO_MODEL_ENV).strip()
    if not available:
        return configured
    available_ids = {item["id"] for item in available}
    if configured in available_ids:
        return configured
    configured_name = Path(configured).name
    if configured_name in available_ids:
        return configured_name
    return available[0]["id"]


def _validate_yolo_model_choice(
    requested: str,
    available: list[dict[str, str]],
) -> str:
    """Validate that a requested YOLO model resides directly in ``detection/models/``."""
    cleaned = (requested or "").strip()
    if not cleaned:
        return _resolve_default_yolo_model(available) if available else ""
    if "/" in cleaned or "\\" in cleaned or ".." in cleaned or Path(cleaned).name != cleaned:
        raise ValueError("Modèle YOLO introuvable dans detection/models/.")
    available_ids = {item["id"] for item in available}
    if cleaned not in available_ids:
        raise ValueError("Modèle YOLO introuvable dans detection/models/.")
    return cleaned


def _parse_ocr_preset(
    ocr_preset: str = "",
    ocr_engine: str = "auto",
    ocr_model_profile: str = "tiny",
) -> tuple[str, str, str]:
    """Normalize a unified OCR preset (or legacy engine/profile) into ``(preset_id, engine, profile)``."""
    raw_preset = (ocr_preset or "").strip().lower()
    if raw_preset in _OCR_PRESETS_BY_ID:
        preset = _OCR_PRESETS_BY_ID[raw_preset]
        return preset["id"], preset["engine"], preset["profile"]

    raw_profile = (ocr_model_profile or "tiny").strip().lower()
    profile = raw_profile if raw_profile in _VALID_OCR_PROFILES else "tiny"
    candidate_engine = raw_preset if raw_preset in {"rapidocr", "easyocr", "auto"} else (ocr_engine or "auto").strip().lower()

    if candidate_engine == "rapidocr":
        preset_id = f"rapidocr:{profile}"
        preset = _OCR_PRESETS_BY_ID[preset_id]
        return preset["id"], preset["engine"], preset["profile"]
    if candidate_engine == "easyocr":
        preset = _OCR_PRESETS_BY_ID["easyocr"]
        return preset["id"], preset["engine"], preset["profile"]

    preset = _OCR_PRESETS_BY_ID["auto"]
    return preset["id"], preset["engine"], preset["profile"]


def _get_default_ocr_preset() -> str:
    """Resolve the default unified OCR preset from environment variables."""
    env_engine = os.getenv("CHRONOLIVE_BIB_OCR_ENGINE", "auto")
    env_profile = os.getenv("CHRONOLIVE_BIB_OCR_MODEL_PROFILE", "tiny")
    preset_id, _engine, _profile = _parse_ocr_preset(
        ocr_engine=env_engine,
        ocr_model_profile=env_profile,
    )
    return preset_id


def _bridge_url(path: str) -> str:
    return f"http://{BRIDGE_HOST}:{BRIDGE_PORT}{path}"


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


class DetectionWorkerManager:
    """Manages an optional headless ``detection/detection_coureur.py`` subprocess."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._lifecycle_lock = threading.RLock()
        self._process: subprocess.Popen[str] | None = None
        self._logs: deque[str] = deque(maxlen=80)
        self._last_error = ""
        self._started_at: float | None = None
        self._source_type = "camera"
        self._source_value = "camera"
        self._video_path = ""
        self._webcam_index = "0"
        self._filter_mode = "cyclists_only"
        self._yolo_model = ""
        self._ocr_preset = "auto"
        self._ocr_engine = "auto"
        self._ocr_model_profile = "tiny"

    def _append_log(self, line: str) -> None:
        cleaned = line.rstrip("\r\n")
        if not cleaned:
            return
        with self._lock:
            self._logs.append(cleaned)

    def _reader_loop(self, proc: subprocess.Popen[str]) -> None:
        stream = proc.stdout
        if stream is None:
            return
        try:
            for line in stream:
                self._append_log(line)
        except Exception:
            pass
        finally:
            code = proc.poll()
            with self._lock:
                if self._process is proc and code is not None and code != 0:
                    self._last_error = (
                        f"Le processus de détection s'est arrêté (code {code})."
                    )

    def start(
        self,
        *,
        source_type: str = "camera",
        video_path: str = "",
        webcam_index: str = "0",
        filter_mode: str = "cyclists_only",
        yolo_model: str = "",
        ocr_preset: str = "",
        ocr_engine: str = "auto",
        ocr_model_profile: str = "tiny",
    ) -> dict[str, Any]:
        """Start the headless detection worker if not already running."""
        with self._lifecycle_lock:
            with self._lock:
                if self._process is not None and self._process.poll() is None:
                    return {
                        "ok": True,
                        "already_running": True,
                        "status": self.status(),
                    }

            if not DETECTION_SCRIPT.exists():
                raise FileNotFoundError(
                    f"Script de détection introuvable : {DETECTION_SCRIPT}"
                )

            normalized_type = (source_type or "camera").strip().lower()
            cleaned_path = video_path.strip().strip('"')
            cleaned_webcam = (webcam_index or "0").strip()
            if normalized_type == "video":
                if not cleaned_path:
                    raise ValueError("Veuillez indiquer le chemin du fichier vidéo.")
                candidate = Path(cleaned_path).expanduser()
                if not candidate.exists():
                    raise FileNotFoundError(f"Fichier vidéo introuvable : {candidate}")
                source_arg = str(candidate)
            elif normalized_type == "webcam":
                if not cleaned_webcam.isdigit():
                    raise ValueError("L'index webcam doit être un entier (ex. 0).")
                source_arg = cleaned_webcam
            elif normalized_type == "camera":
                source_arg = "camera"
            else:
                raise ValueError(f"Source inconnue : {source_type}")

            if filter_mode not in {"cyclists_only", "all_persons"}:
                filter_mode = "cyclists_only"

            available_models = _discover_yolo_models()
            resolved_yolo_model = _validate_yolo_model_choice(yolo_model, available_models)
            preset_id, resolved_ocr_engine, resolved_ocr_profile = _parse_ocr_preset(
                ocr_preset=ocr_preset,
                ocr_engine=ocr_engine,
                ocr_model_profile=ocr_model_profile,
            )

            cmd = [
                sys.executable,
                str(DETECTION_SCRIPT),
                "--headless",
                "--source",
                source_arg,
                "--bridge-host",
                BRIDGE_HOST,
                "--bridge-port",
                str(BRIDGE_PORT),
                "--filter-mode",
                filter_mode,
                "--ocr-engine",
                resolved_ocr_engine,
                "--ocr-model-profile",
                resolved_ocr_profile,
            ]
            if resolved_yolo_model:
                cmd.extend(["--model", resolved_yolo_model])

            with self._lock:
                self._logs.clear()
                self._last_error = ""
                self._source_type = normalized_type
                self._source_value = source_arg
                self._video_path = cleaned_path if normalized_type == "video" else ""
                self._webcam_index = cleaned_webcam
                self._filter_mode = filter_mode
                self._yolo_model = resolved_yolo_model
                self._ocr_preset = preset_id
                self._ocr_engine = resolved_ocr_engine
                self._ocr_model_profile = resolved_ocr_profile

            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            proc = subprocess.Popen(
                cmd,
                cwd=str(BASE_DIR),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
            )
            with self._lock:
                self._process = proc
                self._started_at = time.monotonic()

            reader = threading.Thread(
                target=self._reader_loop,
                args=(proc,),
                name="chronolive-detection-worker-log",
                daemon=True,
            )
            reader.start()

            return {
                "ok": True,
                "already_running": False,
                "status": self.status(),
            }

    def restart(
        self,
        *,
        source_type: str | None = None,
        video_path: str | None = None,
        webcam_index: str | None = None,
        filter_mode: str | None = None,
        yolo_model: str | None = None,
        ocr_preset: str | None = None,
        ocr_engine: str | None = None,
        ocr_model_profile: str | None = None,
    ) -> dict[str, Any]:
        """Stop the managed worker cleanly and restart it with updated parameters."""
        with self._lifecycle_lock:
            with self._lock:
                target_source_type = self._source_type if source_type is None else source_type
                target_video_path = self._video_path if video_path is None else video_path
                target_webcam_index = self._webcam_index if webcam_index is None else webcam_index
                target_filter_mode = self._filter_mode if filter_mode is None else filter_mode
                target_yolo_model = self._yolo_model if yolo_model is None else yolo_model
                target_ocr_preset = self._ocr_preset if ocr_preset is None else ocr_preset
                target_ocr_engine = self._ocr_engine if ocr_engine is None else ocr_engine
                target_ocr_profile = (
                    self._ocr_model_profile
                    if ocr_model_profile is None
                    else ocr_model_profile
                )

            # Validate requested model and source before terminating the running worker.
            available_models = _discover_yolo_models()
            validated_yolo_model = _validate_yolo_model_choice(
                target_yolo_model,
                available_models,
            )
            preset_id, resolved_ocr_engine, resolved_ocr_profile = _parse_ocr_preset(
                ocr_preset=target_ocr_preset,
                ocr_engine=target_ocr_engine,
                ocr_model_profile=target_ocr_profile,
            )

            self.stop()
            return self.start(
                source_type=target_source_type,
                video_path=target_video_path,
                webcam_index=target_webcam_index,
                filter_mode=target_filter_mode,
                yolo_model=validated_yolo_model,
                ocr_preset=preset_id,
                ocr_engine=resolved_ocr_engine,
                ocr_model_profile=resolved_ocr_profile,
            )

    def stop(self) -> dict[str, Any]:
        """Terminate the managed detection subprocess cleanly."""
        with self._lifecycle_lock:
            with self._lock:
                proc = self._process
                if proc is None:
                    return {"ok": True, "was_running": False, "status": self.status()}

            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=4.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2.0)

            with self._lock:
                if self._process is proc:
                    self._process = None
                self._started_at = None

            return {"ok": True, "was_running": True, "status": self.status()}

    def status(self) -> dict[str, Any]:
        """Return managed subprocess state and captured log lines."""
        with self._lock:
            proc = self._process
            running = proc is not None and proc.poll() is None
            exit_code = None if proc is None else proc.poll()
            if proc is not None and not running:
                self._process = None
                self._started_at = None
            return {
                "managed_running": running,
                "pid": proc.pid if running and proc is not None else None,
                "exit_code": exit_code,
                "source_type": self._source_type,
                "source_value": self._source_value,
                "filter_mode": self._filter_mode,
                "yolo_model": self._yolo_model,
                "ocr_preset": self._ocr_preset,
                "ocr_engine": self._ocr_engine,
                "ocr_model_profile": self._ocr_model_profile,
                "last_error": self._last_error,
                "logs": list(self._logs),
            }


_worker_manager = DetectionWorkerManager()
atexit.register(_worker_manager.stop)

_roster_sync_lock = threading.Lock()
_last_synced_roster: tuple[str, ...] | None = None


def _get_active_course_info() -> dict[str, Any] | None:
    """Read active race metadata from SQLite if initialized (read-only)."""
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


def _load_race_roster() -> dict[str, dict[str, Any]]:
    """Load registered bib numbers and rider identities read-only from SQLite."""
    if not base_est_initialisee():
        return {}
    session = Session()
    try:
        riders = (
            session.query(Coureur)
            .filter(Coureur.dossard.isnot(None))
            .all()
        )
        roster: dict[str, dict[str, Any]] = {}
        for rider in riders:
            bib_str = str(rider.dossard).strip()
            if not bib_str:
                continue
            roster[bib_str] = {
                "dossard": rider.dossard,
                "nom": rider.nom,
                "prenom": rider.prenom,
                "categorie": rider.categorie or "",
                "statut": rider.statut,
            }
        return roster
    except Exception:
        return {}
    finally:
        session.close()


def _enrich_tracks(
    tracks: list[dict[str, Any]],
    roster: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Attach read-only race rider identity to detected bib tracks."""
    enriched: list[dict[str, Any]] = []
    for item in tracks:
        copy_item = dict(item)
        bib = str(copy_item.get("bib_number") or "").strip()
        rider = roster.get(bib) if bib else None
        if rider is not None:
            copy_item["in_roster"] = True
            copy_item["rider_name"] = f"{rider['prenom']} {rider['nom']}".strip()
            copy_item["rider_category"] = rider["categorie"]
            copy_item["rider_status"] = rider["statut"]
        else:
            copy_item["in_roster"] = False
            copy_item["rider_name"] = None
            copy_item["rider_category"] = None
            copy_item["rider_status"] = None
        enriched.append(copy_item)
    return enriched


def _fetch_bridge_json(path: str, timeout: float = 0.8) -> dict[str, Any] | None:
    try:
        with urllib.request.urlopen(_bridge_url(path), timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, TimeoutError, ValueError, OSError):
        return None


def _post_bridge_json(
    path: str,
    payload: dict[str, Any],
    timeout: float = 1.2,
) -> tuple[int, dict[str, Any]]:
    encoded = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        _bridge_url(path),
        data=encoded,
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
            return int(resp.status), body
    except urllib.error.HTTPError as exc:
        try:
            body = json.loads(exc.read().decode("utf-8"))
        except Exception:
            body = {"ok": False, "error": str(exc)}
        return int(exc.code), body
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return 503, {
            "ok": False,
            "error": f"Le moteur de détection est hors ligne ({exc}).",
        }


def _sync_roster_if_needed(roster: dict[str, dict[str, Any]], *, bridge_online: bool) -> None:
    global _last_synced_roster
    if not bridge_online:
        with _roster_sync_lock:
            _last_synced_roster = None
        return

    bib_tuple = tuple(sorted(roster.keys()))
    with _roster_sync_lock:
        if _last_synced_roster == bib_tuple:
            return
    status_code, _ = _post_bridge_json(
        "/api/config",
        {"roster_bibs": list(bib_tuple)},
        timeout=0.6,
    )
    if status_code == 200:
        with _roster_sync_lock:
            _last_synced_roster = bib_tuple


def _build_detection_payload() -> dict[str, Any]:
    """Assemble full tracking state combining worker status, bridge telemetry, and roster."""
    worker = _worker_manager.status()
    bridge_state = _fetch_bridge_json("/api/state")
    online = bool(bridge_state and bridge_state.get("online"))

    race_loaded = base_est_initialisee()
    course = _get_active_course_info() if race_loaded else None
    roster = _load_race_roster() if race_loaded else {}
    _sync_roster_if_needed(roster, bridge_online=online)

    active_tracks = _enrich_tracks(
        list((bridge_state or {}).get("active_tracks", [])),
        roster,
    )
    recent_tracks = _enrich_tracks(
        list((bridge_state or {}).get("recent_tracks", [])),
        roster,
    )

    available_yolo_models = _discover_yolo_models()
    default_yolo_model = _resolve_default_yolo_model(available_yolo_models)
    default_ocr_preset = _get_default_ocr_preset()

    return {
        "online": online,
        "worker": worker,
        "race_loaded": race_loaded,
        "course": course,
        "roster_count": len(roster),
        "telemetry": (bridge_state or {}).get("telemetry", {}),
        "config": (bridge_state or {}).get("config", {}),
        "playback": (bridge_state or {}).get("playback", {}),
        "active_tracks": active_tracks,
        "recent_tracks": recent_tracks,
        "available_yolo_models": available_yolo_models,
        "default_yolo_model": default_yolo_model,
        "ocr_presets": [dict(preset) for preset in OCR_PRESETS],
        "default_ocr_preset": default_ocr_preset,
        "lan_ip": _get_lan_ip(),
        "camera_port": CAMERA_PORT,
        "bridge_port": BRIDGE_PORT,
        "horodatage": datetime.now().strftime("%H:%M:%S"),
    }


detection_live_bp = Blueprint(
    "detection_live",
    __name__,
)


@detection_live_bp.route("/detection")
def detection_page():
    """Render the ChronoLive automatic detection tracking page (private port only)."""
    race_loaded = base_est_initialisee()
    course = _get_active_course_info() if race_loaded else None
    available_yolo_models = _discover_yolo_models()
    default_yolo_model = _resolve_default_yolo_model(available_yolo_models)
    return render_template(
        "detection.html",
        race_loaded=race_loaded,
        course=course,
        back_url=url_for("dashboard.dashboard") if race_loaded else url_for("accueil"),
        back_label="← Retour au Dashboard" if race_loaded else "← Retour aux courses",
        available_yolo_models=available_yolo_models,
        default_yolo_model=default_yolo_model,
        ocr_presets=OCR_PRESETS,
        default_ocr_preset=_get_default_ocr_preset(),
        lan_ip=_get_lan_ip(),
        camera_port=CAMERA_PORT,
        bridge_port=BRIDGE_PORT,
    )


@detection_live_bp.route("/detection/data")
def detection_data():
    """Return live tracking state, telemetry, worker logs, and roster enrichment."""
    return jsonify(_build_detection_payload())


@detection_live_bp.route("/detection/events")
def detection_events():
    """Stream live enriched tracking snapshots over SSE."""

    @stream_with_context
    def generate():
        try:
            while True:
                payload = _build_detection_payload()
                yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
                time.sleep(0.30 if payload["online"] else 1.2)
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
    """Proxy on-demand MJPEG video frames from the localhost detection bridge."""
    if mode not in {"annotated", "raw"}:
        return jsonify({"ok": False, "error": "Mode de flux invalide."}), 404

    upstream_url = _bridge_url(f"/stream/{mode}.mjpg")
    try:
        upstream = urllib.request.urlopen(upstream_url, timeout=3.0)
    except (urllib.error.URLError, TimeoutError, OSError):
        return (
            jsonify({"ok": False, "error": "Flux vidéo indisponible (moteur arrêté)."}),
            503,
        )

    @stream_with_context
    def generate():
        try:
            while True:
                chunk = upstream.read(8192)
                if not chunk:
                    break
                yield chunk
        finally:
            try:
                upstream.close()
            except Exception:
                pass

    content_type = upstream.headers.get(
        "Content-Type",
        "multipart/x-mixed-replace; boundary=frame",
    )
    return Response(
        generate(),
        mimetype=content_type,
        headers={
            "Cache-Control": "no-store",
            "X-Accel-Buffering": "no",
        },
    )


@detection_live_bp.route("/detection/tracks/<int:track_id>/crop.jpg")
def detection_track_crop(track_id: int):
    """Proxy the sharpest back-bib thumbnail for ``track_id``."""
    try:
        with urllib.request.urlopen(
            _bridge_url(f"/api/tracks/{track_id}/crop.jpg"),
            timeout=0.8,
        ) as resp:
            data = resp.read()
            return Response(
                data,
                mimetype="image/jpeg",
                headers={"Cache-Control": "no-store"},
            )
    except urllib.error.HTTPError as exc:
        return ("Miniature introuvable", exc.code)
    except (urllib.error.URLError, TimeoutError, OSError):
        return ("Moteur de détection hors ligne", 503)


@detection_live_bp.route("/detection/worker/start", methods=["POST"])
def detection_worker_start():
    """Start the headless detection worker process from the tracking UI."""
    body = request.get_json(silent=True) or {}
    try:
        result = _worker_manager.start(
            source_type=str(body.get("source_type", "camera")),
            video_path=str(body.get("video_path", "")),
            webcam_index=str(body.get("webcam_index", "0")),
            filter_mode=str(body.get("filter_mode", "cyclists_only")),
            yolo_model=str(body.get("yolo_model", "")),
            ocr_preset=str(body.get("ocr_preset", "")),
            ocr_engine=str(body.get("ocr_engine", "auto")),
            ocr_model_profile=str(body.get("ocr_model_profile", "tiny")),
        )
    except (FileNotFoundError, ValueError) as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 500
    return jsonify(result)


@detection_live_bp.route("/detection/worker/restart", methods=["POST"])
def detection_worker_restart():
    """Restart the managed headless detection worker with updated model/settings."""
    body = request.get_json(silent=True) or {}
    kwargs: dict[str, Any] = {}
    for key in (
        "source_type",
        "video_path",
        "webcam_index",
        "filter_mode",
        "yolo_model",
        "ocr_preset",
        "ocr_engine",
        "ocr_model_profile",
    ):
        if key in body and body[key] is not None:
            kwargs[key] = str(body[key])
    try:
        result = _worker_manager.restart(**kwargs)
    except (FileNotFoundError, ValueError) as exc:
        return jsonify({"ok": False, "error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"ok": False, "error": str(exc)}), 500
    return jsonify(result)


@detection_live_bp.route("/detection/worker/stop", methods=["POST"])
def detection_worker_stop():
    """Stop the managed headless detection worker process."""
    return jsonify(_worker_manager.stop())


@detection_live_bp.route("/detection/config", methods=["POST"])
def detection_config():
    """Forward runtime detection configuration updates to the localhost bridge."""
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return jsonify({"ok": False, "error": "Corps JSON attendu."}), 400
    status_code, response_body = _post_bridge_json("/api/config", body)
    return jsonify(response_body), status_code


@detection_live_bp.route("/detection/playback", methods=["POST"])
def detection_playback():
    """Forward video replay control commands to the localhost bridge."""
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return jsonify({"ok": False, "error": "Corps JSON attendu."}), 400
    status_code, response_body = _post_bridge_json("/api/playback", body)
    return jsonify(response_body), status_code


def _get_detection_status() -> dict[str, Any]:
    """Expose detection pipeline summary metrics to the /controle board."""
    worker = _worker_manager.status()
    bridge_state = _fetch_bridge_json("/api/state", timeout=0.35)
    online = bool(bridge_state and bridge_state.get("online"))
    telemetry = (bridge_state or {}).get("telemetry", {})
    return {
        "bridge_online": online,
        "managed_worker": worker["managed_running"],
        "camera_connected": bool(telemetry.get("camera_connected", False)),
        "active_tracks": len((bridge_state or {}).get("active_tracks", [])),
    }


MODULE_SPEC = ModuleSpec(
    name="detection_live",
    blueprint=detection_live_bp,
    required=False,
    nav_label="Détection",
    nav_endpoint="detection_live.detection_page",
    nav_order=45,
    public_endpoints=frozenset(),
    capabilities=frozenset({"detection_tracking"}),
    get_status=_get_detection_status,
    display_name="Suivi Détection (Caméra / IA)",
    description="Suivi temps réel des cyclistes et lecture OCR des dossards dorsaux depuis le flux caméra téléphone.",
    icon="camera",
    allow_without_race=True,
)
