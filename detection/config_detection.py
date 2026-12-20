"""Configuration du prototype de détection ChronoLive."""

import os
from pathlib import Path
from typing import Optional


# Le protocole Camera2 existant n'est pas modifié.
CAMERA_HOST = os.getenv("CHRONOLIVE_CAMERA_HOST", "0.0.0.0")
CAMERA_PORT = int(os.getenv("CHRONOLIVE_CAMERA_PORT", "8765"))
CAMERA_PATH = "/camera"
CAMERA_PROTOCOL_MAGIC = b"CL"
CAMERA_MAX_MESSAGE_BYTES = 16 * 1024 * 1024

# Paramètres vidéo validés pour la première version.
EXPECTED_WIDTH = 1920
EXPECTED_HEIGHT = 1080
TARGET_RECEIVE_FPS = 60
IDLE_DETECTION_FPS = 30
PREBUFFER_SECONDS = 2.0
PREBUFFER_FRAMES = int(TARGET_RECEIVE_FPS * PREBUFFER_SECONDS)
BURST_GRACE_SECONDS = 1.0
RECONNECT_TIMEOUT_SECONDS = float(
    os.getenv("CHRONOLIVE_RECONNECT_TIMEOUT_SECONDS", "10")
)
if RECONNECT_TIMEOUT_SECONDS <= 0:
    raise ValueError("CHRONOLIVE_RECONNECT_TIMEOUT_SECONDS doit être strictement positif")

# La marge évite d'atteindre exactement la limite de mémoire avant de stopper.
MAX_BUFFER_BYTES = 512 * 1024 * 1024
BURST_STOP_HEADROOM_BYTES = 8 * 1024 * 1024

# YOLO/OpenVINO. Une variable d'environnement permet d'utiliser un autre chemin.
YOLO_MODEL_PATH = os.getenv(
    "CHRONOLIVE_YOLO_MODEL",
    "yolo26s_openvino_model",
)
YOLO_DEVICE = os.getenv("CHRONOLIVE_YOLO_DEVICE", "intel:gpu")
YOLO_IMAGE_SIZE = int(os.getenv("CHRONOLIVE_YOLO_IMAGE_SIZE", "640"))
YOLO_CONFIDENCE = float(os.getenv("CHRONOLIVE_YOLO_CONFIDENCE", "0.25"))
YOLO_PERSON_CLASS = 0
YOLO_BICYCLE_CLASS = 1
YOLO_TRACKER = os.getenv("CHRONOLIVE_YOLO_TRACKER", "bytetrack.yaml")

# Rider filtering and rear back-bib ROI configuration.
DETECTION_FILTER_MODE = os.getenv(
    "CHRONOLIVE_DETECTION_FILTER_MODE",
    "cyclists_only",
).strip().lower()
if DETECTION_FILTER_MODE not in {"cyclists_only", "all_persons"}:
    raise ValueError(
        "CHRONOLIVE_DETECTION_FILTER_MODE doit être 'cyclists_only' ou 'all_persons'"
    )

BIB_ROI_PRESETS: dict[str, tuple[float, float, float, float]] = {
    # Rear / 3/4 rear cycling posture: lower-back pinned bib above saddle.
    "back": (0.12, 0.88, 0.22, 0.72),
    # Legacy torso preset.
    "torso": (0.10, 0.90, 0.20, 0.75),
    # Wide fallback preset.
    "full": (0.05, 0.95, 0.15, 0.85),
}
BIB_ROI_PRESET = os.getenv("CHRONOLIVE_BIB_ROI_PRESET", "back").strip().lower()
if BIB_ROI_PRESET not in BIB_ROI_PRESETS:
    raise ValueError(
        f"CHRONOLIVE_BIB_ROI_PRESET invalide ({BIB_ROI_PRESET}) ; "
        f"valeurs acceptées : {', '.join(sorted(BIB_ROI_PRESETS))}"
    )

# OCR des dossards à l'intérieur de la région du torse / dos.
BIB_OCR_ENGINE = os.getenv("CHRONOLIVE_BIB_OCR_ENGINE", "auto").strip().lower()
if BIB_OCR_ENGINE not in {"auto", "rapidocr", "easyocr"}:
    raise ValueError(
        "CHRONOLIVE_BIB_OCR_ENGINE doit être 'auto', 'rapidocr' ou 'easyocr'"
    )
BIB_OCR_BACKEND = os.getenv("CHRONOLIVE_BIB_OCR_BACKEND", "auto").strip().lower()
if BIB_OCR_BACKEND not in {"auto", "openvino", "onnxruntime"}:
    raise ValueError(
        "CHRONOLIVE_BIB_OCR_BACKEND doit être 'auto', 'openvino' ou 'onnxruntime'"
    )
BIB_OCR_MODEL_PROFILE = os.getenv(
    "CHRONOLIVE_BIB_OCR_MODEL_PROFILE",
    "tiny",
).strip().lower()
if BIB_OCR_MODEL_PROFILE not in {"tiny", "mobile", "small"}:
    raise ValueError(
        "CHRONOLIVE_BIB_OCR_MODEL_PROFILE doit être 'tiny', 'mobile' ou 'small'"
    )
BIB_OCR_THREADS = int(os.getenv("CHRONOLIVE_BIB_OCR_THREADS", "4"))
if BIB_OCR_THREADS < 1:
    raise ValueError("CHRONOLIVE_BIB_OCR_THREADS doit être >= 1")
BIB_OCR_DET_MAX_SIDE = int(os.getenv("CHRONOLIVE_BIB_OCR_DET_MAX_SIDE", "320"))
if BIB_OCR_DET_MAX_SIDE < 64:
    raise ValueError("CHRONOLIVE_BIB_OCR_DET_MAX_SIDE doit être >= 64")
BIB_OCR_WORKERS = int(os.getenv("CHRONOLIVE_BIB_OCR_WORKERS", "1"))
if not 1 <= BIB_OCR_WORKERS <= 4:
    raise ValueError("CHRONOLIVE_BIB_OCR_WORKERS doit être entre 1 et 4")
BIB_OCR_GPU = os.getenv("CHRONOLIVE_BIB_OCR_GPU", "0").strip().lower() in {
    "1", "true", "yes", "on"
}
# Fast cadence & lock defaults tuned for ~4-15 ms per-crop RapidOCR (OpenVINO CPU).
BIB_OCR_INTERVAL_FRAMES = int(os.getenv("CHRONOLIVE_BIB_OCR_INTERVAL_FRAMES", "3"))
BIB_OCR_CONFIRMED_INTERVAL_FRAMES = int(
    os.getenv("CHRONOLIVE_BIB_OCR_CONFIRMED_INTERVAL_FRAMES", "20")
)
BIB_OCR_MIN_SHARPNESS = float(os.getenv("CHRONOLIVE_BIB_OCR_MIN_SHARPNESS", "25.0"))
BIB_OCR_MIN_CONFIDENCE = float(os.getenv("CHRONOLIVE_BIB_OCR_MIN_CONFIDENCE", "0.35"))
BIB_OCR_STABLE_CONFIDENCE = float(os.getenv("CHRONOLIVE_BIB_OCR_STABLE_CONFIDENCE", "0.50"))
BIB_OCR_FAST_LOCK_CONFIDENCE = float(
    os.getenv("CHRONOLIVE_BIB_OCR_FAST_LOCK_CONFIDENCE", "0.92")
)
BIB_OCR_STOP_AFTER_LOCK = os.getenv(
    "CHRONOLIVE_BIB_OCR_STOP_AFTER_LOCK",
    "1",
).strip().lower() in {"1", "true", "yes", "on"}
BIB_MIN_DIGITS = int(os.getenv("CHRONOLIVE_BIB_MIN_DIGITS", "1"))
BIB_MAX_DIGITS = int(os.getenv("CHRONOLIVE_BIB_MAX_DIGITS", "4"))
BIB_STABILITY_WINDOW = int(os.getenv("CHRONOLIVE_BIB_STABILITY_WINDOW", "15"))
BIB_STABILITY_MIN_VOTES = int(os.getenv("CHRONOLIVE_BIB_STABILITY_MIN_VOTES", "2"))
BIB_ROSTER_BONUS = float(os.getenv("CHRONOLIVE_BIB_ROSTER_BONUS", "0.35"))
if BIB_OCR_INTERVAL_FRAMES < 1:
    raise ValueError("CHRONOLIVE_BIB_OCR_INTERVAL_FRAMES doit être >= 1")
if BIB_OCR_CONFIRMED_INTERVAL_FRAMES < BIB_OCR_INTERVAL_FRAMES:
    raise ValueError(
        "CHRONOLIVE_BIB_OCR_CONFIRMED_INTERVAL_FRAMES doit être >= BIB_OCR_INTERVAL_FRAMES"
    )
if BIB_OCR_MIN_SHARPNESS < 0.0:
    raise ValueError("CHRONOLIVE_BIB_OCR_MIN_SHARPNESS doit être >= 0")
if not 0.0 <= BIB_OCR_MIN_CONFIDENCE <= 1.0:
    raise ValueError("CHRONOLIVE_BIB_OCR_MIN_CONFIDENCE doit être entre 0 et 1")
if not 0.0 <= BIB_OCR_STABLE_CONFIDENCE <= 1.0:
    raise ValueError("CHRONOLIVE_BIB_OCR_STABLE_CONFIDENCE doit être entre 0 et 1")
if not 0.0 <= BIB_OCR_FAST_LOCK_CONFIDENCE <= 1.0:
    raise ValueError("CHRONOLIVE_BIB_OCR_FAST_LOCK_CONFIDENCE doit être entre 0 et 1")
if BIB_MIN_DIGITS < 1 or BIB_MAX_DIGITS < BIB_MIN_DIGITS:
    raise ValueError("Configuration de longueur du dossard invalide")
if BIB_STABILITY_WINDOW < 1 or BIB_STABILITY_MIN_VOTES < 1:
    raise ValueError("Configuration de stabilisation des dossards invalide")
if BIB_STABILITY_MIN_VOTES > BIB_STABILITY_WINDOW:
    raise ValueError("Le nombre de votes requis ne peut dépasser la fenêtre OCR")
if BIB_ROSTER_BONUS < 0.0:
    raise ValueError("CHRONOLIVE_BIB_ROSTER_BONUS doit être >= 0")

# Local HTTP/MJPEG/SSE bridge for ChronoLive web tracking page (PORT_PRIVE only).
BRIDGE_HOST = os.getenv("CHRONOLIVE_DETECTION_BRIDGE_HOST", "127.0.0.1")
BRIDGE_PORT = int(os.getenv("CHRONOLIVE_DETECTION_BRIDGE_PORT", "8766"))
MJPEG_QUALITY = int(os.getenv("CHRONOLIVE_MJPEG_QUALITY", "75"))
MJPEG_MAX_FPS = float(os.getenv("CHRONOLIVE_MJPEG_MAX_FPS", "20.0"))
TRACK_ARCHIVE_MAX_ITEMS = int(os.getenv("CHRONOLIVE_TRACK_ARCHIVE_MAX_ITEMS", "200"))
if not 1 <= BRIDGE_PORT <= 65535:
    raise ValueError("CHRONOLIVE_DETECTION_BRIDGE_PORT invalide")
if not 10 <= MJPEG_QUALITY <= 100:
    raise ValueError("CHRONOLIVE_MJPEG_QUALITY doit être entre 10 et 100")
if MJPEG_MAX_FPS <= 0.0:
    raise ValueError("CHRONOLIVE_MJPEG_MAX_FPS doit être strictement positif")
if TRACK_ARCHIVE_MAX_ITEMS < 10:
    raise ValueError("CHRONOLIVE_TRACK_ARCHIVE_MAX_ITEMS doit être >= 10")

# Interface Tkinter et mesures.
WINDOW_TITLE = "ChronoLive — Détection caméra"
WINDOW_GEOMETRY = "1500x900"
DISPLAY_REFRESH_MS = 30
METRICS_REFRESH_MS = 250


def is_openvino_model_path(model_path: Path) -> bool:
    """Return True when ``model_path`` points to an OpenVINO IR model directory."""
    if model_path.name.lower().endswith("_openvino_model"):
        return True
    if model_path.is_dir():
        return any(model_path.glob("*.xml"))
    return False


def resolve_yolo_device(
    model_path: Path,
    requested_device: str = YOLO_DEVICE,
) -> str:
    """Resolve the inference device, falling back to CPU for non-OpenVINO models."""
    device = (requested_device or "").strip() or YOLO_DEVICE
    if device.lower().startswith("intel:") and not is_openvino_model_path(model_path):
        return "cpu"
    return device


def resolve_model_path(model_spec: Optional[str] = None) -> Path:
    """Résout le modèle à partir du chemin explicite ou des dossiers usuels."""

    raw_spec = YOLO_MODEL_PATH if not model_spec else str(model_spec).strip()
    if not raw_spec:
        raw_spec = YOLO_MODEL_PATH
    configured_path = Path(raw_spec).expanduser()
    if configured_path.is_absolute() and configured_path.exists():
        return configured_path
    if configured_path.exists():
        return configured_path.resolve()

    module_dir = Path(__file__).resolve().parent
    candidate_roots = (
        Path.cwd(),
        module_dir / "models",
        module_dir,
        module_dir.parent,
    )
    for root in candidate_roots:
        candidate = root / configured_path
        if candidate.exists():
            return candidate.resolve()

    # On retourne le chemin configuré pour fournir une erreur claire au chargement.
    return configured_path
