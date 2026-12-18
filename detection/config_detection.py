"""Configuration du prototype de détection ChronoLive."""

import os
from pathlib import Path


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

# OCR des dossards à l'intérieur de la région du torse.
BIB_OCR_GPU = os.getenv("CHRONOLIVE_BIB_OCR_GPU", "0").strip().lower() in {
    "1", "true", "yes", "on"
}
# Réglages repris du module ChronoLive historique : on ne lance pas l'OCR
# sur chaque image, mais une fois toutes les cinq frames traitées par Track ID.
BIB_OCR_INTERVAL_FRAMES = int(os.getenv("CHRONOLIVE_BIB_OCR_INTERVAL_FRAMES", "5"))
BIB_OCR_MIN_CONFIDENCE = float(os.getenv("CHRONOLIVE_BIB_OCR_MIN_CONFIDENCE", "0.35"))
BIB_OCR_STABLE_CONFIDENCE = float(os.getenv("CHRONOLIVE_BIB_OCR_STABLE_CONFIDENCE", "0.50"))
BIB_MIN_DIGITS = int(os.getenv("CHRONOLIVE_BIB_MIN_DIGITS", "1"))
BIB_MAX_DIGITS = int(os.getenv("CHRONOLIVE_BIB_MAX_DIGITS", "4"))
BIB_STABILITY_WINDOW = int(os.getenv("CHRONOLIVE_BIB_STABILITY_WINDOW", "15"))
BIB_STABILITY_MIN_VOTES = int(os.getenv("CHRONOLIVE_BIB_STABILITY_MIN_VOTES", "3"))
if BIB_OCR_INTERVAL_FRAMES < 1:
    raise ValueError("CHRONOLIVE_BIB_OCR_INTERVAL_FRAMES doit être >= 1")
if not 0.0 <= BIB_OCR_MIN_CONFIDENCE <= 1.0:
    raise ValueError("CHRONOLIVE_BIB_OCR_MIN_CONFIDENCE doit être entre 0 et 1")
if not 0.0 <= BIB_OCR_STABLE_CONFIDENCE <= 1.0:
    raise ValueError("CHRONOLIVE_BIB_OCR_STABLE_CONFIDENCE doit être entre 0 et 1")
if BIB_MIN_DIGITS < 1 or BIB_MAX_DIGITS < BIB_MIN_DIGITS:
    raise ValueError("Configuration de longueur du dossard invalide")
if BIB_STABILITY_WINDOW < 1 or BIB_STABILITY_MIN_VOTES < 1:
    raise ValueError("Configuration de stabilisation des dossards invalide")
if BIB_STABILITY_MIN_VOTES > BIB_STABILITY_WINDOW:
    raise ValueError("Le nombre de votes requis ne peut dépasser la fenêtre OCR")

# Interface Tkinter et mesures.
WINDOW_TITLE = "ChronoLive — Détection caméra"
WINDOW_GEOMETRY = "1500x900"
DISPLAY_REFRESH_MS = 30
METRICS_REFRESH_MS = 250


def resolve_model_path() -> Path:
    """Résout le modèle à partir du chemin explicite ou des dossiers usuels."""

    configured_path = Path(YOLO_MODEL_PATH).expanduser()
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
