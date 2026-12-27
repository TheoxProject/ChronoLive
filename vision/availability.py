"""Pure-Python availability probe for optional ChronoLive vision backends.

Never imports torch, ultralytics, rfdetr, openvino, onnxruntime, rapidocr,
cv2, numpy, scipy, or websockets.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]

_DETECTOR_META: tuple[dict[str, str], ...] = (
    {
        "name": "yolo26n_openvino",
        "label": "YOLO26n · OpenVINO (CPU / GPU, recommandé)",
        "runtime": "openvino",
        "license": "AGPL-3.0",
        "stem": "yolo26n",
    },
    {
        "name": "yolo26s_openvino",
        "label": "YOLO26s · OpenVINO (CPU / GPU)",
        "runtime": "openvino",
        "license": "AGPL-3.0",
        "stem": "yolo26s",
    },
    {
        "name": "yolo11n_openvino",
        "label": "YOLO11n · OpenVINO (CPU / GPU)",
        "runtime": "openvino",
        "license": "AGPL-3.0",
        "stem": "yolo11n",
    },
    {
        "name": "yolo26n",
        "label": "YOLO26n · PyTorch (CUDA / CPU)",
        "runtime": "ultralytics-pytorch",
        "license": "AGPL-3.0",
        "stem": "yolo26n",
    },
    {
        "name": "yolo26s",
        "label": "YOLO26s · PyTorch (CUDA / CPU)",
        "runtime": "ultralytics-pytorch",
        "license": "AGPL-3.0",
        "stem": "yolo26s",
    },
    {
        "name": "yolo11n",
        "label": "YOLO11n · PyTorch (CUDA / CPU)",
        "runtime": "ultralytics-pytorch",
        "license": "AGPL-3.0",
        "stem": "yolo11n",
    },
    {
        "name": "rfdetr_nano",
        "label": "RF-DETR Nano · Apache-2.0 (CUDA recommandé)",
        "runtime": "rfdetr-pytorch",
        "license": "Apache-2.0",
        "stem": "rfdetr_nano",
    },
    {
        "name": "rfdetr_small",
        "label": "RF-DETR Small · Apache-2.0 (CUDA recommandé)",
        "runtime": "rfdetr-pytorch",
        "license": "Apache-2.0",
        "stem": "rfdetr_small",
    },
)

_OCR_META: tuple[dict[str, str], ...] = (
    {
        "name": "rapidocr_openvino",
        "label": "RapidOCR · OpenVINO (recommandé, 4.4 ms, Apache-2.0)",
        "runtime": "openvino",
        "license": "Apache-2.0",
    },
    {
        "name": "rapidocr_onnx",
        "label": "RapidOCR · ONNX Runtime (6.1 ms, Apache-2.0)",
        "runtime": "onnxruntime",
        "license": "Apache-2.0",
    },
    {
        "name": "parseq_tiny",
        "label": "PARSeq-Tiny · Haute précision (36.8 ms, Apache-2.0)",
        "runtime": "pytorch",
        "license": "Apache-2.0",
    },
    {
        "name": "parseq",
        "label": "PARSeq · Précision max (55 ms, Apache-2.0)",
        "runtime": "pytorch",
        "license": "Apache-2.0",
    },
)


def _find_spec(module_name: str) -> bool:
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ValueError, ModuleNotFoundError):
        return False


def find_weights_dir() -> Path:
    """Resolve the active local weights directory without creating files."""
    env_dir = os.getenv("CHRONOLIVE_VISION_WEIGHTS_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()

    candidates = (
        _REPO_ROOT / "detection" / "models",
        _REPO_ROOT / "vision" / "models",
        _REPO_ROOT / "weights",
    )
    for candidate in candidates:
        try:
            if candidate.exists() and candidate.is_dir() and any(candidate.iterdir()):
                return candidate
        except OSError:
            continue
    return _REPO_ROOT / "detection" / "models"


def discover_local_weights(weights_dir: Path | None = None) -> list[dict[str, str]]:
    """Scan local weights directory for OpenVINO IR exports, ``.pt``, and ``.onnx`` files."""
    target = weights_dir if weights_dir is not None else find_weights_dir()
    if not target.exists() or not target.is_dir():
        return []

    found: list[dict[str, str]] = []
    try:
        entries = sorted(target.iterdir(), key=lambda p: p.name.lower())
    except OSError:
        return []

    for entry in entries:
        try:
            if entry.is_dir() and any(entry.glob("*.xml")):
                found.append({"name": entry.name, "format": "openvino", "path": str(entry)})
            elif entry.is_file() and entry.suffix.lower() in {".pt", ".onnx"}:
                found.append({
                    "name": entry.name,
                    "format": entry.suffix.lower().lstrip("."),
                    "path": str(entry),
                })
        except OSError:
            continue
    return found


_COMPUTE_DEVICE_OPTIONS: tuple[dict[str, str], ...] = (
    {"name": "auto", "label": "Auto (GPU si dispo)"},
    {"name": "gpu", "label": "GPU (OpenVINO / CUDA)"},
    {"name": "cpu", "label": "CPU uniquement"},
)


def get_default_device() -> str:
    """Resolve default compute device from ``CHRONOLIVE_VISION_DEVICE`` (default ``'auto'``)."""
    raw = os.getenv("CHRONOLIVE_VISION_DEVICE", "").strip().lower()
    if raw in {"cuda", "gpu"}:
        return "gpu"
    if raw == "cpu":
        return "cpu"
    return "auto"


def has_cuda_hint() -> bool:
    """Return True when the user/host explicitly configures CUDA vision execution."""
    return get_default_device() == "gpu"


def get_default_backends() -> tuple[str, str]:
    """Return recommended ``(detector_backend, ocr_backend)`` pair for this host."""
    if has_cuda_hint():
        return ("yolo26n", "rapidocr_onnx")
    return ("yolo26n_openvino", "rapidocr_openvino")


def _probe_detector(meta: dict[str, str], weights_dir: Path) -> dict[str, Any]:
    name = meta["name"]
    runtime = meta["runtime"]
    stem = meta["stem"]
    status = "available"
    reason: str | None = None
    weight_present = False

    if runtime == "openvino":
        ov_dir = weights_dir / f"{stem}_openvino_model"
        weight_present = ov_dir.is_dir() and any(ov_dir.glob("*.xml"))
        if not _find_spec("openvino"):
            status = "unavailable"
            reason = "Paquet 'openvino' non installé (installer requirements-vision-cpu.txt)."
        elif not weight_present and not _find_spec("ultralytics"):
            status = "unavailable"
            reason = (
                f"Export OpenVINO '{ov_dir.name}' introuvable et paquet 'ultralytics' non installé."
            )
    elif runtime == "ultralytics-pytorch":
        pt_path = weights_dir / f"{stem}.pt"
        weight_present = pt_path.is_file()
        missing = [pkg for pkg in ("ultralytics", "torch") if not _find_spec(pkg)]
        if missing:
            status = "unavailable"
            reason = f"Paquets manquants : {', '.join(missing)}."
    elif runtime == "rfdetr-pytorch":
        weight_present = True  # managed by rfdetr package when installed
        if not _find_spec("rfdetr"):
            status = "unavailable"
            reason = "Paquet 'rfdetr' non installé (optionnel Apache-2.0 : requirements-vision-optional.txt)."

    return {
        "name": name,
        "label": meta["label"],
        "runtime": runtime,
        "license": meta["license"],
        "status": status,
        "reason": reason,
        "weight_present": weight_present,
    }


def _probe_ocr(meta: dict[str, str]) -> dict[str, Any]:
    name = meta["name"]
    runtime = meta["runtime"]
    status = "available"
    reason: str | None = None

    if name == "rapidocr_openvino":
        missing = []
        if not _find_spec("rapidocr"):
            missing.append("rapidocr")
        if not _find_spec("openvino"):
            missing.append("openvino")
        if missing:
            status = "unavailable"
            reason = f"Paquets manquants : {', '.join(missing)}."
    elif name == "rapidocr_onnx":
        has_rapid = _find_spec("rapidocr") or _find_spec("rapidocr_onnxruntime")
        missing = []
        if not has_rapid:
            missing.append("rapidocr")
        if not _find_spec("onnxruntime"):
            missing.append("onnxruntime")
        if missing:
            status = "unavailable"
            reason = f"Paquets manquants : {', '.join(missing)}."
    elif name in {"parseq_tiny", "parseq"}:
        required = ("torch", "torchvision", "PIL", "timm", "pytorch_lightning", "einops")
        missing = [pkg for pkg in required if not _find_spec(pkg)]
        if missing:
            status = "unavailable"
            reason = f"Paquets manquants : {', '.join(missing)}."

    return {
        "name": name,
        "label": meta["label"],
        "runtime": runtime,
        "license": meta["license"],
        "status": status,
        "reason": reason,
    }


def probe_vision_environment() -> dict[str, Any]:
    """Inspect installed optional vision dependencies without importing ML/CV modules."""
    weights_dir = find_weights_dir()
    core_cv = {
        "cv2": _find_spec("cv2"),
        "numpy": _find_spec("numpy"),
        "scipy": _find_spec("scipy"),
        "websockets": _find_spec("websockets"),
    }
    missing_cv = [pkg for pkg in ("cv2", "numpy", "scipy") if not core_cv[pkg]]

    detectors = [_probe_detector(meta, weights_dir) for meta in _DETECTOR_META]
    ocr_engines = [_probe_ocr(meta) for meta in _OCR_META]
    default_detector, default_ocr = get_default_backends()

    any_detector = any(d["status"] == "available" for d in detectors)
    any_ocr = any(o["status"] == "available" for o in ocr_engines)

    vision_available = (not missing_cv) and any_detector and any_ocr
    unavailable_reason: str | None = None
    if missing_cv:
        unavailable_reason = (
            f"Dépendances vision manquantes ({', '.join(missing_cv)}). "
            "Installez requirements-vision-cpu.txt (ou -cuda.txt) pour activer la détection."
        )
    elif not any_detector:
        unavailable_reason = (
            "Aucun backend détecteur disponible. Installez requirements-vision-cpu.txt."
        )
    elif not any_ocr:
        unavailable_reason = (
            "Aucun moteur OCR disponible. Installez requirements-vision-cpu.txt."
        )

    return {
        "vision_available": vision_available,
        "status": "available" if vision_available else "unavailable",
        "reason": unavailable_reason,
        "core_cv": core_cv,
        "weights_dir": str(weights_dir),
        "local_weights": discover_local_weights(weights_dir),
        "default_detector": default_detector,
        "default_ocr": default_ocr,
        "default_device": get_default_device(),
        "compute_devices": [dict(item) for item in _COMPUTE_DEVICE_OPTIONS],
        "detectors": detectors,
        "ocr_engines": ocr_engines,
    }
