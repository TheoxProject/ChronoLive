"""Pluggable OCR engine adapter (RapidOCR primary, EasyOCR fallback) for ChronoLive detection."""

from __future__ import annotations

import importlib.util
from typing import Any

import numpy as np

from config_detection import BIB_OCR_ENGINE, BIB_OCR_GPU


def _normalize_rapidocr_output(output: Any) -> list[tuple[Any, str, float]]:
    """Normalize modern ``RapidOCROutput`` or legacy ``(results, elapsed)`` tuples."""
    if output is None:
        return []

    standardized: list[tuple[Any, str, float]] = []

    # Modern rapidocr (>=2.0): RapidOCROutput with .boxes, .txts, .scores
    if hasattr(output, "txts") and hasattr(output, "scores"):
        txts = output.txts or ()
        scores = output.scores or ()
        raw_boxes = getattr(output, "boxes", None)
        boxes = raw_boxes if raw_boxes is not None else [None] * len(txts)
        for box, text, score in zip(boxes, txts, scores):
            try:
                confidence = float(score)
            except (TypeError, ValueError):
                continue
            standardized.append((box, str(text), confidence))
        return standardized

    # Legacy rapidocr_onnxruntime: (raw_results, elapsed) tuple
    raw_results = output[0] if isinstance(output, tuple) and len(output) == 2 else output
    if not raw_results:
        return []

    for entry in raw_results:
        if not isinstance(entry, (list, tuple)) or len(entry) < 3:
            continue
        box, text, score = entry[0], entry[1], entry[2]
        try:
            confidence = float(score)
        except (TypeError, ValueError):
            continue
        standardized.append((box, str(text), confidence))
    return standardized


class RapidOCREngine:
    """Fast CPU OCR engine supporting modern ``rapidocr`` and legacy ``rapidocr_onnxruntime``."""

    engine_name = "rapidocr"

    def __init__(self) -> None:
        self._engine = self._build_engine()

    @staticmethod
    def _build_engine() -> Any:
        try:
            from rapidocr import RapidOCR
        except ImportError:
            RapidOCR = None  # type: ignore[assignment]

        if RapidOCR is not None:
            has_onnx = importlib.util.find_spec("onnxruntime") is not None
            has_openvino = importlib.util.find_spec("openvino") is not None
            if not has_onnx and has_openvino:
                try:
                    from rapidocr import EngineType

                    return RapidOCR(
                        params={
                            "Det.engine_type": EngineType.OPENVINO,
                            "Cls.engine_type": EngineType.OPENVINO,
                            "Rec.engine_type": EngineType.OPENVINO,
                        }
                    )
                except Exception:
                    pass
            return RapidOCR()

        try:
            from rapidocr_onnxruntime import RapidOCR as LegacyRapidOCR
        except ImportError as exc:
            raise ImportError(
                "rapidocr n'est pas installé dans cet environnement Python "
                "(installez 'rapidocr' et 'onnxruntime')."
            ) from exc

        return LegacyRapidOCR()

    def readtext(self, image_rgb: np.ndarray, **_kwargs: Any) -> list[tuple[Any, str, float]]:
        """Run OCR on an RGB crop and return ``(polygon, text, confidence)`` tuples."""
        output = self._engine(image_rgb)
        return _normalize_rapidocr_output(output)


class EasyOCREngine:
    """Fallback OCR engine backed by EasyOCR."""

    engine_name = "easyocr"

    def __init__(self, use_gpu: bool = BIB_OCR_GPU) -> None:
        try:
            import easyocr
        except ImportError as exc:
            raise ImportError(
                "EasyOCR n'est pas installé dans cet environnement Python."
            ) from exc

        self._reader = easyocr.Reader(["en"], gpu=use_gpu, verbose=False)

    def readtext(self, image_rgb: np.ndarray, **kwargs: Any) -> list[Any]:
        """Forward ``readtext`` calls directly to ``easyocr.Reader``."""
        return list(self._reader.readtext(image_rgb, **kwargs) or ())


def create_ocr_engine(
    preference: str = BIB_OCR_ENGINE,
    use_gpu: bool = BIB_OCR_GPU,
) -> tuple[object, str]:
    """Create the configured OCR engine with automatic RapidOCR -> EasyOCR fallback."""
    mode = (preference or "auto").strip().lower()
    if mode not in {"auto", "rapidocr", "easyocr"}:
        raise ValueError(
            f"Moteur OCR inconnu : {preference!r} (attendu: auto, rapidocr ou easyocr)"
        )

    if mode == "rapidocr":
        engine = RapidOCREngine()
        return engine, engine.engine_name

    if mode == "easyocr":
        engine = EasyOCREngine(use_gpu=use_gpu)
        return engine, engine.engine_name

    # Auto mode: prefer RapidOCR on CPU for speed, fall back cleanly to EasyOCR.
    rapid_error: Exception | None = None
    try:
        engine = RapidOCREngine()
        return engine, engine.engine_name
    except Exception as exc:
        rapid_error = exc

    try:
        engine = EasyOCREngine(use_gpu=use_gpu)
        return engine, engine.engine_name
    except Exception as easy_exc:
        raise RuntimeError(
            "Aucun moteur OCR disponible (RapidOCR et EasyOCR indisponibles). "
            f"RapidOCR: {rapid_error} ; EasyOCR: {easy_exc}. "
            "Installez-les avec : python -m pip install -r detection/requirements.txt"
        ) from easy_exc
