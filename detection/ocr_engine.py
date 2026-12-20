"""Pluggable OCR engine adapter (RapidOCR primary, EasyOCR fallback) for ChronoLive detection."""

from __future__ import annotations

import importlib.util
from typing import Any

import numpy as np

from config_detection import (
    BIB_OCR_BACKEND,
    BIB_OCR_DET_MAX_SIDE,
    BIB_OCR_ENGINE,
    BIB_OCR_GPU,
    BIB_OCR_MODEL_PROFILE,
    BIB_OCR_THREADS,
)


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


def _build_rapidocr_params(
    *,
    backend: str,
    model_profile: str,
    num_threads: int,
    det_max_side: int,
    engine_type: Any,
    lang_det_cls: Any,
    lang_rec_cls: Any,
    model_type_cls: Any,
    ocr_version_cls: Any,
) -> dict[str, Any]:
    """Build low-latency CPU RapidOCR parameters tuned for small bib crops."""
    params: dict[str, Any] = {
        "Global.use_cls": False,
        "Global.log_level": "error",
        "Det.limit_type": "max",
        "Det.limit_side_len": int(det_max_side),
        "Det.engine_type": engine_type,
        "Rec.engine_type": engine_type,
    }
    if backend == "openvino":
        params["EngineConfig.openvino.inference_num_threads"] = int(num_threads)
        params["EngineConfig.openvino.performance_hint"] = "LATENCY"
    elif backend == "onnxruntime":
        params["EngineConfig.onnxruntime.intra_op_num_threads"] = int(num_threads)
        params["EngineConfig.onnxruntime.inter_op_num_threads"] = 1
        params["EngineConfig.onnxruntime.enable_cpu_mem_arena"] = True

    if model_profile == "tiny":
        # PP-OCRv6 tiny requires an explicit language such as EN (MULTI is rejected).
        params.update({
            "Det.ocr_version": ocr_version_cls.PPOCRV6,
            "Det.lang_type": lang_det_cls.EN,
            "Det.model_type": model_type_cls.TINY,
            "Rec.ocr_version": ocr_version_cls.PPOCRV6,
            "Rec.lang_type": lang_rec_cls.EN,
            "Rec.model_type": model_type_cls.TINY,
        })
    elif model_profile == "mobile":
        params.update({
            "Det.ocr_version": ocr_version_cls.PPOCRV4,
            "Det.lang_type": lang_det_cls.CH,
            "Det.model_type": model_type_cls.MOBILE,
            "Rec.ocr_version": ocr_version_cls.PPOCRV5,
            "Rec.lang_type": lang_rec_cls.EN,
            "Rec.model_type": model_type_cls.MOBILE,
        })
    # "small" keeps RapidOCR's default cached PP-OCRv6 small models.
    return params


class RapidOCREngine:
    """Fast CPU OCR engine supporting modern ``rapidocr`` and legacy ``rapidocr_onnxruntime``."""

    expects_bgr = True

    def __init__(
        self,
        *,
        backend: str = BIB_OCR_BACKEND,
        model_profile: str = BIB_OCR_MODEL_PROFILE,
        num_threads: int = BIB_OCR_THREADS,
        det_max_side: int = BIB_OCR_DET_MAX_SIDE,
    ) -> None:
        (
            self._engine,
            self.backend_name,
            self.supports_rec_only,
            self.model_profile,
        ) = self._build_engine(
            backend=backend,
            model_profile=model_profile,
            num_threads=num_threads,
            det_max_side=det_max_side,
        )
        if self.model_profile in {"tiny", "mobile", "small"}:
            self.engine_name = f"rapidocr ({self.backend_name} · {self.model_profile})"
        else:
            self.engine_name = f"rapidocr ({self.backend_name})"

    @staticmethod
    def _build_engine(
        *,
        backend: str = BIB_OCR_BACKEND,
        model_profile: str = BIB_OCR_MODEL_PROFILE,
        num_threads: int = BIB_OCR_THREADS,
        det_max_side: int = BIB_OCR_DET_MAX_SIDE,
    ) -> tuple[Any, str, bool, str]:
        try:
            from rapidocr import (
                EngineType,
                LangDet,
                LangRec,
                ModelType,
                OCRVersion,
                RapidOCR,
            )
        except ImportError:
            RapidOCR = None  # type: ignore[assignment]

        if RapidOCR is not None:
            has_openvino = importlib.util.find_spec("openvino") is not None
            has_onnx = importlib.util.find_spec("onnxruntime") is not None

            requested = (backend or "auto").strip().lower()
            candidate_backends: list[tuple[str, Any]] = []
            if requested == "openvino":
                if has_openvino:
                    candidate_backends.append(("openvino", EngineType.OPENVINO))
                if has_onnx:
                    candidate_backends.append(("onnxruntime", EngineType.ONNXRUNTIME))
            elif requested == "onnxruntime":
                if has_onnx:
                    candidate_backends.append(("onnxruntime", EngineType.ONNXRUNTIME))
                if has_openvino:
                    candidate_backends.append(("openvino", EngineType.OPENVINO))
            else:
                if has_openvino:
                    candidate_backends.append(("openvino", EngineType.OPENVINO))
                if has_onnx:
                    candidate_backends.append(("onnxruntime", EngineType.ONNXRUNTIME))

            profile = (model_profile or "tiny").strip().lower()
            candidate_profiles = [profile] if profile == "small" else [profile, "small"]

            attempts: list[tuple[str, Any, str]] = []
            # 1) Preferred backend with requested profile, then cached "small".
            if candidate_backends:
                primary_name, primary_type = candidate_backends[0]
                for cand_profile in candidate_profiles:
                    attempts.append((primary_name, primary_type, cand_profile))
            # 2) Alternate backend with requested profile, then cached "small".
            for alt_name, alt_type in candidate_backends[1:]:
                for cand_profile in candidate_profiles:
                    attempts.append((alt_name, alt_type, cand_profile))

            for cand_backend, engine_type, cand_profile in attempts:
                try:
                    params = _build_rapidocr_params(
                        backend=cand_backend,
                        model_profile=cand_profile,
                        num_threads=num_threads,
                        det_max_side=det_max_side,
                        engine_type=engine_type,
                        lang_det_cls=LangDet,
                        lang_rec_cls=LangRec,
                        model_type_cls=ModelType,
                        ocr_version_cls=OCRVersion,
                    )
                    return RapidOCR(params=params), cand_backend, True, cand_profile
                except Exception:
                    continue

            return RapidOCR(), "default", True, "default"

        try:
            from rapidocr_onnxruntime import RapidOCR as LegacyRapidOCR
        except ImportError as exc:
            raise ImportError(
                "rapidocr n'est pas installé dans cet environnement Python "
                "(installez 'rapidocr' et 'onnxruntime')."
            ) from exc

        return LegacyRapidOCR(), "legacy", False, "legacy"

    def read_rec_only(self, image_bgr: np.ndarray) -> list[tuple[Any, str, float]]:
        """Run recognition-only fast path (no Det/Cls) on a tightly localized bib crop."""
        if not self.supports_rec_only:
            return []
        output = self._engine(
            image_bgr,
            use_det=False,
            use_cls=False,
            use_rec=True,
        )
        return _normalize_rapidocr_output(output)

    def readtext(self, image: np.ndarray, **_kwargs: Any) -> list[tuple[Any, str, float]]:
        """Run Det+Rec (with Cls disabled on modern RapidOCR) and normalize tuples."""
        if self.supports_rec_only:
            output = self._engine(
                image,
                use_det=True,
                use_cls=False,
                use_rec=True,
            )
        else:
            output = self._engine(image)
        return _normalize_rapidocr_output(output)


class EasyOCREngine:
    """Fallback OCR engine backed by EasyOCR."""

    engine_name = "easyocr"
    expects_bgr = False
    supports_rec_only = False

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
    model_profile: str = BIB_OCR_MODEL_PROFILE,
) -> tuple[object, str]:
    """Create the configured OCR engine with automatic RapidOCR -> EasyOCR fallback."""
    mode = (preference or "auto").strip().lower()
    if mode not in {"auto", "rapidocr", "easyocr"}:
        raise ValueError(
            f"Moteur OCR inconnu : {preference!r} (attendu: auto, rapidocr ou easyocr)"
        )
    profile = (model_profile or BIB_OCR_MODEL_PROFILE).strip().lower()
    if profile not in {"tiny", "mobile", "small"}:
        raise ValueError(
            f"Profil OCR inconnu : {model_profile!r} (attendu: tiny, mobile ou small)"
        )

    if mode == "rapidocr":
        engine = RapidOCREngine(model_profile=profile)
        return engine, engine.engine_name

    if mode == "easyocr":
        engine = EasyOCREngine(use_gpu=use_gpu)
        return engine, engine.engine_name

    # Auto mode: prefer RapidOCR on CPU for speed, fall back cleanly to EasyOCR.
    rapid_error: Exception | None = None
    try:
        engine = RapidOCREngine(model_profile=profile)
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
