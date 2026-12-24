"""RapidOCR recognition-only backend supporting ONNX Runtime and OpenVINO (no PaddlePaddle)."""

from __future__ import annotations

import time
from typing import Any, Optional

import numpy as np

from vision.ocr.base import (
    BibOCRBackend,
    clean_bib_digits,
    format_exception,
    get_process_rss_mb,
    module_installed,
)
from vision.types import BackendStatus, ComputeDevice, OCRResult, normalize_compute_device

_SUPPORTED_ENGINES = ("onnxruntime", "openvino")


def _pick_enum_member(enum_cls: Any, preferred_names: tuple[str, ...]) -> tuple[Optional[Any], Optional[str]]:
    """Return the first matching enum member from ``preferred_names``."""
    if enum_cls is None:
        return None, None
    for name in preferred_names:
        if hasattr(enum_cls, name):
            return getattr(enum_cls, name), name
    lookup = {m.name.upper(): m for m in enum_cls}
    for name in preferred_names:
        if name.upper() in lookup:
            member = lookup[name.upper()]
            return member, member.name
    return None, None


class RapidOCRBackend(BibOCRBackend):
    """Recognition-only RapidOCR backend (``use_det=False, use_cls=False, use_rec=True``)."""

    license = "Apache-2.0"

    def __init__(
        self,
        engine_type: str = "onnxruntime",
        max_digits: int = 4,
        device: ComputeDevice = "auto",
    ) -> None:
        normalized = engine_type.strip().lower()
        if normalized not in _SUPPORTED_ENGINES:
            raise ValueError(
                f"Unsupported engine_type '{engine_type}'. Expected one of {_SUPPORTED_ENGINES}."
            )
        self.engine_type = normalized
        self.name = "rapidocr_onnx" if normalized == "onnxruntime" else "rapidocr_openvino"
        self.runtime = normalized
        self.max_digits = max_digits
        self.requested_device: ComputeDevice = normalize_compute_device(device)
        self._device: str = "cpu"
        self._engine: Any = None
        self._api_flavor: str = ""
        self._model_info: dict[str, Any] = {}
        self._status: Optional[BackendStatus] = None

    def is_available(self) -> tuple[bool, Optional[str]]:
        has_v3 = module_installed("rapidocr")
        has_v1 = module_installed("rapidocr_onnxruntime")
        if not has_v3 and not has_v1:
            return False, "Neither 'rapidocr' nor 'rapidocr_onnxruntime' is installed."
        if self.engine_type == "openvino":
            if not has_v3:
                return False, "OpenVINO mode requires 'rapidocr' (>=2.0/3.0)."
            if not module_installed("openvino"):
                return False, "Package 'openvino' is not installed."
        else:
            if not module_installed("onnxruntime"):
                return False, "Package 'onnxruntime' is not installed."
        return True, None

    def _load_v3(self) -> tuple[Any, dict[str, Any]]:
        """Attempt to initialize ``rapidocr`` v2/v3 in strict recognition-only mode."""
        import rapidocr  # noqa: PLC0415
        from rapidocr import RapidOCR  # noqa: PLC0415

        engine_enum = getattr(rapidocr, "EngineType", None)
        ocr_version_enum = getattr(rapidocr, "OCRVersion", None)
        model_type_enum = getattr(rapidocr, "ModelType", None)
        lang_rec_enum = getattr(rapidocr, "LangRec", None)

        if engine_enum is None:
            try:
                from rapidocr.utils.typings import EngineType, LangRec, ModelType, OCRVersion  # noqa: PLC0415

                engine_enum = EngineType
                ocr_version_enum = OCRVersion
                model_type_enum = ModelType
                lang_rec_enum = LangRec
            except Exception:
                pass

        eng_key = "ONNXRUNTIME" if self.engine_type == "onnxruntime" else "OPENVINO"
        eng_val, eng_name = _pick_enum_member(engine_enum, (eng_key,))
        if eng_val is None:
            raise RuntimeError(f"EngineType.{eng_key} is unavailable in installed rapidocr.")

        # Prefer latest mobile/tiny PP-OCR version: v6 (TINY/SMALL) -> v5 (MOBILE) -> v4 (MOBILE)
        attempt_specs: list[tuple[Optional[Any], Optional[str], Optional[Any], Optional[str], Optional[Any], Optional[str]]] = []
        v6_val, v6_name = _pick_enum_member(ocr_version_enum, ("PPOCRV6",))
        if v6_val is not None:
            for mt_key in ("TINY", "SMALL", "MOBILE"):
                mt_val, mt_name = _pick_enum_member(model_type_enum, (mt_key,))
                if mt_val is not None:
                    attempt_specs.append((v6_val, v6_name, mt_val, mt_name, None, "multi"))

        for ver_name in ("PPOCRV5", "PPOCRV4"):
            v_val, v_name = _pick_enum_member(ocr_version_enum, (ver_name,))
            if v_val is not None:
                mt_val, mt_name = _pick_enum_member(model_type_enum, ("MOBILE",))
                lang_val, lang_name = _pick_enum_member(lang_rec_enum, ("EN",))
                attempt_specs.append((v_val, v_name, mt_val, mt_name, lang_val, lang_name))
                lang_ch, lang_ch_name = _pick_enum_member(lang_rec_enum, ("CH",))
                attempt_specs.append((v_val, v_name, mt_val, mt_name, lang_ch, lang_ch_name))

        if not attempt_specs:
            attempt_specs.append((None, None, None, None, None, None))

        pkg_ver = getattr(rapidocr, "__version__", None)
        if not pkg_ver:
            try:
                import importlib.metadata  # noqa: PLC0415

                pkg_ver = importlib.metadata.version("rapidocr")
            except Exception:
                pkg_ver = "unknown"

        ort_gpu_params: dict[str, Any] = {}
        resolved_device = "cpu"
        if self.engine_type == "onnxruntime":
            if self.requested_device == "cpu":
                ort_gpu_params["EngineConfig.onnxruntime.use_cuda"] = False
            else:
                try:
                    import onnxruntime as ort  # noqa: PLC0415

                    providers = list(ort.get_available_providers())
                except Exception:
                    providers = []
                if "CUDAExecutionProvider" in providers:
                    ort_gpu_params["EngineConfig.onnxruntime.use_cuda"] = True
                    resolved_device = "cuda"
                elif self.requested_device == "gpu" and "DmlExecutionProvider" in providers:
                    ort_gpu_params["EngineConfig.onnxruntime.use_dml"] = True
                    resolved_device = "dml"
                else:
                    ort_gpu_params["EngineConfig.onnxruntime.use_cuda"] = False

        last_err: Optional[Exception] = None
        for ver_val, ver_name, mt_val, mt_name, lang_val, lang_name in attempt_specs:
            params: dict[str, Any] = {
                "Global.use_det": False,
                "Global.use_cls": False,
                "Global.use_rec": True,
                "Rec.engine_type": eng_val,
                **ort_gpu_params,
            }
            if ver_val is not None:
                params["Rec.ocr_version"] = ver_val
            if mt_val is not None:
                params["Rec.model_type"] = mt_val
            if lang_val is not None:
                params["Rec.lang_type"] = lang_val

            try:
                engine = RapidOCR(params=params)
                self._device = resolved_device
                info = {
                    "api": "rapidocr",
                    "rapidocr_version": pkg_ver,
                    "engine_type": eng_name,
                    "ocr_version": ver_name or "default",
                    "model_type": mt_name or "default",
                    "lang_type": lang_name or "default",
                }
                return engine, info
            except Exception as exc:
                last_err = exc
                if "Rec.lang_type" in params:
                    params_no_lang = {k: v for k, v in params.items() if k != "Rec.lang_type"}
                    try:
                        engine = RapidOCR(params=params_no_lang)
                        self._device = resolved_device
                        info = {
                            "api": "rapidocr",
                            "rapidocr_version": pkg_ver,
                            "engine_type": eng_name,
                            "ocr_version": ver_name or "default",
                            "model_type": mt_name or "default",
                            "lang_type": "default",
                        }
                        return engine, info
                    except Exception as exc2:
                        last_err = exc2

        raise RuntimeError(f"Failed to initialize rapidocr ({self.engine_type}): {last_err}")

    def _load_legacy_onnx(self) -> tuple[Any, dict[str, Any]]:
        """Fallback loader for ``rapidocr_onnxruntime`` (ONNX Runtime only)."""
        import rapidocr_onnxruntime  # noqa: PLC0415
        from rapidocr_onnxruntime import RapidOCR  # noqa: PLC0415

        engine = RapidOCR()
        info = {
            "api": "rapidocr_onnxruntime",
            "rapidocr_version": getattr(rapidocr_onnxruntime, "__version__", "unknown"),
            "engine_type": "ONNXRUNTIME",
            "ocr_version": "legacy_default",
            "model_type": "default",
            "lang_type": "default",
        }
        return engine, info

    def load(self) -> BackendStatus:
        ok, reason = self.is_available()
        if not ok:
            self._status = BackendStatus(
                name=self.name,
                kind="ocr",
                status="unavailable",
                device="none",
                runtime=self.runtime,
                license=self.license,
                reason=reason,
            )
            return self._status

        rss_before = get_process_rss_mb()
        t0 = time.perf_counter()
        try:
            if module_installed("rapidocr"):
                engine, info = self._load_v3()
                self._api_flavor = "v3"
            elif self.engine_type == "onnxruntime" and module_installed("rapidocr_onnxruntime"):
                engine, info = self._load_legacy_onnx()
                self._api_flavor = "legacy"
            else:
                raise RuntimeError(
                    f"No compatible RapidOCR package available for engine_type='{self.engine_type}'."
                )

            self._engine = engine
            self._model_info = info
            cold_start_ms = (time.perf_counter() - t0) * 1000.0
            rss_after = get_process_rss_mb()
            ram_delta = (
                max(0.0, rss_after - rss_before)
                if rss_before is not None and rss_after is not None
                else None
            )
            self._status = BackendStatus(
                name=self.name,
                kind="ocr",
                status="available",
                device=self._device,
                runtime=self.runtime,
                license=self.license,
                reason=(
                    f"ocr_version={info.get('ocr_version')}, "
                    f"model_type={info.get('model_type')}, "
                    f"api={info.get('api')}"
                ),
                cold_start_ms=cold_start_ms,
                ram_delta_mb=ram_delta,
                vram_peak_mb=None,
            )
        except Exception as exc:
            self._engine = None
            self._status = BackendStatus(
                name=self.name,
                kind="ocr",
                status="unavailable",
                device="cpu",
                runtime=self.runtime,
                license=self.license,
                reason=format_exception(exc),
                cold_start_ms=(time.perf_counter() - t0) * 1000.0,
            )
        return self._status

    @staticmethod
    def _parse_output(output: Any) -> tuple[str, float, Optional[list[float]]]:
        """Extract ``(raw_text, confidence, segment_confidences)`` from RapidOCR output shapes."""
        if output is None:
            return "", 0.0, None

        if hasattr(output, "txts") and hasattr(output, "scores"):
            txts = list(output.txts) if output.txts is not None else []
            scores = list(output.scores) if output.scores is not None else []
            if not txts:
                return "", 0.0, None
            clean_txts = [str(t or "") for t in txts]
            clean_scores = [
                float(max(0.0, min(1.0, float(s)))) if s is not None else 0.0
                for s in scores[: len(clean_txts)]
            ]
            raw_text = "".join(clean_txts).strip()
            conf = sum(clean_scores) / len(clean_scores) if clean_scores else 0.0
            return raw_text, float(max(0.0, min(1.0, conf))), clean_scores or None

        raw_res = output[0] if isinstance(output, tuple) and len(output) >= 1 else output
        if not raw_res:
            return "", 0.0, None

        texts: list[str] = []
        confs: list[float] = []
        if isinstance(raw_res, list):
            for item in raw_res:
                if isinstance(item, (list, tuple)):
                    if len(item) == 2:
                        texts.append(str(item[0] or ""))
                        confs.append(float(max(0.0, min(1.0, float(item[1])))))
                    elif len(item) >= 3:
                        texts.append(str(item[1] or ""))
                        confs.append(float(max(0.0, min(1.0, float(item[2])))))

        raw_text = "".join(texts).strip()
        conf = sum(confs) / len(confs) if confs else 0.0
        return raw_text, float(max(0.0, min(1.0, conf))), confs or None

    def read(self, crop_bgr: np.ndarray) -> OCRResult:
        if self._engine is None:
            raise RuntimeError(f"RapidOCRBackend('{self.engine_type}') is not loaded. Call load() first.")
        if crop_bgr is None or crop_bgr.size == 0 or crop_bgr.ndim < 2:
            return OCRResult(
                text="",
                raw_text="",
                confidence=0.0,
                latency_ms=0.0,
                char_confidences=None,
                metadata={"empty_crop": True, **self._model_info},
            )

        img = np.ascontiguousarray(crop_bgr)
        if img.dtype != np.uint8:
            img = np.clip(img, 0, 255).astype(np.uint8)

        t0 = time.perf_counter()
        output = self._engine(img, use_det=False, use_cls=False, use_rec=True)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        raw_text, conf, seg_confs = self._parse_output(output)
        cleaned = clean_bib_digits(raw_text, max_digits=self.max_digits)

        metadata = {
            "backend": self.name,
            "recognition_only": True,
            **self._model_info,
        }
        return OCRResult(
            text=cleaned,
            raw_text=raw_text,
            confidence=conf,
            latency_ms=latency_ms,
            char_confidences=seg_confs,
            metadata=metadata,
        )

    def close(self) -> None:
        self._engine = None
