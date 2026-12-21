"""OCR engine factory and registry using lazy imports (EasyOCR excluded)."""

from __future__ import annotations

from typing import Any

from vision.ocr.base import BibOCRBackend, clean_bib_digits

LIST_OCR_ENGINES: tuple[str, ...] = (
    "rapidocr_openvino",
    "rapidocr_onnx",
    "parseq_tiny",
    "parseq",
)


def create_ocr_backend(name: str, **kwargs: Any) -> BibOCRBackend:
    """Instantiate an OCR backend by registry name with lazy imports."""
    key = name.strip().lower()
    if key == "rapidocr_openvino":
        from vision.ocr.rapidocr_backend import RapidOCRBackend  # noqa: PLC0415

        return RapidOCRBackend(engine_type="openvino", **kwargs)
    if key == "rapidocr_onnx":
        from vision.ocr.rapidocr_backend import RapidOCRBackend  # noqa: PLC0415

        return RapidOCRBackend(engine_type="onnxruntime", **kwargs)
    if key in ("parseq_tiny", "parseq"):
        from vision.ocr.parseq_backend import PARSeqBackend  # noqa: PLC0415

        return PARSeqBackend(variant=key, **kwargs)
    raise ValueError(
        f"Unknown OCR backend '{name}'. Available engines: {LIST_OCR_ENGINES}."
    )


__all__ = ["BibOCRBackend", "LIST_OCR_ENGINES", "clean_bib_digits", "create_ocr_backend"]
