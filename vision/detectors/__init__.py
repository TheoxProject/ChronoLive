"""Detector registry and lazy factory."""

from __future__ import annotations

from typing import Any

from vision.types import BibSide

LIST_DETECTORS: tuple[str, ...] = (
    "yolo26n",
    "yolo26s",
    "yolo11n",
    "yolo26n_openvino",
    "yolo26s_openvino",
    "yolo11n_openvino",
    "rfdetr_nano",
    "rfdetr_small",
)


def create_detector(name: str, bib_side: BibSide = "auto", **kwargs: Any) -> Any:
    """Instantiate a detector backend by name using lazy imports."""
    if name in (
        "yolo26n",
        "yolo26s",
        "yolo11n",
        "yolo26n_openvino",
        "yolo26s_openvino",
        "yolo11n_openvino",
    ):
        from vision.detectors.yolo_detector import YOLOBibDetector  # noqa: PLC0415

        return YOLOBibDetector(variant=name, bib_side=bib_side, **kwargs)

    if name in ("rfdetr_nano", "rfdetr_small"):
        from vision.detectors.rfdetr_detector import RFDETRBibDetector  # noqa: PLC0415

        return RFDETRBibDetector(variant=name, bib_side=bib_side, **kwargs)

    raise ValueError(f"Unknown detector {name!r}; expected one of {LIST_DETECTORS}")


__all__ = ["LIST_DETECTORS", "create_detector"]
