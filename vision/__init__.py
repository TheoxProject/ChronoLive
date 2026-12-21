"""Decoupled cycling race bib capture, tracking, OCR, and consensus package.

All heavy ML and computer-vision imports are strictly lazy so ChronoLive's
core Flask application can start cleanly even when optional vision packages
or model weights are not installed.
"""

from __future__ import annotations

__all__ = [
    "availability",
    "consensus",
    "detectors",
    "ocr",
    "pipeline",
    "preprocess",
    "review",
    "sources",
    "tracking",
    "types",
    "worker",
]
