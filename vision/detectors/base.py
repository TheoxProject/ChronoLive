"""Abstract detector interface and shared ROI helper re-export."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Optional

from vision.preprocess import extract_lower_back_bib_roi
from vision.types import BackendStatus, Detection

if TYPE_CHECKING:
    import numpy as np


class BibDetectorBackend(ABC):
    """Minimal decoupled interface implemented by every race-bib detector."""

    name: str
    runtime: str
    license: str

    @abstractmethod
    def is_available(self) -> tuple[bool, Optional[str]]:
        """Check whether required packages/weights are usable without crashing."""

    @abstractmethod
    def load(self) -> BackendStatus:
        """Load model weights lazily and report availability and resource usage."""

    @abstractmethod
    def detect(self, frame_bgr: "np.ndarray") -> list[Detection]:
        """Run detection on a BGR frame and return bib-oriented Detection objects."""

    def warmup(self, shape: tuple[int, int, int] = (720, 1280, 3), iterations: int = 3) -> float:
        """Execute warmup passes before timing and return total elapsed milliseconds."""
        import numpy as np  # noqa: PLC0415

        dummy = np.zeros(shape, dtype=np.uint8)
        n_iters = max(1, int(iterations))
        start = time.perf_counter()
        for _ in range(n_iters):
            self.detect(dummy)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        return float(elapsed_ms)

    def close(self) -> None:
        """Release any allocated resources."""


__all__ = ["BibDetectorBackend", "extract_lower_back_bib_roi"]
