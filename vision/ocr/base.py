"""Base interface and shared helpers for cycling bib OCR backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
import importlib.util
import time
from typing import TYPE_CHECKING, Optional

from vision.types import BackendStatus, OCRResult

if TYPE_CHECKING:
    import numpy as np


def clean_bib_digits(raw_text: str, max_digits: int = 4) -> str:
    """Extract ASCII digits from OCR output, rejecting empty or overlong reads.

    Returns ``""`` when no ASCII digits are present or when the digit count
    exceeds ``max_digits``.
    """
    if not raw_text:
        return ""
    digits = "".join(ch for ch in raw_text if "0" <= ch <= "9")
    if not digits or len(digits) > max_digits:
        return ""
    return digits


def module_installed(module_name: str) -> bool:
    """Return True if ``module_name`` is discoverable without importing it."""
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ValueError, ModuleNotFoundError):
        return False


def get_process_rss_mb() -> Optional[float]:
    """Return current process RSS memory in MB using lazy ``psutil`` import."""
    try:
        import psutil  # noqa: PLC0415

        return float(psutil.Process().memory_info().rss) / (1024.0 * 1024.0)
    except Exception:
        return None


def reset_cuda_peak_vram(device: str) -> None:
    """Reset PyTorch peak CUDA memory stats when running on CUDA."""
    if device != "cuda":
        return
    try:
        import torch  # noqa: PLC0415

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        return


def get_cuda_peak_vram_mb(device: str) -> Optional[float]:
    """Return peak CUDA allocated memory in MB, or None when not on CUDA."""
    if device != "cuda":
        return None
    try:
        import torch  # noqa: PLC0415

        if torch.cuda.is_available():
            return float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
    except Exception:
        return None
    return None


def format_exception(exc: BaseException) -> str:
    """Return concise ``ExceptionType: message`` string."""
    msg = str(exc).strip()
    return f"{type(exc).__name__}: {msg}" if msg else type(exc).__name__


class BibOCRBackend(ABC):
    """Minimal decoupled interface for race-bib OCR engines."""

    name: str
    runtime: str
    license: str

    @abstractmethod
    def is_available(self) -> tuple[bool, Optional[str]]:
        """Check whether required packages/runtime are available without heavy loading."""

    @abstractmethod
    def load(self) -> BackendStatus:
        """Load model weights lazily and return backend availability/metrics status."""

    @abstractmethod
    def read(self, crop_bgr: "np.ndarray") -> OCRResult:
        """Recognize race-bib digits from a single BGR image crop."""

    def warmup(self, shape: tuple[int, int, int] = (64, 128, 3), iterations: int = 3) -> float:
        """Run mandatory warmup passes before timing and return total elapsed ms."""
        if iterations <= 0:
            return 0.0
        import numpy as np  # noqa: PLC0415

        dummy = np.full(shape, 235, dtype=np.uint8)
        t0 = time.perf_counter()
        for _ in range(iterations):
            self.read(dummy)
        return (time.perf_counter() - t0) * 1000.0

    def close(self) -> None:
        """Release resources held by the backend (optional override)."""
        return None
