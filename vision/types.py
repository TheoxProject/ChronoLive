"""Shared immutable data structures and device/path utilities.

Zero third-party imports are executed at module import time so core ChronoLive
code can inspect vision types even without numpy/opencv/torch installed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Optional

if TYPE_CHECKING:
    import numpy as np

BibSide = Literal["auto", "left", "center", "right"]
BibLocSource = Literal["none", "cv", "mem", "det", "plate"]
CrossingDirection = Literal["any", "positive", "negative"]
VALID_CROSSING_DIRECTIONS: tuple[CrossingDirection, ...] = ("any", "positive", "negative")
ComputeDevice = Literal["auto", "cpu", "gpu"]
VALID_COMPUTE_DEVICES: tuple[ComputeDevice, ...] = ("auto", "cpu", "gpu")


def normalize_compute_device(device: Optional[str]) -> ComputeDevice:
    """Normalize user-supplied compute device names to ``'auto' | 'cpu' | 'gpu'``."""
    raw = str(device or "").strip().lower()
    if raw in ("", "auto"):
        return "auto"
    if raw in ("cpu",):
        return "cpu"
    if raw in ("gpu", "cuda"):
        return "gpu"
    raise ValueError(
        f"Unsupported compute device {device!r}; expected one of {VALID_COMPUTE_DEVICES}."
    )

_MAX_VRAM_BYTES = 6 * 1024 * 1024 * 1024  # 6 GiB safety cap


@dataclass(frozen=True)
class BBox:
    """Axis-aligned bounding box in pixel XYXY coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return max(0.0, float(self.x2 - self.x1))

    @property
    def height(self) -> float:
        return max(0.0, float(self.y2 - self.y1))

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) * 0.5, (self.y1 + self.y2) * 0.5)

    @property
    def bottom_center(self) -> tuple[float, float]:
        return ((self.x1 + self.x2) * 0.5, float(self.y2))

    def clamp(self, img_w: int, img_h: int) -> BBox:
        w = max(0.0, float(img_w))
        h = max(0.0, float(img_h))
        x1 = max(0.0, min(w, float(self.x1)))
        y1 = max(0.0, min(h, float(self.y1)))
        x2 = max(x1, min(w, float(self.x2)))
        y2 = max(y1, min(h, float(self.y2)))
        return BBox(x1=x1, y1=y1, x2=x2, y2=y2)

    def to_xyxy(self) -> tuple[float, float, float, float]:
        return (float(self.x1), float(self.y1), float(self.x2), float(self.y2))

    def to_int_xyxy(self) -> tuple[int, int, int, int]:
        ix1 = int(round(self.x1))
        iy1 = int(round(self.y1))
        ix2 = int(round(self.x2))
        iy2 = int(round(self.y2))
        if ix2 < ix1:
            ix2 = ix1
        if iy2 < iy1:
            iy2 = iy1
        return (ix1, iy1, ix2, iy2)

    def crop_from(self, frame_bgr: "np.ndarray") -> "np.ndarray":
        import numpy as np  # noqa: PLC0415

        h, w = frame_bgr.shape[:2]
        clamped = self.clamp(w, h)
        x1 = int(np.floor(clamped.x1))
        y1 = int(np.floor(clamped.y1))
        x2 = int(np.ceil(clamped.x2))
        y2 = int(np.ceil(clamped.y2))
        x1 = max(0, min(w, x1))
        y1 = max(0, min(h, y1))
        x2 = max(x1, min(w, x2))
        y2 = max(y1, min(h, y2))
        return frame_bgr[y1:y2, x1:x2]


@dataclass
class Detection:
    """Single detector output pointing to a localized or ROI race bib."""

    bbox: BBox
    confidence: float
    class_id: int
    class_name: str
    rider_bbox: Optional[BBox] = None
    bicycle_bbox: Optional[BBox] = None
    bib_localized: bool = False
    search_bbox: Optional[BBox] = None
    bib_quad: Optional[tuple[tuple[float, float], ...]] = None
    bib_angle_deg: float = 0.0
    bib_loc_source: BibLocSource = "none"
    bib_loc_score: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class TrackState:
    """Tracked rider state with associated bib ROI and bottom-center history."""

    track_id: int
    rider_bbox: BBox
    bib_bbox: BBox
    confidence: float
    frame_idx: int
    hits: int
    age: int
    time_since_update: int
    bib_localized: bool = False
    bottom_history: list[tuple[int, float, float]] = field(default_factory=list)
    anchor_history: list[tuple[int, float, float, float]] = field(default_factory=list)
    bicycle_bbox: Optional[BBox] = None
    search_bbox: Optional[BBox] = None
    bib_quad: Optional[tuple[tuple[float, float], ...]] = None
    bib_angle_deg: float = 0.0
    bib_loc_source: BibLocSource = "none"
    velocity_xy: tuple[float, float] = (0.0, 0.0)
    canonical_track_id: Optional[int] = None
    appearance_updated: bool = False


@dataclass
class OCRResult:
    """Single OCR engine inference result on a bib crop."""

    text: str
    raw_text: str
    confidence: float
    latency_ms: float
    char_confidences: Optional[list[float]] = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class VoteSample:
    """Single weighted OCR reading attached to a rider track."""

    frame_idx: int
    timestamp_s: float
    text: str
    ocr_confidence: float
    sharpness: float
    det_confidence: float
    bib_localized: bool
    weight: float
    crop_shape: tuple[int, int]
    char_confidences: Optional[tuple[float, ...]] = None


@dataclass
class BibReadEvent:
    """Aggregated multi-frame bib reading emitted for a finished/confirmed track."""

    track_id: int
    bib_number: Optional[str]
    confidence: float
    votes_count: int
    agreement_ratio: float
    weighted_agreement: float
    in_start_list: Optional[bool]
    first_seen_frame: int
    last_seen_frame: int
    first_seen_ts_s: float
    last_seen_ts_s: float
    best_frame_idx: int
    best_sharpness: float
    crossing_frame: Optional[int] = None
    crossing_ts_s: Optional[float] = None
    top_candidates: list[tuple[str, float]] = field(default_factory=list)
    status: Literal["confirmed", "tentative", "unresolved"] = "unresolved"
    best_frame_ts_s: Optional[float] = None


@dataclass
class BackendStatus:
    """Availability and resource telemetry for a detector or OCR backend."""

    name: str
    kind: Literal["detector", "ocr"]
    status: Literal["available", "unavailable"]
    device: str
    runtime: str
    license: str
    reason: Optional[str] = None
    cold_start_ms: Optional[float] = None
    ram_delta_mb: Optional[float] = None
    vram_peak_mb: Optional[float] = None


def resolve_video_path(path: str | Path) -> Path:
    """Resolve a video path, tolerating videoIA.mp4 / video_ia.mp4 casing/underscore."""
    candidate = Path(path)
    if candidate.exists():
        return candidate

    name_lower = candidate.name.lower()
    if name_lower == "video_ia.mp4":
        sibling = candidate.with_name("videoIA.mp4")
        if sibling.exists():
            return sibling
    elif name_lower == "videoia.mp4":
        sibling = candidate.with_name("video_ia.mp4")
        if sibling.exists():
            return sibling

    return candidate


def select_torch_device(preferred: ComputeDevice = "auto") -> str:
    """Lazily select 'cuda' (with <= 6 GiB VRAM cap when applicable) or 'cpu'."""
    if normalize_compute_device(preferred) == "cpu":
        return "cpu"

    try:
        import torch  # noqa: PLC0415
    except Exception:
        return "cpu"

    try:
        if not torch.cuda.is_available():
            return "cpu"
        props = torch.cuda.get_device_properties(0)
        total_mem = int(getattr(props, "total_memory", 0))
        if total_mem > _MAX_VRAM_BYTES:
            fraction = min(1.0, max(0.05, _MAX_VRAM_BYTES / float(total_mem)))
            try:
                torch.cuda.set_per_process_memory_fraction(fraction, device=0)
            except Exception:
                pass
        return "cuda"
    except Exception:
        return "cpu"
