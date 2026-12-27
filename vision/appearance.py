"""Lightweight pluggable visual Re-ID descriptors for peloton rider tracking.

Strictly lazy regarding CV/NumPy imports so importing this module at Flask
startup never pulls OpenCV, NumPy, or deep-learning runtimes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Protocol, runtime_checkable

from vision.types import BBox

if TYPE_CHECKING:
    import numpy as np


@runtime_checkable
class AppearanceExtractor(Protocol):
    """Pluggable appearance feature extractor interface (color histograms or neural Re-ID)."""

    def extract(self, frame_bgr: "np.ndarray", rider_bbox: BBox) -> Optional["np.ndarray"]:
        """Extract an L2-normalized 1D float32 appearance vector for ``rider_bbox``."""
        ...

    def distance(self, feat_a: "np.ndarray", feat_b: "np.ndarray") -> float:
        """Compute normalized appearance dissimilarity in ``[0.0, 1.0]`` (0 = identical)."""
        ...


def blend_appearance(
    prev_feat: Optional["np.ndarray"],
    new_feat: Optional["np.ndarray"],
    alpha: float = 0.25,
) -> Optional["np.ndarray"]:
    """EMA-blend two L2-normalized appearance vectors and re-normalize to unit length."""
    if new_feat is None:
        return prev_feat
    if prev_feat is None:
        return new_feat

    import numpy as np  # noqa: PLC0415

    a = float(max(0.0, min(1.0, alpha)))
    blended = (1.0 - a) * np.asarray(prev_feat, dtype=np.float32) + a * np.asarray(
        new_feat, dtype=np.float32
    )
    norm = float(np.linalg.norm(blended))
    if norm <= 1e-8:
        return prev_feat
    return (blended / norm).astype(np.float32)


class ThreeBandColorAppearanceExtractor:
    """Zero-NN 3-band HSV/Lab histogram descriptor (helmet / jersey / shorts-bike).

    Splits the inner torso column of a rider box into three anatomical bands:
    - Helmet / head (``0.00..0.18``, weight ``0.35``): separates teammates in identical kits.
    - Jersey / torso (``0.18..0.56``, weight ``0.45``): primary kit cue, masking out
      bright low-saturation white paper bibs unless the jersey itself is predominantly white.
    - Shorts / bike frame (``0.56..0.88``, weight ``0.20``): secondary lower-body/frame cue.

    Each band yields a 32-bin descriptor (16 Hue + 8 Saturation + 8 Lab-Lightness),
    concatenated into a weighted 96-dim L2-normalized ``float32`` vector.
    """

    _BANDS: tuple[tuple[float, float, float, bool], ...] = (
        (0.00, 0.18, 0.35, False),  # helmet
        (0.18, 0.56, 0.45, True),   # jersey (mask white paper bib when non-white jersey)
        (0.56, 0.88, 0.20, False),  # shorts / bike frame
    )

    def __init__(
        self,
        *,
        canonical_size: tuple[int, int] = (48, 96),
        inner_x_margin: float = 0.15,
        hue_bins: int = 16,
        sat_bins: int = 8,
        light_bins: int = 8,
        min_box_px: int = 12,
    ) -> None:
        self.canonical_size = (max(8, int(canonical_size[0])), max(16, int(canonical_size[1])))
        self.inner_x_margin = float(max(0.0, min(0.35, inner_x_margin)))
        self.hue_bins = int(hue_bins)
        self.sat_bins = int(sat_bins)
        self.light_bins = int(light_bins)
        self.min_box_px = int(min_box_px)

    def _band_descriptor(
        self,
        hsv_band: "np.ndarray",
        l_band: "np.ndarray",
        *,
        mask_white_bib: bool,
    ) -> "np.ndarray":
        import cv2  # noqa: PLC0415
        import numpy as np  # noqa: PLC0415

        total_bins = self.hue_bins + self.sat_bins + self.light_bins
        if hsv_band.size == 0 or l_band.size == 0:
            return np.zeros(total_bins, dtype=np.float32)

        s_ch = hsv_band[:, :, 1]
        v_ch = hsv_band[:, :, 2]

        base_mask: Optional[np.ndarray] = None
        if mask_white_bib:
            non_bib = ~((s_ch < 45) & (v_ch > 185))
            # Keep mask only if at least 20% of torso is non-white (preserves white jerseys).
            if int(np.count_nonzero(non_bib)) >= max(12, int(0.20 * non_bib.size)):
                base_mask = non_bib.astype(np.uint8) * 255

        # Hue is meaningful only on chromatic pixels (S >= 30).
        chrom = s_ch >= 30
        if base_mask is not None:
            hue_mask = ((base_mask > 0) & chrom).astype(np.uint8) * 255
        else:
            hue_mask = chrom.astype(np.uint8) * 255

        if int(np.count_nonzero(hue_mask)) > 0:
            h_hist = cv2.calcHist([hsv_band], [0], hue_mask, [self.hue_bins], [0, 180]).reshape(-1)
            h_sum = float(h_hist.sum())
            if h_sum > 0.0:
                h_hist = (h_hist / h_sum).astype(np.float32)
            # Scale hue energy by chromatic pixel fraction so monochrome kits rely on S/L.
            chrom_ratio = float(np.count_nonzero(hue_mask)) / float(
                max(1, int(np.count_nonzero(base_mask)) if base_mask is not None else chrom.size)
            )
            h_hist = h_hist * float(min(1.0, chrom_ratio * 1.25))
        else:
            h_hist = np.zeros(self.hue_bins, dtype=np.float32)

        s_hist = cv2.calcHist([hsv_band], [1], base_mask, [self.sat_bins], [0, 256]).reshape(-1)
        s_sum = float(s_hist.sum())
        if s_sum > 0.0:
            s_hist = (s_hist / s_sum).astype(np.float32)
        else:
            s_hist = np.zeros(self.sat_bins, dtype=np.float32)

        l_hist = cv2.calcHist([l_band], [0], base_mask, [self.light_bins], [0, 256]).reshape(-1)
        l_sum = float(l_hist.sum())
        if l_sum > 0.0:
            l_hist = (l_hist / l_sum).astype(np.float32)
        else:
            l_hist = np.zeros(self.light_bins, dtype=np.float32)

        vec = np.concatenate([h_hist, s_hist * 0.75, l_hist * 0.75]).astype(np.float32)
        norm = float(np.linalg.norm(vec))
        if norm > 1e-8:
            vec /= norm
        return vec

    def extract(self, frame_bgr: "np.ndarray", rider_bbox: BBox) -> Optional["np.ndarray"]:
        """Extract a weighted 3-band HSV/Lab descriptor from ``rider_bbox``."""
        if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
            return None

        import cv2  # noqa: PLC0415
        import numpy as np  # noqa: PLC0415

        img_h, img_w = frame_bgr.shape[:2]
        clamped = rider_bbox.clamp(img_w, img_h)
        if clamped.width < self.min_box_px or clamped.height < self.min_box_px:
            return None

        # Trim outer horizontal edges to reduce road/spectator bleed.
        mx = clamped.width * self.inner_x_margin
        inner = BBox(
            x1=clamped.x1 + mx,
            y1=clamped.y1,
            x2=clamped.x2 - mx,
            y2=clamped.y2,
        ).clamp(img_w, img_h)
        crop = inner.crop_from(frame_bgr)
        if crop.size == 0 or crop.shape[0] < 8 or crop.shape[1] < 4:
            return None

        if crop.ndim == 2:
            crop_bgr = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
        elif crop.shape[2] == 4:
            crop_bgr = cv2.cvtColor(crop, cv2.COLOR_BGRA2BGR)
        else:
            crop_bgr = crop

        cw, ch = self.canonical_size
        resized = cv2.resize(crop_bgr, (cw, ch), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
        lab_l = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB)[:, :, 0]

        parts: list[np.ndarray] = []
        for fy1, fy2, weight, mask_bib in self._BANDS:
            y1 = max(0, min(ch - 1, int(round(fy1 * ch))))
            y2 = max(y1 + 1, min(ch, int(round(fy2 * ch))))
            desc = self._band_descriptor(hsv[y1:y2, :], lab_l[y1:y2, :], mask_white_bib=mask_bib)
            parts.append(desc * float(weight))

        full = np.concatenate(parts).astype(np.float32)
        norm = float(np.linalg.norm(full))
        if norm <= 1e-8:
            return None
        return (full / norm).astype(np.float32)

    def distance(self, feat_a: "np.ndarray", feat_b: "np.ndarray") -> float:
        """Return normalized cosine distance in ``[0.0, 1.0]``."""
        import numpy as np  # noqa: PLC0415

        a = np.asarray(feat_a, dtype=np.float32)
        b = np.asarray(feat_b, dtype=np.float32)
        if a.shape != b.shape or a.size == 0:
            return 1.0
        dot = float(np.dot(a, b))
        return float(max(0.0, min(1.0, 0.5 * (1.0 - dot))))
