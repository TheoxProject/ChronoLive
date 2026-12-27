"""Hybrid peloton multi-object tracker: dt-aware Kalman, DIoU, OC-SORT (OCM/ORU/OCR) & Re-ID."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from typing import Optional

import numpy as np
from scipy.optimize import linear_sum_assignment

from vision.appearance import (
    AppearanceExtractor,
    ThreeBandColorAppearanceExtractor,
    blend_appearance,
)
from vision.types import BBox, Detection, TrackState

_INF_COST = 1e6


def _bbox_to_measurement(bbox: BBox) -> np.ndarray:
    w = max(1.0, bbox.width)
    h = max(1.0, bbox.height)
    cx = bbox.x1 + 0.5 * w
    cy = bbox.y1 + 0.5 * h
    a = w / h
    return np.array([cx, cy, a, h], dtype=np.float64)


def _state_to_bbox(mean: np.ndarray) -> BBox:
    cx, cy, a, h = float(mean[0]), float(mean[1]), float(mean[2]), float(mean[3])
    safe_h = max(1.0, h)
    safe_a = max(0.05, a)
    w = safe_a * safe_h
    return BBox(
        x1=cx - 0.5 * w,
        y1=cy - 0.5 * safe_h,
        x2=cx + 0.5 * w,
        y2=cy + 0.5 * safe_h,
    )


def _compute_iou_and_diou_matrices(
    boxes_a: list[BBox],
    boxes_b: list[BBox],
) -> tuple[np.ndarray, np.ndarray]:
    if not boxes_a or not boxes_b:
        empty = np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)
        return empty, empty.copy()

    arr_a = np.array([b.to_xyxy() for b in boxes_a], dtype=np.float64)
    arr_b = np.array([b.to_xyxy() for b in boxes_b], dtype=np.float64)

    x1 = np.maximum(arr_a[:, None, 0], arr_b[None, :, 0])
    y1 = np.maximum(arr_a[:, None, 1], arr_b[None, :, 1])
    x2 = np.minimum(arr_a[:, None, 2], arr_b[None, :, 2])
    y2 = np.minimum(arr_a[:, None, 3], arr_b[None, :, 3])

    inter_w = np.maximum(0.0, x2 - x1)
    inter_h = np.maximum(0.0, y2 - y1)
    inter = inter_w * inter_h

    area_a = np.maximum(0.0, arr_a[:, 2] - arr_a[:, 0]) * np.maximum(0.0, arr_a[:, 3] - arr_a[:, 1])
    area_b = np.maximum(0.0, arr_b[:, 2] - arr_b[:, 0]) * np.maximum(0.0, arr_b[:, 3] - arr_b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    iou = np.where(union > 0.0, inter / union, 0.0)

    # Center distance squared (rho^2) normalized by smallest enclosing box diagonal squared (c^2).
    cx_a = 0.5 * (arr_a[:, 0] + arr_a[:, 2])
    cy_a = 0.5 * (arr_a[:, 1] + arr_a[:, 3])
    cx_b = 0.5 * (arr_b[:, 0] + arr_b[:, 2])
    cy_b = 0.5 * (arr_b[:, 1] + arr_b[:, 3])
    rho2 = (cx_a[:, None] - cx_b[None, :]) ** 2 + (cy_a[:, None] - cy_b[None, :]) ** 2

    ex1 = np.minimum(arr_a[:, None, 0], arr_b[None, :, 0])
    ey1 = np.minimum(arr_a[:, None, 1], arr_b[None, :, 1])
    ex2 = np.maximum(arr_a[:, None, 2], arr_b[None, :, 2])
    ey2 = np.maximum(arr_a[:, None, 3], arr_b[None, :, 3])
    c2 = np.maximum((ex2 - ex1) ** 2 + (ey2 - ey1) ** 2, 1e-6)

    diou = iou - (rho2 / c2)
    return iou, diou


def _compute_iou_matrix(boxes_a: list[BBox], boxes_b: list[BBox]) -> np.ndarray:
    iou, _ = _compute_iou_and_diou_matrices(boxes_a, boxes_b)
    return iou


def _compute_max_self_overlap(boxes: list[BBox]) -> list[float]:
    """Return each box's highest IoU against any other box in the same frame."""
    n = len(boxes)
    if n <= 1:
        return [0.0] * n
    mat = _compute_iou_matrix(boxes, boxes)
    np.fill_diagonal(mat, 0.0)
    return [float(v) for v in np.max(mat, axis=1).tolist()]


class _KalmanBoxFilter:
    """dt-aware constant-velocity 8-state Kalman filter for [cx, cy, a, h, vx, vy, va, vh]."""

    _UPDATE_MAT = np.eye(4, 8, dtype=np.float64)
    _STD_WEIGHT_POSITION = 1.0 / 20.0
    _STD_WEIGHT_VELOCITY = 1.0 / 160.0

    @staticmethod
    def _motion_matrix(dt_steps: float) -> np.ndarray:
        mat = np.eye(8, dtype=np.float64)
        for i in range(4):
            mat[i, i + 4] = float(dt_steps)
        return mat

    @classmethod
    def initiate(cls, measurement: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean = np.zeros(8, dtype=np.float64)
        mean[:4] = measurement
        h = max(1.0, float(measurement[3]))
        std = np.array(
            [
                2.0 * cls._STD_WEIGHT_POSITION * h,
                2.0 * cls._STD_WEIGHT_POSITION * h,
                1e-2,
                2.0 * cls._STD_WEIGHT_POSITION * h,
                10.0 * cls._STD_WEIGHT_VELOCITY * h,
                10.0 * cls._STD_WEIGHT_VELOCITY * h,
                1e-5,
                10.0 * cls._STD_WEIGHT_VELOCITY * h,
            ],
            dtype=np.float64,
        )
        covariance = np.diag(np.square(std))
        return mean, covariance

    @classmethod
    def predict(
        cls,
        mean: np.ndarray,
        covariance: np.ndarray,
        dt_steps: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        dt = float(max(0.1, min(12.0, dt_steps)))
        sqrt_dt = math.sqrt(dt)
        h = max(1.0, float(mean[3]))
        std_pos = [
            cls._STD_WEIGHT_POSITION * h * dt,
            cls._STD_WEIGHT_POSITION * h * dt,
            1e-2 * dt,
            cls._STD_WEIGHT_POSITION * h * dt,
        ]
        std_vel = [
            cls._STD_WEIGHT_VELOCITY * h * sqrt_dt,
            cls._STD_WEIGHT_VELOCITY * h * sqrt_dt,
            1e-5 * sqrt_dt,
            cls._STD_WEIGHT_VELOCITY * h * sqrt_dt,
        ]
        motion_mat = cls._motion_matrix(dt)
        motion_cov = np.diag(np.square(np.r_[std_pos, std_vel]))
        next_mean = motion_mat @ mean
        next_cov = motion_mat @ covariance @ motion_mat.T + motion_cov
        if next_mean[2] < 0.05:
            next_mean[2] = 0.05
        if next_mean[3] < 1.0:
            next_mean[3] = 1.0
        return next_mean, next_cov

    @classmethod
    def update(
        cls,
        mean: np.ndarray,
        covariance: np.ndarray,
        measurement: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        h = max(1.0, float(mean[3]))
        std = np.array(
            [
                cls._STD_WEIGHT_POSITION * h,
                cls._STD_WEIGHT_POSITION * h,
                1e-1,
                cls._STD_WEIGHT_POSITION * h,
            ],
            dtype=np.float64,
        )
        innovation_cov = np.diag(np.square(std))
        projected_mean = cls._UPDATE_MAT @ mean
        projected_cov = cls._UPDATE_MAT @ covariance @ cls._UPDATE_MAT.T + innovation_cov

        kalman_gain = np.linalg.solve(projected_cov, cls._UPDATE_MAT @ covariance).T
        innovation = measurement - projected_mean
        new_mean = mean + kalman_gain @ innovation
        new_cov = covariance - kalman_gain @ projected_cov @ kalman_gain.T
        if new_mean[2] < 0.05:
            new_mean[2] = 0.05
        if new_mean[3] < 1.0:
            new_mean[3] = 1.0
        return new_mean, new_cov


def compute_crossing_anchor(
    rider_bbox: BBox,
    bicycle_bbox: Optional[BBox] = None,
    velocity_xy: tuple[float, float] = (0.0, 0.0),
) -> tuple[float, float]:
    """Select the bike front leading-edge anchor when associated, else ``rider_bbox.bottom_center``."""
    if bicycle_bbox is not None and bicycle_bbox.width >= 4.0 and bicycle_bbox.height >= 4.0:
        vx, vy = float(velocity_xy[0]), float(velocity_xy[1])
        if vx > 1.5:
            ax = float(bicycle_bbox.x2)
        elif vx < -1.5:
            ax = float(bicycle_bbox.x1)
        else:
            ax = float(bicycle_bbox.center[0])
        ay = (
            float(bicycle_bbox.y2)
            if vy >= -1.5
            else float(bicycle_bbox.y1 + 0.80 * bicycle_bbox.height)
        )
        return (ax, ay)
    return rider_bbox.bottom_center


@dataclass
class ExpiredTrackInfo:
    """Snapshot of an aged-out track retained briefly for kinematic/bib tracklet stitching."""

    track_id: int
    last_seen_frame: int
    last_seen_ts_s: float
    last_bbox: BBox
    velocity_px_per_s: tuple[float, float]
    appearance_feat: Optional[np.ndarray] = None


@dataclass
class _InternalTrack:
    track_id: int
    mean: np.ndarray
    covariance: np.ndarray
    rider_bbox: BBox
    bib_bbox: BBox
    confidence: float
    frame_idx: int
    hits: int
    age: int
    time_since_update: int
    bib_localized: bool
    last_obs_meas: np.ndarray
    last_obs_bbox: BBox
    last_obs_mean: np.ndarray
    last_obs_cov: np.ndarray
    last_obs_frame: int
    last_obs_ts_s: float
    bottom_history: list[tuple[int, float, float]] = field(default_factory=list)
    anchor_history: list[tuple[int, float, float, float]] = field(default_factory=list)
    bicycle_bbox: Optional[BBox] = None
    obs_history: deque[tuple[float, float, float]] = field(default_factory=lambda: deque(maxlen=6))
    search_bbox: Optional[BBox] = None
    bib_quad: Optional[tuple[tuple[float, float], ...]] = None
    bib_angle_deg: float = 0.0
    bib_loc_source: str = "none"
    appearance_feat: Optional[np.ndarray] = None
    appearance_hits: int = 0
    appearance_updated: bool = False

    def predicted_bbox(self) -> BBox:
        return _state_to_bbox(self.mean)

    def observed_direction(self) -> Optional[tuple[float, float]]:
        """OC-SORT velocity direction vector from recent real observations."""
        if len(self.obs_history) < 2:
            return None
        # Compare latest observation against an earlier real observation (up to 3 steps back).
        anchor_idx = max(0, len(self.obs_history) - 4)
        _, ox0, oy0 = self.obs_history[anchor_idx]
        _, ox1, oy1 = self.obs_history[-1]
        dx = ox1 - ox0
        dy = oy1 - oy0
        norm = math.hypot(dx, dy)
        if norm < 3.0:
            return None
        return (dx / norm, dy / norm)

    def to_state(self) -> TrackState:
        return TrackState(
            track_id=self.track_id,
            rider_bbox=self.rider_bbox,
            bib_bbox=self.bib_bbox,
            confidence=self.confidence,
            frame_idx=self.frame_idx,
            hits=self.hits,
            age=self.age,
            time_since_update=self.time_since_update,
            bib_localized=self.bib_localized,
            bottom_history=list(self.bottom_history),
            anchor_history=list(self.anchor_history),
            bicycle_bbox=self.bicycle_bbox,
            search_bbox=self.search_bbox,
            bib_quad=self.bib_quad,
            bib_angle_deg=self.bib_angle_deg,
            bib_loc_source=self.bib_loc_source,  # type: ignore[arg-type]
            velocity_xy=(float(self.mean[4]), float(self.mean[5])),
            appearance_updated=bool(self.appearance_updated),
        )


class ByteTrackTracker:
    """Two-stage + OC-SORT hybrid rider tracker with dt-Kalman, DIoU, and pluggable Re-ID.

    Backward-compatible with the original ``ByteTrackTracker`` constructor and
    ``update(detections, frame_idx, timestamp_s)`` signature. Passing ``frame_bgr``
    enables 3-band HSV/Lab (or custom ``AppearanceExtractor``) visual Re-ID with an
    overlap anti-pollution guard.
    """

    def __init__(
        self,
        track_high_thresh: float = 0.45,
        track_low_thresh: float = 0.15,
        match_thresh: float = 0.25,
        low_match_thresh: float = 0.20,
        track_buffer: int = 15,
        *,
        appearance_extractor: Optional[AppearanceExtractor] = None,
        enable_appearance: bool = True,
        appearance_weight: float = 0.45,
        appearance_ema_alpha: float = 0.25,
        appearance_overlap_guard: float = 0.20,
        appearance_recover_thresh: float = 0.32,
        appearance_reject_thresh: float = 0.68,
        vdc_weight: float = 0.15,
        diou_recover_thresh: float = -0.22,
        ocr_iou_thresh: float = 0.20,
        nominal_dt_s: Optional[float] = None,
    ) -> None:
        self.track_high_thresh = float(track_high_thresh)
        self.track_low_thresh = float(track_low_thresh)
        self.match_thresh = float(match_thresh)
        self.low_match_thresh = float(low_match_thresh)
        self.track_buffer = int(track_buffer)

        self.enable_appearance = bool(enable_appearance)
        self.appearance_extractor: Optional[AppearanceExtractor] = (
            appearance_extractor
            if appearance_extractor is not None
            else (ThreeBandColorAppearanceExtractor() if self.enable_appearance else None)
        )
        self.appearance_weight = float(appearance_weight)
        self.appearance_ema_alpha = float(appearance_ema_alpha)
        self.appearance_overlap_guard = float(appearance_overlap_guard)
        self.appearance_recover_thresh = float(appearance_recover_thresh)
        self.appearance_reject_thresh = float(appearance_reject_thresh)
        self.vdc_weight = float(vdc_weight)
        self.diou_recover_thresh = float(diou_recover_thresh)
        self.ocr_iou_thresh = float(ocr_iou_thresh)

        self._explicit_nominal_dt_s = float(nominal_dt_s) if nominal_dt_s is not None else None
        self._nominal_dt_s: float = self._explicit_nominal_dt_s or (1.0 / 30.0)
        self._dt_history: deque[float] = deque(maxlen=30)
        self._last_timestamp_s: Optional[float] = None

        self._next_id: int = 1
        self._tracks: list[_InternalTrack] = []
        self._expired_track_ids: list[int] = []
        self._expired_tracks: list[ExpiredTrackInfo] = []

    def reset(self) -> None:
        self._next_id = 1
        self._tracks.clear()
        self._expired_track_ids.clear()
        self._expired_tracks.clear()
        self._dt_history.clear()
        self._last_timestamp_s = None
        self._nominal_dt_s = self._explicit_nominal_dt_s or (1.0 / 30.0)

    def pop_expired_track_ids(self) -> list[int]:
        """Return and clear track IDs aged out since the previous call."""
        expired = list(self._expired_track_ids)
        self._expired_track_ids.clear()
        return expired

    def pop_expired_tracks(self) -> list[ExpiredTrackInfo]:
        """Return and clear rich expired-track snapshots (for tracklet stitching)."""
        expired = list(self._expired_tracks)
        self._expired_tracks.clear()
        return expired

    def get_all_track_ids(self) -> list[int]:
        """Return IDs of all currently tracked or buffered tracks."""
        return [t.track_id for t in self._tracks]

    def get_track_appearance(self, track_id: int) -> Optional[np.ndarray]:
        """Return the current EMA appearance descriptor for ``track_id`` if available."""
        for tr in self._tracks:
            if tr.track_id == int(track_id):
                return tr.appearance_feat
        return None

    def get_track_kinematics(self, track_id: int) -> Optional[tuple[BBox, tuple[float, float]]]:
        """Return ``(last_bbox, velocity_px_per_s)`` for an active track."""
        for tr in self._tracks:
            if tr.track_id == int(track_id):
                nom = max(self._nominal_dt_s, 1e-4)
                return tr.rider_bbox, (float(tr.mean[4]) / nom, float(tr.mean[5]) / nom)
        return None

    def _compute_dt_steps(self, timestamp_s: float) -> float:
        ts = float(timestamp_s)
        if self._last_timestamp_s is None:
            self._last_timestamp_s = ts
            return 1.0

        dt_s = ts - self._last_timestamp_s
        self._last_timestamp_s = ts
        if dt_s <= 1e-6 or dt_s > 5.0:
            return 1.0

        if self._explicit_nominal_dt_s is None:
            self._dt_history.append(dt_s)
            if len(self._dt_history) == 1:
                self._nominal_dt_s = float(np.clip(dt_s, 1.0 / 240.0, 0.5))
            else:
                # 25th percentile robustly tracks true base FPS even across bursts of dropped frames.
                p25 = float(np.percentile(np.asarray(self._dt_history, dtype=np.float64), 25))
                self._nominal_dt_s = float(np.clip(p25, 1.0 / 240.0, 0.5))

        return float(np.clip(dt_s / max(self._nominal_dt_s, 1e-5), 0.25, 12.0))

    def _extract_det_features(
        self,
        detections: list[Detection],
        frame_bgr: Optional[np.ndarray],
    ) -> list[Optional[np.ndarray]]:
        if (
            frame_bgr is None
            or not self.enable_appearance
            or self.appearance_extractor is None
            or not detections
        ):
            return [None] * len(detections)

        feats: list[Optional[np.ndarray]] = []
        for det in detections:
            box = det.rider_bbox if det.rider_bbox is not None else det.bbox
            try:
                feats.append(self.appearance_extractor.extract(frame_bgr, box))
            except Exception:
                feats.append(None)
        return feats

    def _match_candidates(
        self,
        tracks: list[_InternalTrack],
        detections: list[Detection],
        det_feats: list[Optional[np.ndarray]],
        *,
        min_iou: float,
        use_last_obs: bool = False,
        dt_steps: float = 1.0,
        allow_diou_recovery: bool = True,
    ) -> tuple[list[tuple[int, int]], list[int], list[int]]:
        if not tracks or not detections:
            return [], list(range(len(tracks))), list(range(len(detections)))

        track_boxes = [t.last_obs_bbox if use_last_obs else t.predicted_bbox() for t in tracks]
        det_boxes = [d.rider_bbox if d.rider_bbox is not None else d.bbox for d in detections]
        iou_mat, diou_mat = _compute_iou_and_diou_matrices(track_boxes, det_boxes)

        n_tr = len(tracks)
        n_det = len(detections)
        cost_matrix = np.full((n_tr, n_det), _INF_COST, dtype=np.float64)

        for r, tr in enumerate(tracks):
            v_obs = None if use_last_obs else tr.observed_direction()
            last_cx, last_cy = tr.last_obs_bbox.center
            tr_feat = tr.appearance_feat

            for c, det in enumerate(detections):
                iou = float(iou_mat[r, c])
                diou = float(diou_mat[r, c])
                det_feat = det_feats[c]

                has_app = (
                    tr_feat is not None
                    and det_feat is not None
                    and self.appearance_extractor is not None
                )
                app_dist = (
                    float(self.appearance_extractor.distance(tr_feat, det_feat))  # type: ignore[union-attr]
                    if has_app
                    else 0.0
                )

                # Geometric & appearance eligibility gate
                spatial_ok = iou >= min_iou
                if not spatial_ok and allow_diou_recovery and diou >= self.diou_recover_thresh:
                    if has_app and app_dist <= self.appearance_recover_thresh:
                        spatial_ok = True
                    elif (not has_app) and (tr.time_since_update > 1 or dt_steps > 1.5 or use_last_obs):
                        # Permit DIoU recovery across dropped frames or post-occlusion even without Re-ID.
                        spatial_ok = diou >= -0.15

                if not spatial_ok:
                    continue

                # Veto glaring color mismatches unless spatial overlap is overwhelmingly strong.
                if has_app and app_dist > self.appearance_reject_thresh and iou < 0.60:
                    continue

                # Base spatial cost from DIoU (smooth even when boxes barely touch).
                spatial_cost = 1.0 - diou

                # OC-SORT OCM velocity direction consistency penalty.
                vdc_cost = 0.0
                if v_obs is not None:
                    dcx, dcy = det_boxes[c].center
                    dx = dcx - last_cx
                    dy = dcy - last_cy
                    norm = math.hypot(dx, dy)
                    if norm >= 3.0:
                        cos_sim = max(-1.0, min(1.0, (v_obs[0] * dx + v_obs[1] * dy) / norm))
                        vdc_cost = 0.5 * (1.0 - cos_sim) * float(det.confidence)

                total_cost = spatial_cost + self.vdc_weight * vdc_cost
                if has_app:
                    total_cost += self.appearance_weight * app_dist

                cost_matrix[r, c] = total_cost

        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        matches: list[tuple[int, int]] = []
        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()

        for r, c in zip(row_ind.tolist(), col_ind.tolist()):
            if cost_matrix[r, c] < (_INF_COST * 0.5):
                matches.append((r, c))
                matched_tracks.add(r)
                matched_dets.add(c)

        unmatched_tracks = [i for i in range(n_tr) if i not in matched_tracks]
        unmatched_dets = [j for j in range(n_det) if j not in matched_dets]
        return matches, unmatched_tracks, unmatched_dets

    def _apply_match(
        self,
        track: _InternalTrack,
        det: Detection,
        det_feat: Optional[np.ndarray],
        det_max_overlap: float,
        frame_idx: int,
        timestamp_s: float,
    ) -> None:
        rider_box = det.rider_bbox if det.rider_bbox is not None else det.bbox
        meas = _bbox_to_measurement(rider_box)

        # OC-SORT ORU: if re-acquired after an occlusion gap, replay virtual linear trajectory
        # from the last real observation to erase coasting velocity drift.
        prev_tsu = track.time_since_update
        gap_s = float(timestamp_s) - track.last_obs_ts_s
        if prev_tsu > 1 and gap_s > 0.0:
            n_steps = max(2, min(15, int(round(gap_s / max(self._nominal_dt_s, 1e-4)))))
            m = track.last_obs_mean.copy()
            c = track.last_obs_cov.copy()
            for step in range(1, n_steps):
                alpha = float(step) / float(n_steps)
                z_virt = (1.0 - alpha) * track.last_obs_meas + alpha * meas
                m, c = _KalmanBoxFilter.predict(m, c, dt_steps=1.0)
                m, c = _KalmanBoxFilter.update(m, c, z_virt)
            m, c = _KalmanBoxFilter.predict(m, c, dt_steps=1.0)
            track.mean, track.covariance = _KalmanBoxFilter.update(m, c, meas)
        else:
            track.mean, track.covariance = _KalmanBoxFilter.update(track.mean, track.covariance, meas)

        track.rider_bbox = rider_box
        track.bicycle_bbox = det.bicycle_bbox
        track.bib_bbox = det.bbox
        track.confidence = float(det.confidence)
        track.frame_idx = int(frame_idx)
        track.hits += 1
        track.time_since_update = 0
        track.bib_localized = bool(det.bib_localized)
        track.search_bbox = det.search_bbox
        track.bib_quad = det.bib_quad
        track.bib_angle_deg = float(det.bib_angle_deg)
        track.bib_loc_source = str(det.bib_loc_source or "none")
        track.bottom_history.append((int(frame_idx), float(timestamp_s), float(rider_box.bottom_center[1])))
        ax, ay = compute_crossing_anchor(
            rider_box,
            det.bicycle_bbox,
            (float(track.mean[4]), float(track.mean[5])),
        )
        track.anchor_history.append((int(frame_idx), float(timestamp_s), float(ax), float(ay)))

        # Save real-observation anchor for future OCM/ORU/OCR steps.
        track.last_obs_meas = meas.copy()
        track.last_obs_bbox = rider_box
        track.last_obs_mean = track.mean.copy()
        track.last_obs_cov = track.covariance.copy()
        track.last_obs_frame = int(frame_idx)
        track.last_obs_ts_s = float(timestamp_s)
        cx, cy = rider_box.center
        track.obs_history.append((float(timestamp_s), float(cx), float(cy)))

        # Anti-pollution guard: only update appearance gallery when rider is not overlapped.
        if det_feat is not None and det_max_overlap < self.appearance_overlap_guard:
            track.appearance_feat = blend_appearance(
                track.appearance_feat, det_feat, alpha=self.appearance_ema_alpha
            )
            track.appearance_hits += 1
            track.appearance_updated = True
        elif det_feat is not None and track.appearance_feat is None:
            # Seed initial appearance even in a crowd so track has a descriptor.
            track.appearance_feat = det_feat
            track.appearance_hits = 1
            track.appearance_updated = True
        else:
            track.appearance_updated = False

    def _spawn_track(
        self,
        det: Detection,
        det_feat: Optional[np.ndarray],
        frame_idx: int,
        timestamp_s: float,
    ) -> _InternalTrack:
        rider_box = det.rider_bbox if det.rider_bbox is not None else det.bbox
        meas = _bbox_to_measurement(rider_box)
        mean, cov = _KalmanBoxFilter.initiate(meas)
        tid = self._next_id
        self._next_id += 1
        cx, cy = rider_box.center
        ax, ay = compute_crossing_anchor(rider_box, det.bicycle_bbox, (0.0, 0.0))
        tr = _InternalTrack(
            track_id=tid,
            mean=mean,
            covariance=cov,
            rider_bbox=rider_box,
            bib_bbox=det.bbox,
            confidence=float(det.confidence),
            frame_idx=int(frame_idx),
            hits=1,
            age=1,
            time_since_update=0,
            bib_localized=bool(det.bib_localized),
            last_obs_meas=meas.copy(),
            last_obs_bbox=rider_box,
            last_obs_mean=mean.copy(),
            last_obs_cov=cov.copy(),
            last_obs_frame=int(frame_idx),
            last_obs_ts_s=float(timestamp_s),
            bottom_history=[(int(frame_idx), float(timestamp_s), float(rider_box.bottom_center[1]))],
            anchor_history=[(int(frame_idx), float(timestamp_s), float(ax), float(ay))],
            bicycle_bbox=det.bicycle_bbox,
            search_bbox=det.search_bbox,
            bib_quad=det.bib_quad,
            bib_angle_deg=float(det.bib_angle_deg),
            bib_loc_source=str(det.bib_loc_source or "none"),
            appearance_feat=det_feat,
            appearance_hits=1 if det_feat is not None else 0,
            appearance_updated=det_feat is not None,
        )
        tr.obs_history.append((float(timestamp_s), float(cx), float(cy)))
        return tr

    def update(
        self,
        detections: list[Detection],
        frame_idx: int,
        timestamp_s: float,
        frame_bgr: Optional[np.ndarray] = None,
    ) -> list[TrackState]:
        """Update tracks with detections for ``frame_idx`` and return active states."""
        dt_steps = self._compute_dt_steps(timestamp_s)
        was_active: set[int] = {t.track_id for t in self._tracks if t.time_since_update == 0}

        for track in self._tracks:
            track.mean, track.covariance = _KalmanBoxFilter.predict(
                track.mean, track.covariance, dt_steps=dt_steps
            )
            track.age += 1
            track.time_since_update += 1
            track.appearance_updated = False

        # Compute per-detection overlap against all detections in the frame for anti-pollution guard.
        all_boxes = [d.rider_bbox if d.rider_bbox is not None else d.bbox for d in detections]
        all_overlaps = _compute_max_self_overlap(all_boxes)
        all_feats = self._extract_det_features(detections, frame_bgr)

        high_dets: list[Detection] = []
        high_feats: list[Optional[np.ndarray]] = []
        high_overlaps: list[float] = []
        low_dets: list[Detection] = []
        low_feats: list[Optional[np.ndarray]] = []
        low_overlaps: list[float] = []

        for det, feat, ov in zip(detections, all_feats, all_overlaps):
            conf = float(det.confidence)
            if conf >= self.track_high_thresh:
                high_dets.append(det)
                high_feats.append(feat)
                high_overlaps.append(ov)
            elif conf >= self.track_low_thresh:
                low_dets.append(det)
                low_feats.append(feat)
                low_overlaps.append(ov)

        # Stage 1: match high-confidence detections against all tracked + lost tracks
        # using DIoU + OC-SORT OCM + pluggable Appearance Re-ID.
        matches_1, unmatched_tr_idx_1, unmatched_high_idx = self._match_candidates(
            self._tracks,
            high_dets,
            high_feats,
            min_iou=self.match_thresh,
            use_last_obs=False,
            dt_steps=dt_steps,
            allow_diou_recovery=True,
        )
        for tr_i, det_i in matches_1:
            self._apply_match(
                self._tracks[tr_i],
                high_dets[det_i],
                high_feats[det_i],
                high_overlaps[det_i],
                frame_idx,
                timestamp_s,
            )

        # Stage 2: match low-confidence detections against remaining active tracks only.
        candidate_low_tracks = [
            self._tracks[i] for i in unmatched_tr_idx_1 if self._tracks[i].track_id in was_active
        ]
        matches_2, unmatched_low_tr_rel, _ = self._match_candidates(
            candidate_low_tracks,
            low_dets,
            low_feats,
            min_iou=self.low_match_thresh,
            use_last_obs=False,
            dt_steps=dt_steps,
            allow_diou_recovery=False,
        )
        matched_stage2_ids: set[int] = set()
        for tr_i, det_i in matches_2:
            tr = candidate_low_tracks[tr_i]
            matched_stage2_ids.add(tr.track_id)
            self._apply_match(
                tr,
                low_dets[det_i],
                low_feats[det_i],
                low_overlaps[det_i],
                frame_idx,
                timestamp_s,
            )

        # Stage 3 (OC-SORT OCR): recover unmatched high-confidence detections against remaining
        # unmatched tracks using their last real observed bbox (immune to Kalman coast drift).
        remaining_tracks = [
            self._tracks[i]
            for i in unmatched_tr_idx_1
            if self._tracks[i].track_id not in matched_stage2_ids
        ]
        remaining_high_dets = [high_dets[j] for j in unmatched_high_idx]
        remaining_high_feats = [high_feats[j] for j in unmatched_high_idx]
        remaining_high_overlaps = [high_overlaps[j] for j in unmatched_high_idx]

        matches_3, _, still_unmatched_rel = self._match_candidates(
            remaining_tracks,
            remaining_high_dets,
            remaining_high_feats,
            min_iou=self.ocr_iou_thresh,
            use_last_obs=True,
            dt_steps=dt_steps,
            allow_diou_recovery=True,
        )
        for tr_i, det_i in matches_3:
            self._apply_match(
                remaining_tracks[tr_i],
                remaining_high_dets[det_i],
                remaining_high_feats[det_i],
                remaining_high_overlaps[det_i],
                frame_idx,
                timestamp_s,
            )

        # Spawn new tracks for genuinely unmatched high-confidence detections.
        for rel_i in still_unmatched_rel:
            orig_i = unmatched_high_idx[rel_i]
            self._tracks.append(
                self._spawn_track(high_dets[orig_i], high_feats[orig_i], frame_idx, timestamp_s)
            )

        # Prune stale tracks and record expired snapshots for real-time flushing & stitching.
        kept_tracks: list[_InternalTrack] = []
        nom_dt = max(self._nominal_dt_s, 1e-4)
        for track in self._tracks:
            if track.time_since_update <= self.track_buffer:
                kept_tracks.append(track)
            else:
                self._expired_track_ids.append(track.track_id)
                self._expired_tracks.append(
                    ExpiredTrackInfo(
                        track_id=track.track_id,
                        last_seen_frame=track.last_obs_frame,
                        last_seen_ts_s=track.last_obs_ts_s,
                        last_bbox=track.last_obs_bbox,
                        velocity_px_per_s=(
                            float(track.mean[4]) / nom_dt,
                            float(track.mean[5]) / nom_dt,
                        ),
                        appearance_feat=track.appearance_feat,
                    )
                )
        self._tracks = kept_tracks

        return [t.to_state() for t in self._tracks if t.time_since_update == 0]
