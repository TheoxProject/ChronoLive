"""Pure NumPy/SciPy ByteTrack-style multi-object tracker with 8-state Kalman filter."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from vision.types import BBox, Detection, TrackState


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


def _compute_iou_matrix(boxes_a: list[BBox], boxes_b: list[BBox]) -> np.ndarray:
    if not boxes_a or not boxes_b:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)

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
    return np.where(union > 0.0, inter / union, 0.0)


class _KalmanBoxFilter:
    """Constant-velocity 8-state Kalman filter for [cx, cy, a, h, vx, vy, va, vh]."""

    _MOTION_MAT = np.eye(8, dtype=np.float64)
    for _i in range(4):
        _MOTION_MAT[_i, _i + 4] = 1.0

    _UPDATE_MAT = np.eye(4, 8, dtype=np.float64)
    _STD_WEIGHT_POSITION = 1.0 / 20.0
    _STD_WEIGHT_VELOCITY = 1.0 / 160.0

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
    def predict(cls, mean: np.ndarray, covariance: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        h = max(1.0, float(mean[3]))
        std_pos = [
            cls._STD_WEIGHT_POSITION * h,
            cls._STD_WEIGHT_POSITION * h,
            1e-2,
            cls._STD_WEIGHT_POSITION * h,
        ]
        std_vel = [
            cls._STD_WEIGHT_VELOCITY * h,
            cls._STD_WEIGHT_VELOCITY * h,
            1e-5,
            cls._STD_WEIGHT_VELOCITY * h,
        ]
        motion_cov = np.diag(np.square(np.r_[std_pos, std_vel]))
        next_mean = cls._MOTION_MAT @ mean
        next_cov = cls._MOTION_MAT @ covariance @ cls._MOTION_MAT.T + motion_cov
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
    bottom_history: list[tuple[int, float, float]] = field(default_factory=list)
    search_bbox: Optional[BBox] = None
    bib_quad: Optional[tuple[tuple[float, float], ...]] = None
    bib_angle_deg: float = 0.0
    bib_loc_source: str = "none"

    def predicted_bbox(self) -> BBox:
        return _state_to_bbox(self.mean)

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
            search_bbox=self.search_bbox,
            bib_quad=self.bib_quad,
            bib_angle_deg=self.bib_angle_deg,
            bib_loc_source=self.bib_loc_source,  # type: ignore[arg-type]
            velocity_xy=(float(self.mean[4]), float(self.mean[5])),
        )


def _match_iou(
    tracks: list[_InternalTrack],
    detections: list[Detection],
    min_iou: float,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    if not tracks or not detections:
        return [], list(range(len(tracks))), list(range(len(detections)))

    track_boxes = [t.predicted_bbox() for t in tracks]
    det_boxes = [d.rider_bbox if d.rider_bbox is not None else d.bbox for d in detections]
    iou_matrix = _compute_iou_matrix(track_boxes, det_boxes)
    cost_matrix = 1.0 - iou_matrix

    row_ind, col_ind = linear_sum_assignment(cost_matrix)
    matches: list[tuple[int, int]] = []
    matched_tracks: set[int] = set()
    matched_dets: set[int] = set()

    for r, c in zip(row_ind.tolist(), col_ind.tolist()):
        if iou_matrix[r, c] >= min_iou:
            matches.append((r, c))
            matched_tracks.add(r)
            matched_dets.add(c)

    unmatched_tracks = [i for i in range(len(tracks)) if i not in matched_tracks]
    unmatched_dets = [j for j in range(len(detections)) if j not in matched_dets]
    return matches, unmatched_tracks, unmatched_dets


class ByteTrackTracker:
    """Two-stage ByteTrack tracker operating on rider bounding boxes."""

    def __init__(
        self,
        track_high_thresh: float = 0.45,
        track_low_thresh: float = 0.15,
        match_thresh: float = 0.25,
        low_match_thresh: float = 0.20,
        track_buffer: int = 15,
    ) -> None:
        self.track_high_thresh = float(track_high_thresh)
        self.track_low_thresh = float(track_low_thresh)
        self.match_thresh = float(match_thresh)
        self.low_match_thresh = float(low_match_thresh)
        self.track_buffer = int(track_buffer)
        self._next_id: int = 1
        self._tracks: list[_InternalTrack] = []
        self._expired_track_ids: list[int] = []

    def reset(self) -> None:
        self._next_id = 1
        self._tracks.clear()
        self._expired_track_ids.clear()

    def pop_expired_track_ids(self) -> list[int]:
        """Return and clear track IDs aged out since the previous call."""
        expired = list(self._expired_track_ids)
        self._expired_track_ids.clear()
        return expired

    def get_all_track_ids(self) -> list[int]:
        """Return IDs of all currently tracked or buffered tracks."""
        return [t.track_id for t in self._tracks]

    def _apply_match(
        self,
        track: _InternalTrack,
        det: Detection,
        frame_idx: int,
        timestamp_s: float,
    ) -> None:
        rider_box = det.rider_bbox if det.rider_bbox is not None else det.bbox
        meas = _bbox_to_measurement(rider_box)
        track.mean, track.covariance = _KalmanBoxFilter.update(track.mean, track.covariance, meas)
        track.rider_bbox = rider_box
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

    def _spawn_track(self, det: Detection, frame_idx: int, timestamp_s: float) -> _InternalTrack:
        rider_box = det.rider_bbox if det.rider_bbox is not None else det.bbox
        mean, cov = _KalmanBoxFilter.initiate(_bbox_to_measurement(rider_box))
        tid = self._next_id
        self._next_id += 1
        return _InternalTrack(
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
            bottom_history=[(int(frame_idx), float(timestamp_s), float(rider_box.bottom_center[1]))],
            search_bbox=det.search_bbox,
            bib_quad=det.bib_quad,
            bib_angle_deg=float(det.bib_angle_deg),
            bib_loc_source=str(det.bib_loc_source or "none"),
        )

    def update(
        self,
        detections: list[Detection],
        frame_idx: int,
        timestamp_s: float,
    ) -> list[TrackState]:
        """Update tracks with detections for ``frame_idx`` and return active states."""
        was_active: set[int] = {t.track_id for t in self._tracks if t.time_since_update == 0}

        for track in self._tracks:
            track.mean, track.covariance = _KalmanBoxFilter.predict(track.mean, track.covariance)
            track.age += 1
            track.time_since_update += 1

        high_dets: list[Detection] = []
        low_dets: list[Detection] = []
        for det in detections:
            conf = float(det.confidence)
            if conf >= self.track_high_thresh:
                high_dets.append(det)
            elif conf >= self.track_low_thresh:
                low_dets.append(det)

        # Stage 1: match high-confidence detections against all tracked + lost tracks.
        matches_1, unmatched_tr_idx_1, unmatched_high_idx = _match_iou(
            self._tracks,
            high_dets,
            min_iou=self.match_thresh,
        )
        for tr_i, det_i in matches_1:
            self._apply_match(self._tracks[tr_i], high_dets[det_i], frame_idx, timestamp_s)

        # Stage 2: match low-confidence detections against remaining active tracks only.
        candidate_low_tracks: list[_InternalTrack] = [
            self._tracks[i] for i in unmatched_tr_idx_1 if self._tracks[i].track_id in was_active
        ]
        matches_2, _, _ = _match_iou(
            candidate_low_tracks,
            low_dets,
            min_iou=self.low_match_thresh,
        )
        for tr_i, det_i in matches_2:
            self._apply_match(candidate_low_tracks[tr_i], low_dets[det_i], frame_idx, timestamp_s)

        # Spawn new tracks for unmatched high-confidence detections.
        for det_i in unmatched_high_idx:
            self._tracks.append(self._spawn_track(high_dets[det_i], frame_idx, timestamp_s))

        # Prune stale tracks and record expired IDs for real-time flushing.
        kept_tracks: list[_InternalTrack] = []
        for track in self._tracks:
            if track.time_since_update <= self.track_buffer:
                kept_tracks.append(track)
            else:
                self._expired_track_ids.append(track.track_id)
        self._tracks = kept_tracks

        return [t.to_state() for t in self._tracks if t.time_since_update == 0]
