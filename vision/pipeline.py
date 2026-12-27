"""End-to-end cycling bib capture pipeline (detect -> track -> gate -> OCR -> vote)."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import time
from typing import Any, Callable, Optional

import cv2
import numpy as np

from vision.appearance import ThreeBandColorAppearanceExtractor
from vision.bib_localizer import HybridBibLocalizer
from vision.consensus import TrackConsensus
from vision.preprocess import (
    PreprocessConfig,
    SharpnessGate,
    compute_laplacian_sharpness,
    extract_and_deskew_bib_crop,
    generate_refinement_variants,
    preprocess_bib_crop,
)
from vision.tracking import ByteTrackTracker, ExpiredTrackInfo
from vision.types import BBox, BibReadEvent, BibSide, TrackState, resolve_video_path


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def _mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return float(np.mean(np.asarray(values, dtype=np.float64)))


def _get_rss_mb() -> float:
    try:
        import psutil  # noqa: PLC0415

        return float(psutil.Process().memory_info().rss) / (1024.0 * 1024.0)
    except Exception:
        return 0.0


def _get_cuda_peak_vram_mb() -> float:
    try:
        import torch  # noqa: PLC0415

        if torch.cuda.is_available():
            return float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
    except Exception:
        pass
    return 0.0


@dataclass
class PipelineRunResult:
    """Summary metrics, consensus events, and top crops from a video pipeline run."""

    video_path: str
    frame_count: int
    fps_source: float
    width: int
    height: int
    det_p50_ms: float
    det_p95_ms: float
    det_mean_ms: float
    ocr_p50_ms: float
    ocr_p95_ms: float
    ocr_mean_ms: float
    e2e_p50_ms: float
    e2e_p95_ms: float
    e2e_mean_ms: float
    total_processing_s: float
    sustained_fps: float
    ocr_calls_total: int
    sharpness_skips_total: int
    sharpness_skip_ratio: float
    peak_ram_mb: float
    peak_vram_mb: float
    events: list[BibReadEvent] = field(default_factory=list)
    top_crops: dict[int, list[dict[str, Any]]] = field(default_factory=dict)
    frame_records: list[dict[str, Any]] = field(default_factory=list)
    track_count: int = 0
    temporal_agreement_mean: float = 0.0
    track_read_coverage: float = 0.0
    id_stability_score: float = 0.0
    warmup_ms: float = 0.0
    stitched_tracks_count: int = 0
    pass2_refinements_count: int = 0
    pass2_resolved_count: int = 0


@dataclass
class _ArchivedTracklet:
    canonical_id: int
    last_seen_ts_s: float
    last_bbox: BBox
    velocity_px_per_s: tuple[float, float]
    appearance_feat: Optional[np.ndarray] = None
    bib_number: Optional[str] = None
    bib_strong: bool = False


class TrackletStitcher:
    """Short-window kinematic/appearance & bib-driven tracklet stitcher.

    Bridges long peloton occlusions (exceeding ``track_buffer``) by re-linking a
    newly spawned track back to a recently expired canonical track ID.
    """

    def __init__(
        self,
        *,
        stitch_window_s: float = 3.0,
        kinematic_app_thresh: float = 0.22,
        bib_app_max_dist: float = 0.45,
        appearance_extractor: Optional[Any] = None,
    ) -> None:
        self.stitch_window_s = float(stitch_window_s)
        self.kinematic_app_thresh = float(kinematic_app_thresh)
        self.bib_app_max_dist = float(bib_app_max_dist)
        self._app = (
            appearance_extractor
            if appearance_extractor is not None
            else ThreeBandColorAppearanceExtractor()
        )
        self._archive: dict[int, _ArchivedTracklet] = {}
        self._raw_to_canonical: dict[int, int] = {}
        self.stitched_count: int = 0

    def reset(self) -> None:
        self._archive.clear()
        self._raw_to_canonical.clear()
        self.stitched_count = 0

    def resolve(self, raw_tid: int) -> int:
        tid = int(raw_tid)
        visited: set[int] = set()
        while tid in self._raw_to_canonical and tid not in visited:
            visited.add(tid)
            tid = self._raw_to_canonical[tid]
        return tid

    def _prune(self, now_ts_s: float) -> None:
        cutoff = float(now_ts_s) - self.stitch_window_s
        stale = [cid for cid, entry in self._archive.items() if entry.last_seen_ts_s < cutoff]
        for cid in stale:
            self._archive.pop(cid, None)

    @staticmethod
    def _is_strong_bib(ev: BibReadEvent) -> bool:
        if not ev.bib_number:
            return False
        if ev.status == "confirmed":
            return True
        return ev.votes_count >= 2 or (ev.votes_count >= 1 and ev.confidence >= 0.80)

    def _app_distance(self, a: Optional[np.ndarray], b: Optional[np.ndarray]) -> Optional[float]:
        if a is None or b is None or self._app is None:
            return None
        try:
            return float(self._app.distance(a, b))
        except Exception:
            return None

    def archive_expired(
        self,
        info: ExpiredTrackInfo,
        consensus: TrackConsensus,
        now_ts_s: float,
    ) -> int:
        """Archive an expired track snapshot under its canonical ID for short-window stitching."""
        self._prune(now_ts_s)
        cid = self.resolve(info.track_id)
        ev = consensus.get_event(cid)
        self._archive[cid] = _ArchivedTracklet(
            canonical_id=cid,
            last_seen_ts_s=float(info.last_seen_ts_s),
            last_bbox=info.last_bbox,
            velocity_px_per_s=info.velocity_px_per_s,
            appearance_feat=info.appearance_feat,
            bib_number=ev.bib_number,
            bib_strong=self._is_strong_bib(ev),
        )
        return cid

    def _is_kinematically_reachable(
        self,
        cand: _ArchivedTracklet,
        curr_bbox: BBox,
        dt_s: float,
    ) -> bool:
        cx0, cy0 = cand.last_bbox.center
        cx1, cy1 = curr_bbox.center
        vx, vy = cand.velocity_px_per_s
        pred_cx = cx0 + vx * dt_s
        pred_cy = cy0 + vy * dt_s

        scale = max(cand.last_bbox.width, cand.last_bbox.height, curr_bbox.width, curr_bbox.height, 24.0)
        pred_norm = math.hypot(cx1 - pred_cx, cy1 - pred_cy) / scale
        raw_norm = math.hypot(cx1 - cx0, cy1 - cy0) / scale
        return (pred_norm <= (2.5 + 0.6 * dt_s)) or (raw_norm <= (2.2 + 1.2 * dt_s))

    def try_stitch(
        self,
        raw_tid: int,
        track: Any,
        timestamp_s: float,
        appearance_feat: Optional[np.ndarray],
        consensus: TrackConsensus,
    ) -> Optional[tuple[int, int]]:
        """Attempt kinematic+Re-ID (Trigger A) or bib-driven (Trigger B) stitch into archive."""
        self._prune(timestamp_s)
        if not self._archive:
            return None

        curr_cid = self.resolve(raw_tid)
        # Already stitched to an earlier canonical ID — avoid double-chaining.
        if curr_cid != int(raw_tid):
            return None

        ev = consensus.get_event(curr_cid)
        curr_strong_bib = ev.bib_number if self._is_strong_bib(ev) else None

        # Trigger A: Early kinematic + strong 3-band visual appearance match.
        best_kin_cid: Optional[int] = None
        best_kin_dist = float("inf")
        if int(getattr(track, "hits", 1)) <= 4 and appearance_feat is not None:
            for cid, cand in self._archive.items():
                if cid == curr_cid:
                    continue
                dt_s = float(timestamp_s) - cand.last_seen_ts_s
                if dt_s <= 0.0 or dt_s > self.stitch_window_s:
                    continue
                # Hard guardrail: never merge conflicting strong bibs.
                if curr_strong_bib and cand.bib_strong and cand.bib_number != curr_strong_bib:
                    continue
                if not self._is_kinematically_reachable(cand, track.rider_bbox, dt_s):
                    continue
                dist = self._app_distance(appearance_feat, cand.appearance_feat)
                if dist is not None and dist <= self.kinematic_app_thresh and dist < best_kin_dist:
                    best_kin_dist = dist
                    best_kin_cid = cid

        target_cid = best_kin_cid

        # Trigger B: Bib-driven match when a newly spawned track confirms the same bib.
        if target_cid is None and curr_strong_bib is not None:
            best_bib_cid: Optional[int] = None
            best_bib_score = float("inf")
            for cid, cand in self._archive.items():
                if cid == curr_cid:
                    continue
                dt_s = float(timestamp_s) - cand.last_seen_ts_s
                if dt_s <= 0.0 or dt_s > self.stitch_window_s:
                    continue
                if not (cand.bib_strong and cand.bib_number == curr_strong_bib):
                    continue
                dist = self._app_distance(appearance_feat, cand.appearance_feat)
                if dist is not None and dist > self.bib_app_max_dist:
                    continue
                score = (dist if dist is not None else 0.25) + 0.05 * dt_s
                if score < best_bib_score:
                    best_bib_score = score
                    best_bib_cid = cid
            target_cid = best_bib_cid

        if target_cid is None:
            return None

        merged_cid = consensus.merge_tracks(curr_cid, target_cid)
        self._raw_to_canonical[int(raw_tid)] = merged_cid
        self._raw_to_canonical[curr_cid] = merged_cid
        self._archive.pop(target_cid, None)
        self.stitched_count += 1
        return (curr_cid, merged_cid)


class BibCapturePipeline:
    """Standalone cycling race bib capture pipeline decoupled from web/DB layers."""

    def __init__(
        self,
        detector: Any,
        ocr_backend: Any,
        tracker: Optional[ByteTrackTracker] = None,
        sharpness_gate: Optional[SharpnessGate] = None,
        preprocess_config: Optional[PreprocessConfig] = None,
        consensus: Optional[TrackConsensus] = None,
        bib_side: BibSide = "auto",
        detection_filter: Optional[Callable[[list[Any], int, int], list[Any]]] = None,
        bib_localizer: Optional[Any] = None,
        skip_unlocalized_ocr: bool = True,
        enable_tracklet_stitching: bool = True,
        stitch_window_s: float = 3.0,
        enable_pass2_refinement: bool = True,
        secondary_ocr_backend: Optional[Any] = None,
    ) -> None:
        self.detector = detector
        self.ocr_backend = ocr_backend
        self.tracker = tracker if tracker is not None else ByteTrackTracker()
        self.sharpness_gate = sharpness_gate if sharpness_gate is not None else SharpnessGate()
        self.preprocess_config = (
            preprocess_config if preprocess_config is not None else PreprocessConfig()
        )
        self.consensus = consensus if consensus is not None else TrackConsensus()
        self.bib_side = bib_side
        self.detection_filter = detection_filter
        self.bib_localizer = (
            bib_localizer
            if bib_localizer is not None
            else HybridBibLocalizer(enable_text_det_fallback=False)
        )
        self.skip_unlocalized_ocr = bool(skip_unlocalized_ocr)
        self.enable_tracklet_stitching = bool(enable_tracklet_stitching)
        self.enable_pass2_refinement = bool(enable_pass2_refinement)
        self.secondary_ocr_backend = secondary_ocr_backend
        self.stitcher = (
            TrackletStitcher(
                stitch_window_s=stitch_window_s,
                appearance_extractor=getattr(self.tracker, "appearance_extractor", None),
            )
            if self.enable_tracklet_stitching
            else None
        )
        self._track_hits: dict[int, int] = {}
        self._track_gaps: dict[int, int] = {}
        self._track_last_seen: dict[int, int] = {}
        self._pass2_refined_ids: set[int] = set()
        self.pass2_refinements_count: int = 0
        self.pass2_resolved_count: int = 0

    @property
    def stitched_tracks_count(self) -> int:
        return int(self.stitcher.stitched_count) if self.stitcher is not None else 0

    def reset(self) -> None:
        """Reset stateful tracker, sharpness gate, localizer memory, stitcher, and counters."""
        if hasattr(self.tracker, "reset"):
            self.tracker.reset()
        if hasattr(self.sharpness_gate, "reset"):
            self.sharpness_gate.reset()
        if hasattr(self.consensus, "reset"):
            self.consensus.reset()
        if hasattr(self.bib_localizer, "reset"):
            self.bib_localizer.reset()
        if self.stitcher is not None:
            self.stitcher.reset()
        self._track_hits.clear()
        self._track_gaps.clear()
        self._track_last_seen.clear()
        self._pass2_refined_ids.clear()
        self.pass2_refinements_count = 0
        self.pass2_resolved_count = 0

    def _update_track_sighting(
        self,
        track: Any,
        timestamp_s: float,
        frame_height: int,
        frame_width: Optional[int] = None,
    ) -> None:
        try:
            self.consensus.update_track_sighting(
                track, timestamp_s, frame_height=frame_height, frame_width=frame_width
            )
        except TypeError:
            try:
                self.consensus.update_track_sighting(track, timestamp_s, frame_height=frame_height)
            except TypeError:
                self.consensus.update_track_sighting(track, timestamp_s)

    def _add_vote(
        self,
        track: Any,
        ocr_res: Any,
        sharpness: float,
        timestamp_s: float,
        crop_bgr: np.ndarray,
        frame_height: int,
        frame_width: Optional[int] = None,
    ) -> None:
        try:
            self.consensus.add_vote(
                track,
                ocr_res,
                sharpness,
                timestamp_s,
                crop_bgr=crop_bgr,
                frame_height=frame_height,
                frame_width=frame_width,
            )
        except TypeError:
            try:
                self.consensus.add_vote(
                    track,
                    ocr_res,
                    sharpness,
                    timestamp_s,
                    crop_bgr=crop_bgr,
                    frame_height=frame_height,
                )
            except TypeError:
                self.consensus.add_vote(
                    track,
                    ocr_res,
                    sharpness,
                    timestamp_s,
                    crop_bgr=crop_bgr,
                )

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        frame_idx: int,
        timestamp_s: float,
    ) -> dict[str, Any]:
        """Process a single BGR frame through detection, tracking, gating, OCR, and voting."""
        t_e2e_start = time.perf_counter()
        frame_h = int(frame_bgr.shape[0])
        frame_w = int(frame_bgr.shape[1])

        t_det_start = time.perf_counter()
        detections = self.detector.detect(frame_bgr)
        if self.detection_filter is not None:
            detections = self.detection_filter(detections, frame_w, frame_h)
        det_ms = (time.perf_counter() - t_det_start) * 1000.0

        t_trk_start = time.perf_counter()
        try:
            tracks = self.tracker.update(detections, frame_idx, timestamp_s, frame_bgr=frame_bgr)
        except TypeError:
            tracks = self.tracker.update(detections, frame_idx, timestamp_s)

        expired_infos = (
            self.tracker.pop_expired_tracks()
            if hasattr(self.tracker, "pop_expired_tracks")
            else []
        )
        raw_expired_ids = (
            self.tracker.pop_expired_track_ids()
            if hasattr(self.tracker, "pop_expired_track_ids")
            else [int(info.track_id) for info in expired_infos]
        )

        expired_track_ids: list[int] = []
        seen_exp: set[int] = set()
        if self.stitcher is not None and expired_infos:
            for info in expired_infos:
                cid = self.stitcher.archive_expired(info, self.consensus, timestamp_s)
                if cid not in seen_exp:
                    seen_exp.add(cid)
                    expired_track_ids.append(cid)
        for raw_exp in raw_expired_ids:
            cid = self.stitcher.resolve(raw_exp) if self.stitcher is not None else int(raw_exp)
            if cid not in seen_exp:
                seen_exp.add(cid)
                expired_track_ids.append(cid)

        if raw_expired_ids and hasattr(self.bib_localizer, "on_tracks_expired"):
            self.bib_localizer.on_tracks_expired(raw_expired_ids)
        track_ms = (time.perf_counter() - t_trk_start) * 1000.0

        ocr_ms_list: list[float] = []
        ocr_calls = 0
        sharpness_skips = 0
        track_snapshots: list[dict[str, Any]] = []
        stitched_merges: list[tuple[int, int]] = []

        for track in tracks:
            if getattr(track, "time_since_update", 0) > 0:
                continue

            raw_tid = int(track.track_id)
            app_feat = (
                self.tracker.get_track_appearance(raw_tid)
                if hasattr(self.tracker, "get_track_appearance")
                else None
            )

            # Trigger A: early kinematic + visual appearance stitch before OCR.
            if self.stitcher is not None:
                early_merge = self.stitcher.try_stitch(
                    raw_tid, track, timestamp_s, app_feat, self.consensus
                )
                if early_merge is not None:
                    stitched_merges.append(early_merge)
                cid = self.stitcher.resolve(raw_tid)
            else:
                cid = raw_tid

            track.track_id = cid
            track.canonical_track_id = cid

            prev_frame = self._track_last_seen.get(cid)
            if prev_frame is not None and (frame_idx - prev_frame) > 1:
                self._track_gaps[cid] = self._track_gaps.get(cid, 0) + (frame_idx - prev_frame - 1)
            self._track_last_seen[cid] = frame_idx
            self._track_hits[cid] = self._track_hits.get(cid, 0) + 1

            loc = self.bib_localizer.refine_track(
                frame_bgr,
                track,
                frame_idx,
                timestamp_s,
                bib_side=self.bib_side,
            )
            track.bib_bbox = loc.bib_bbox
            track.search_bbox = loc.search_bbox
            track.bib_localized = bool(loc.localized)
            track.bib_quad = loc.quad
            track.bib_angle_deg = float(loc.angle_deg)
            track.bib_loc_source = loc.source

            self._update_track_sighting(track, timestamp_s, frame_h, frame_width=frame_w)

            ocr_text: Optional[str] = None
            ocr_raw_text: Optional[str] = None
            ocr_conf: Optional[float] = None
            sharpness = 0.0
            gate_reason = "bib_not_localized"

            if not loc.localized and self.skip_unlocalized_ocr:
                sharpness_skips += 1
                if hasattr(self.consensus, "record_fallback_crop"):
                    fb_crop = loc.search_bbox.crop_from(frame_bgr)
                    fb_sharp = compute_laplacian_sharpness(fb_crop) if fb_crop.size > 0 else 0.0
                    self.consensus.record_fallback_crop(track, fb_crop, fb_sharp, timestamp_s)
            else:
                raw_crop = extract_and_deskew_bib_crop(
                    frame_bgr,
                    loc.bib_bbox,
                    quad=loc.quad,
                    angle_deg=loc.angle_deg,
                )
                should_run, sharpness, gate_reason = self.sharpness_gate.should_run_ocr(
                    cid, raw_crop, timestamp_s
                )

                if should_run and raw_crop.size > 0:
                    proc_crop = preprocess_bib_crop(raw_crop, self.preprocess_config)
                    t_ocr_start = time.perf_counter()
                    ocr_res = self.ocr_backend.read(proc_crop)
                    ocr_ms = float((time.perf_counter() - t_ocr_start) * 1000.0)
                    ocr_ms_list.append(ocr_ms)
                    ocr_calls += 1

                    ocr_text = ocr_res.text
                    ocr_raw_text = ocr_res.raw_text
                    ocr_conf = float(ocr_res.confidence)

                    self._add_vote(
                        track,
                        ocr_res,
                        sharpness,
                        timestamp_s,
                        raw_crop.copy(),
                        frame_h,
                        frame_width=frame_w,
                    )

                    # Trigger B: bib-driven stitch if strong bib matches a recently expired track.
                    if self.stitcher is not None:
                        bib_merge = self.stitcher.try_stitch(
                            raw_tid, track, timestamp_s, app_feat, self.consensus
                        )
                        if bib_merge is not None:
                            stitched_merges.append(bib_merge)
                            src_m, dst_m = bib_merge
                            cid = dst_m
                            track.track_id = cid
                            track.canonical_track_id = cid
                            self._track_hits[dst_m] = self._track_hits.get(dst_m, 0) + self._track_hits.pop(src_m, 0)
                            self._track_last_seen[dst_m] = max(
                                self._track_last_seen.get(dst_m, frame_idx),
                                self._track_last_seen.pop(src_m, frame_idx),
                            )
                else:
                    sharpness_skips += 1

            track_snapshots.append(
                {
                    "track_id": cid,
                    "raw_track_id": raw_tid,
                    "rider_bbox": track.rider_bbox.to_int_xyxy(),
                    "bib_bbox": loc.bib_bbox.to_int_xyxy(),
                    "search_bbox": loc.search_bbox.to_int_xyxy(),
                    "confidence": float(track.confidence),
                    "bib_localized": bool(loc.localized),
                    "bib_loc_source": loc.source,
                    "bib_angle_deg": round(float(loc.angle_deg), 1),
                    "bib_quad": (
                        [[int(round(px)), int(round(py))] for px, py in loc.quad]
                        if loc.quad is not None and len(loc.quad) == 4
                        else None
                    ),
                    "ocr_text": ocr_text,
                    "ocr_raw_text": ocr_raw_text,
                    "ocr_conf": ocr_conf,
                    "sharpness": float(sharpness),
                    "gate_reason": gate_reason,
                }
            )

        # Do not mark a canonical ID expired on the exact frame it was reactivated by stitching.
        reactivated_ids = {dst for _src, dst in stitched_merges}
        if reactivated_ids:
            expired_track_ids = [eid for eid in expired_track_ids if eid not in reactivated_ids]

        # Run Pass-2 deferred refinement on ambiguous expiring tracks before emitting final events.
        for eid in expired_track_ids:
            self.refine_ambiguous_track(eid)

        e2e_ms = (time.perf_counter() - t_e2e_start) * 1000.0
        return {
            "frame_idx": int(frame_idx),
            "timestamp_s": float(timestamp_s),
            "det_ms": float(det_ms),
            "track_ms": float(track_ms),
            "ocr_ms_list": ocr_ms_list,
            "ocr_calls": ocr_calls,
            "sharpness_skips": sharpness_skips,
            "e2e_ms": float(e2e_ms),
            "num_detections": len(detections),
            "num_tracks": len(track_snapshots),
            "tracks": track_snapshots,
            "expired_track_ids": expired_track_ids,
            "stitched_merges": stitched_merges,
        }

    def refine_ambiguous_track(self, track_id: int) -> bool:
        """Pass-2 deferred multi-variant OCR re-read on ambiguous finalizing tracks."""
        if not self.enable_pass2_refinement or self.ocr_backend is None:
            return False
        cid = (
            self.consensus.resolve_track_id(track_id)
            if hasattr(self.consensus, "resolve_track_id")
            else int(track_id)
        )
        if cid in self._pass2_refined_ids or not self.consensus.has_track(cid):
            return False

        ev_before = self.consensus.get_event(cid)
        # Skip cleanly confirmed tracks with strong agreement (zero overhead).
        if ev_before.status == "confirmed" and ev_before.weighted_agreement >= 0.75:
            return False

        crops = [
            c
            for c in self.consensus.get_top_crops(cid, k=2)
            if not c.get("is_fallback") and c.get("crop_bgr") is not None and getattr(c.get("crop_bgr"), "size", 0) > 0
        ]
        if not crops:
            return False

        self._pass2_refined_ids.add(cid)
        self.pass2_refinements_count += 1

        backends = [self.ocr_backend]
        if self.secondary_ocr_backend is not None:
            backends.append(self.secondary_ocr_backend)

        for entry in crops:
            raw_crop = entry["crop_bgr"]
            sharpness = float(entry.get("sharpness", 60.0))
            fidx = int(entry.get("frame_idx", ev_before.best_frame_idx))
            ts_s = float(entry.get("timestamp_s", ev_before.last_seen_ts_s))
            det_conf = float(entry.get("det_confidence", 0.85))
            dummy_track = TrackState(
                track_id=cid,
                rider_bbox=BBox(0.0, 0.0, 100.0, 200.0),
                bib_bbox=BBox(0.0, 0.0, 50.0, 30.0),
                confidence=det_conf,
                frame_idx=fidx,
                hits=1,
                age=1,
                time_since_update=0,
                bib_localized=True,
            )
            variants = generate_refinement_variants(raw_crop, self.preprocess_config)
            for variant in variants:
                for backend in backends:
                    try:
                        res = backend.read(variant)
                    except Exception:
                        continue
                    if res is not None and res.text:
                        try:
                            self.consensus.add_vote(
                                dummy_track,
                                res,
                                sharpness,
                                ts_s,
                                crop_bgr=None,
                                weight_scale=0.65,
                            )
                        except TypeError:
                            self.consensus.add_vote(
                                dummy_track,
                                res,
                                sharpness,
                                ts_s,
                                crop_bgr=None,
                            )

        ev_after = self.consensus.get_event(cid)
        improved = (ev_before.status != "confirmed" and ev_after.status == "confirmed") or (
            not ev_before.bib_number and bool(ev_after.bib_number)
        )
        if improved:
            self.pass2_resolved_count += 1
        return improved

    def finalize(self) -> list[BibReadEvent]:
        """Finalize consensus voting across all seen tracks (running Pass-2 on ambiguous ones)."""
        for tid in list(self.consensus.get_all_track_ids()):
            self.refine_ambiguous_track(tid)
        return self.consensus.finalize_all()

    def _compute_id_stability_score(self, events: list[BibReadEvent]) -> float:
        if not events:
            return 0.0
        scores: list[float] = []
        for ev in events:
            span = max(1, (ev.last_seen_frame - ev.first_seen_frame) + 1)
            hits = self._track_hits.get(ev.track_id, 0)
            continuity = min(1.0, hits / float(span))
            length_weight = min(1.0, hits / 8.0)
            scores.append(0.6 * continuity + 0.4 * length_weight)
        return float(np.mean(scores))

    def run_video(
        self,
        video_path: str | Path,
        max_frames: Optional[int] = None,
        collect_annotations: bool = False,
        warmup_frames: int = 0,
    ) -> PipelineRunResult:
        """Run the full pipeline over a video file and return metrics + events."""
        resolved = resolve_video_path(video_path)
        if not resolved.exists():
            raise FileNotFoundError(f"Video file not found: {resolved}")

        cap = cv2.VideoCapture(str(resolved))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {resolved}")

        try:
            fps_source = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if fps_source <= 0.0:
                fps_source = 24.0
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

            warmup_ms = 0.0
            if warmup_frames > 0:
                t_w0 = time.perf_counter()
                w_idx = 0
                while w_idx < warmup_frames:
                    ok, w_frame = cap.read()
                    if not ok:
                        break
                    self.process_frame(w_frame, w_idx, w_idx / fps_source)
                    w_idx += 1
                warmup_ms = (time.perf_counter() - t_w0) * 1000.0
                self.reset()
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

            det_times: list[float] = []
            ocr_times: list[float] = []
            e2e_times: list[float] = []
            frame_records: list[dict[str, Any]] = []
            ocr_calls_total = 0
            sharpness_skips_total = 0
            peak_ram_mb = _get_rss_mb()
            peak_vram_mb = _get_cuda_peak_vram_mb()

            frame_idx = 0
            t_run_start = time.perf_counter()
            while True:
                if max_frames is not None and frame_idx >= max_frames:
                    break
                ok, frame_bgr = cap.read()
                if not ok:
                    break

                timestamp_s = frame_idx / fps_source
                rec = self.process_frame(frame_bgr, frame_idx, timestamp_s)
                det_times.append(rec["det_ms"])
                ocr_times.extend(rec["ocr_ms_list"])
                e2e_times.append(rec["e2e_ms"])
                ocr_calls_total += rec["ocr_calls"]
                sharpness_skips_total += rec["sharpness_skips"]

                if collect_annotations:
                    frame_records.append(rec)

                rss_now = _get_rss_mb()
                if rss_now > peak_ram_mb:
                    peak_ram_mb = rss_now
                vram_now = _get_cuda_peak_vram_mb()
                if vram_now > peak_vram_mb:
                    peak_vram_mb = vram_now

                frame_idx += 1

            total_processing_s = max(1e-9, time.perf_counter() - t_run_start)
        finally:
            cap.release()

        events = self.finalize()
        top_crops: dict[int, list[dict[str, Any]]] = {}
        if hasattr(self.consensus, "get_top_crops"):
            for ev in events:
                top_crops[ev.track_id] = self.consensus.get_top_crops(ev.track_id, k=5)

        total_opportunities = ocr_calls_total + sharpness_skips_total
        sharpness_skip_ratio = (
            float(sharpness_skips_total) / float(total_opportunities)
            if total_opportunities > 0
            else 0.0
        )

        track_count = len(events)
        if track_count > 0:
            tracks_with_bib = [ev for ev in events if ev.bib_number]
            track_read_coverage = float(len(tracks_with_bib)) / float(track_count)
            temporal_agreement_mean = float(
                np.mean([ev.weighted_agreement for ev in tracks_with_bib])
                if tracks_with_bib
                else 0.0
            )
        else:
            track_read_coverage = 0.0
            temporal_agreement_mean = 0.0

        id_stability_score = self._compute_id_stability_score(events)
        sustained_fps = float(frame_idx) / total_processing_s if frame_idx > 0 else 0.0

        return PipelineRunResult(
            video_path=str(resolved),
            frame_count=frame_idx,
            fps_source=fps_source,
            width=width,
            height=height,
            det_p50_ms=_percentile(det_times, 50),
            det_p95_ms=_percentile(det_times, 95),
            det_mean_ms=_mean(det_times),
            ocr_p50_ms=_percentile(ocr_times, 50),
            ocr_p95_ms=_percentile(ocr_times, 95),
            ocr_mean_ms=_mean(ocr_times),
            e2e_p50_ms=_percentile(e2e_times, 50),
            e2e_p95_ms=_percentile(e2e_times, 95),
            e2e_mean_ms=_mean(e2e_times),
            total_processing_s=total_processing_s,
            sustained_fps=sustained_fps,
            ocr_calls_total=ocr_calls_total,
            sharpness_skips_total=sharpness_skips_total,
            sharpness_skip_ratio=sharpness_skip_ratio,
            peak_ram_mb=peak_ram_mb,
            peak_vram_mb=peak_vram_mb,
            events=events,
            top_crops=top_crops,
            frame_records=frame_records,
            track_count=track_count,
            temporal_agreement_mean=temporal_agreement_mean,
            track_read_coverage=track_read_coverage,
            id_stability_score=id_stability_score,
            warmup_ms=warmup_ms,
            stitched_tracks_count=self.stitched_tracks_count,
            pass2_refinements_count=self.pass2_refinements_count,
            pass2_resolved_count=self.pass2_resolved_count,
        )
