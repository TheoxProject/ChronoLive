"""End-to-end cycling bib capture pipeline (detect -> track -> gate -> OCR -> vote)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import time
from typing import Any, Callable, Optional

import cv2
import numpy as np

from vision.bib_localizer import HybridBibLocalizer
from vision.consensus import TrackConsensus
from vision.preprocess import (
    PreprocessConfig,
    SharpnessGate,
    compute_laplacian_sharpness,
    extract_and_deskew_bib_crop,
    preprocess_bib_crop,
)
from vision.tracking import ByteTrackTracker
from vision.types import BibReadEvent, BibSide, resolve_video_path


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
        self._track_hits: dict[int, int] = {}
        self._track_gaps: dict[int, int] = {}
        self._track_last_seen: dict[int, int] = {}

    def reset(self) -> None:
        """Reset stateful tracker, sharpness gate, localizer memory, and per-track counters."""
        if hasattr(self.tracker, "reset"):
            self.tracker.reset()
        if hasattr(self.sharpness_gate, "reset"):
            self.sharpness_gate.reset()
        if hasattr(self.consensus, "reset"):
            self.consensus.reset()
        if hasattr(self.bib_localizer, "reset"):
            self.bib_localizer.reset()
        self._track_hits.clear()
        self._track_gaps.clear()
        self._track_last_seen.clear()

    def _update_track_sighting(self, track: Any, timestamp_s: float, frame_height: int) -> None:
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
    ) -> None:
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
        tracks = self.tracker.update(detections, frame_idx, timestamp_s)
        expired_track_ids = (
            self.tracker.pop_expired_track_ids()
            if hasattr(self.tracker, "pop_expired_track_ids")
            else []
        )
        if expired_track_ids and hasattr(self.bib_localizer, "on_tracks_expired"):
            self.bib_localizer.on_tracks_expired(expired_track_ids)
        track_ms = (time.perf_counter() - t_trk_start) * 1000.0

        ocr_ms_list: list[float] = []
        ocr_calls = 0
        sharpness_skips = 0
        track_snapshots: list[dict[str, Any]] = []

        for track in tracks:
            if getattr(track, "time_since_update", 0) > 0:
                continue

            tid = int(track.track_id)
            prev_frame = self._track_last_seen.get(tid)
            if prev_frame is not None and (frame_idx - prev_frame) > 1:
                self._track_gaps[tid] = self._track_gaps.get(tid, 0) + (frame_idx - prev_frame - 1)
            self._track_last_seen[tid] = frame_idx
            self._track_hits[tid] = self._track_hits.get(tid, 0) + 1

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

            self._update_track_sighting(track, timestamp_s, frame_h)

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
                    tid, raw_crop, timestamp_s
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
                    )
                else:
                    sharpness_skips += 1

            track_snapshots.append(
                {
                    "track_id": tid,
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
        }

    def finalize(self) -> list[BibReadEvent]:
        """Finalize consensus voting across all seen tracks."""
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
        )
