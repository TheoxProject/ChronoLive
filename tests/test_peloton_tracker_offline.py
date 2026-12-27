"""Offline CPU tests for Phase 1 Fast Hybrid Peloton Tracker & Tracklet Stitching.

Zero network calls, zero model downloads, deterministic synthetic cycling scenes.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from vision.appearance import ThreeBandColorAppearanceExtractor, blend_appearance  # noqa: E402
from vision.consensus import TrackConsensus  # noqa: E402
from vision.pipeline import BibCapturePipeline  # noqa: E402
from vision.preprocess import SharpnessGate  # noqa: E402
from vision.tracking import ByteTrackTracker  # noqa: E402
from vision.types import BBox, Detection, OCRResult  # noqa: E402


# --------------------------------------------------------------------------------------
# Synthetic cycling frame helpers
# --------------------------------------------------------------------------------------


def _draw_rider(
    frame: np.ndarray,
    box: BBox,
    *,
    helmet_bgr: tuple[int, int, int],
    jersey_bgr: tuple[int, int, int],
    shorts_bgr: tuple[int, int, int] = (30, 30, 35),
    bib_digits: Optional[str] = None,
) -> BBox:
    """Paint a 3-band cyclist (helmet / jersey + optional white paper bib / shorts) onto ``frame``."""
    h_img, w_img = frame.shape[:2]
    b = box.clamp(w_img, h_img)
    x1, y1, x2, y2 = b.to_int_xyxy()
    rw = max(1, x2 - x1)
    rh = max(1, y2 - y1)

    hy2 = y1 + max(1, int(round(0.18 * rh)))
    jy2 = y1 + max(2, int(round(0.56 * rh)))
    sy2 = y1 + max(3, int(round(0.90 * rh)))

    cv2.rectangle(frame, (x1, y1), (x2 - 1, hy2), helmet_bgr, thickness=-1)
    cv2.rectangle(frame, (x1, hy2), (x2 - 1, jy2), jersey_bgr, thickness=-1)
    cv2.rectangle(frame, (x1, jy2), (x2 - 1, sy2), shorts_bgr, thickness=-1)

    bx1 = x1 + int(round(0.24 * rw))
    bx2 = x1 + int(round(0.76 * rw))
    by1 = y1 + int(round(0.26 * rh))
    by2 = y1 + int(round(0.48 * rh))
    if bib_digits:
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), (245, 245, 245), thickness=-1)
        cv2.putText(
            frame,
            bib_digits,
            (bx1 + 6, by2 - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (15, 15, 15),
            2,
            cv2.LINE_8,
        )
    return BBox(float(bx1), float(by1), float(bx2), float(by2))


def _make_det(
    rider_box: BBox,
    bib_box: Optional[BBox] = None,
    conf: float = 0.92,
) -> Detection:
    if bib_box is None:
        bib_box = BBox(
            rider_box.x1 + 0.24 * rider_box.width,
            rider_box.y1 + 0.26 * rider_box.height,
            rider_box.x1 + 0.76 * rider_box.width,
            rider_box.y1 + 0.48 * rider_box.height,
        )
    return Detection(
        bbox=bib_box,
        confidence=conf,
        class_id=0,
        class_name="person",
        rider_bbox=rider_box,
        bib_localized=True,
        bib_loc_source="cv",
    )


# --------------------------------------------------------------------------------------
# 1. Three-band HSV/Lab Appearance Extractor
# --------------------------------------------------------------------------------------


def test_three_band_appearance_discriminates_kits_and_helmets() -> None:
    ext = ThreeBandColorAppearanceExtractor()
    frame = np.full((480, 960, 3), 80, dtype=np.uint8)

    # Rider A: Red helmet, Blue jersey, bib "42"
    box_a = BBox(40, 80, 160, 360)
    _draw_rider(frame, box_a, helmet_bgr=(20, 30, 230), jersey_bgr=(220, 80, 20), bib_digits="42")

    # Rider A2: Same kit & helmet at a different position, bib "42"
    box_a2 = BBox(220, 90, 340, 370)
    _draw_rider(frame, box_a2, helmet_bgr=(20, 30, 230), jersey_bgr=(220, 80, 20), bib_digits="42")

    # Teammate B: Same Blue jersey, Yellow helmet
    box_mate = BBox(400, 80, 520, 360)
    _draw_rider(frame, box_mate, helmet_bgr=(20, 225, 240), jersey_bgr=(220, 80, 20), bib_digits="18")

    # Rival C: Yellow helmet, Green jersey
    box_rival = BBox(580, 80, 700, 360)
    _draw_rider(frame, box_rival, helmet_bgr=(20, 225, 240), jersey_bgr=(40, 200, 40), bib_digits="7")

    # Pure white jersey rider (verifies white-bib mask fallback does not zero out descriptor)
    box_white = BBox(760, 80, 880, 360)
    _draw_rider(frame, box_white, helmet_bgr=(230, 230, 230), jersey_bgr=(240, 240, 240), bib_digits="99")

    fa = ext.extract(frame, box_a)
    fa2 = ext.extract(frame, box_a2)
    fmate = ext.extract(frame, box_mate)
    frival = ext.extract(frame, box_rival)
    fwhite = ext.extract(frame, box_white)

    assert fa is not None and fa2 is not None and fmate is not None and frival is not None and fwhite is not None
    assert fa.shape == (96,)
    assert np.linalg.norm(fa) == pytest.approx(1.0, abs=1e-4)
    assert np.linalg.norm(fwhite) == pytest.approx(1.0, abs=1e-4)

    d_same = ext.distance(fa, fa2)
    d_teammate = ext.distance(fa, fmate)
    d_rival = ext.distance(fa, frival)
    d_white = ext.distance(fa, fwhite)

    assert d_same < 0.05
    assert d_teammate > d_same + 0.05
    assert d_rival > 0.30
    assert d_white > 0.25

    blended = blend_appearance(fa, fa2, alpha=0.25)
    assert blended is not None and np.linalg.norm(blended) == pytest.approx(1.0, abs=1e-4)


# --------------------------------------------------------------------------------------
# 2. dt-aware Kalman continuity across dropped-frame bursts
# --------------------------------------------------------------------------------------


def test_dt_aware_kalman_survives_dropped_frame_bursts() -> None:
    """Fast sprinter jumping >1 box width during a 4-frame drop keeps the same track ID."""
    tr = ByteTrackTracker(track_buffer=10, enable_appearance=False)
    fps = 24.0
    vx_per_frame = 36.0  # 864 px/s -> 4-frame drop moves 144 px (> 110 px box width, IoU = 0!)

    # Warm up velocity over frames 0..6
    tids: list[int] = []
    for f in range(7):
        box = BBox(60.0 + vx_per_frame * f, 100.0, 170.0 + vx_per_frame * f, 360.0)
        states = tr.update([_make_det(box)], f, f / fps)
        assert len(states) == 1
        tids.append(states[0].track_id)
    original_tid = tids[0]
    assert all(t == original_tid for t in tids)

    # Simulate a 4-frame burst drop: jump directly from frame 6 to frame 10!
    f_jump = 10
    box_jump = BBox(60.0 + vx_per_frame * f_jump, 100.0, 170.0 + vx_per_frame * f_jump, 360.0)
    states_after = tr.update([_make_det(box_jump)], f_jump, f_jump / fps)
    assert len(states_after) == 1
    assert states_after[0].track_id == original_tid

    # Continue smoothly on frames 11..14
    for f in range(11, 15):
        box = BBox(60.0 + vx_per_frame * f, 100.0, 170.0 + vx_per_frame * f, 360.0)
        states = tr.update([_make_det(box)], f, f / fps)
        assert len(states) == 1
        assert states[0].track_id == original_tid


# --------------------------------------------------------------------------------------
# 3. Peloton occlusion crossing: 0 ID switches, anti-pollution guard, ORU velocity recovery
# --------------------------------------------------------------------------------------


def test_peloton_occlusion_crossing_zero_id_switches_and_oru_recovery() -> None:
    tr = ByteTrackTracker(track_buffer=15, enable_appearance=True)
    fps = 30.0

    # Rider A (red helmet, blue jersey) moves right at 16 px/frame.
    # Rider B (yellow helmet, green jersey) moves left-to-right faster (26 px/frame), overtaking
    # right across Rider A and completely occluding Rider A on frames 9..13.
    tid_a: Optional[int] = None
    tid_b: Optional[int] = None
    overlap_guard_triggered = False
    post_oru_vx: Optional[float] = None

    for f in range(22):
        frame = np.full((540, 1280, 3), 75, dtype=np.uint8)
        ax1 = 120.0 + 16.0 * f
        bx1 = 10.0 + 26.0 * f
        box_a = BBox(ax1, 120.0, ax1 + 110.0, 380.0)
        box_b = BBox(bx1, 124.0, bx1 + 110.0, 384.0)

        a_occluded = 9 <= f <= 13
        dets: list[Detection] = []
        if not a_occluded:
            bib_a = _draw_rider(
                frame, box_a, helmet_bgr=(20, 30, 230), jersey_bgr=(220, 80, 20), bib_digits="42"
            )
            dets.append(_make_det(box_a, bib_a))
        bib_b = _draw_rider(
            frame, box_b, helmet_bgr=(20, 225, 240), jersey_bgr=(40, 200, 40), bib_digits="18"
        )
        dets.append(_make_det(box_b, bib_b))

        states = tr.update(dets, f, f / fps, frame_bgr=frame)

        # Match returned states to ground truth by center proximity for verification.
        for st in states:
            da = abs(st.rider_bbox.center[0] - box_a.center[0])
            db = abs(st.rider_bbox.center[0] - box_b.center[0])
            if not a_occluded and da < db:
                if tid_a is None:
                    tid_a = st.track_id
                assert st.track_id == tid_a, f"ID switch for Rider A at frame {f}: {st.track_id} != {tid_a}"
                if f == 14:
                    post_oru_vx = st.velocity_xy[0]
            else:
                if tid_b is None:
                    tid_b = st.track_id
                assert st.track_id == tid_b, f"ID switch for Rider B at frame {f}: {st.track_id} != {tid_b}"

            # During heavy spatial overlap (around frames 7-8), anti-pollution guard must freeze EMA.
            if not a_occluded and f in (7, 8) and not st.appearance_updated:
                overlap_guard_triggered = True

    assert tid_a is not None and tid_b is not None and tid_a != tid_b
    assert overlap_guard_triggered, "Expected anti-pollution guard to freeze appearance during overlap"
    assert post_oru_vx is not None and 10.0 <= post_oru_vx <= 24.0, (
        f"Expected smooth ORU-recovered velocity near 16 px/frame, got {post_oru_vx}"
    )


# --------------------------------------------------------------------------------------
# 4. Long-occlusion tracklet stitching (kinematic+Re-ID, bib-driven, & guardrails)
# --------------------------------------------------------------------------------------


class _ScriptedDetector:
    def __init__(self, script: dict[int, list[Detection]]) -> None:
        self.script = script

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        idx = int(frame_bgr[0, 0, 0])
        return list(self.script.get(idx, []))


class _ScriptedOCR:
    def __init__(self, read_fn: Any) -> None:
        self.read_fn = read_fn

    def read(self, crop_bgr: np.ndarray) -> OCRResult:
        txt, conf = self.read_fn(crop_bgr)
        return OCRResult(text=txt, raw_text=txt, confidence=conf, latency_ms=0.2)


def test_long_occlusion_kinematic_and_reid_tracklet_stitching() -> None:
    """Track expires during long occlusion (>track_buffer) and stitches via kinematics + 3-band Re-ID."""
    fps = 30.0
    script: dict[int, list[Detection]] = {}
    frames: list[np.ndarray] = []

    for f in range(28):
        frame = np.full((480, 1280, 3), 70, dtype=np.uint8)
        frame[0, 0, 0] = f
        if f <= 6 or f >= 16:
            x1 = 80.0 + 18.0 * f
            box = BBox(x1, 100.0, x1 + 110.0, 360.0)
            bib = _draw_rider(
                frame, box, helmet_bgr=(20, 30, 230), jersey_bgr=(220, 80, 20), bib_digits="42"
            )
            script[f] = [_make_det(box, bib)]
        else:
            # 9-frame complete occlusion (> track_buffer=3 -> forces track expiry!)
            script[f] = []
        frames.append(frame)

    pipe = BibCapturePipeline(
        detector=_ScriptedDetector(script),
        ocr_backend=_ScriptedOCR(lambda _c: ("42", 0.94)),
        tracker=ByteTrackTracker(track_buffer=3, enable_appearance=True),
        sharpness_gate=SharpnessGate(target_ocr_hz=30.0, min_sharpness=5.0),
        consensus=TrackConsensus(finish_line_y=360.0),
        enable_tracklet_stitching=True,
        stitch_window_s=3.0,
    )

    merges: list[tuple[int, int]] = []
    for f, fr in enumerate(frames):
        rec = pipe.process_frame(fr, f, f / fps)
        merges.extend(rec["stitched_merges"])

    events = pipe.finalize()
    assert len(merges) == 1, f"Expected 1 stitched merge, got {merges}"
    assert pipe.stitched_tracks_count == 1
    assert len(events) == 1, f"Expected single merged event, got {events}"
    assert events[0].bib_number == "42"
    assert events[0].status == "confirmed"
    assert events[0].votes_count >= 4


def test_bib_driven_stitching_and_conflicting_bib_guardrail() -> None:
    """Bib-driven stitch merges same bib within window, but NEVER merges conflicting bibs or expired windows."""
    fps = 24.0

    # --- Part A: Bib-driven stitch without visual Re-ID ---
    script_a: dict[int, list[Detection]] = {}
    frames_a: list[np.ndarray] = []
    for f in range(24):
        fr = np.full((480, 960, 3), 70, dtype=np.uint8)
        fr[0, 0, 0] = f
        if f <= 5 or f >= 14:
            x1 = 100.0 + 14.0 * f
            box = BBox(x1, 100.0, x1 + 110.0, 350.0)
            bib = _draw_rider(fr, box, helmet_bgr=(30, 30, 220), jersey_bgr=(200, 70, 20), bib_digits="42")
            script_a[f] = [_make_det(box, bib)]
        else:
            script_a[f] = []
        frames_a.append(fr)

    pipe_a = BibCapturePipeline(
        detector=_ScriptedDetector(script_a),
        ocr_backend=_ScriptedOCR(lambda _c: ("42", 0.95)),
        tracker=ByteTrackTracker(track_buffer=2, enable_appearance=False),
        sharpness_gate=SharpnessGate(target_ocr_hz=24.0, min_sharpness=5.0),
        consensus=TrackConsensus(),
        enable_tracklet_stitching=True,
        stitch_window_s=3.0,
    )
    for f, fr in enumerate(frames_a):
        pipe_a.process_frame(fr, f, f / fps)
    events_a = pipe_a.finalize()
    assert pipe_a.stitched_tracks_count == 1
    assert len(events_a) == 1 and events_a[0].bib_number == "42"

    # --- Part B: Conflicting strong bibs must NEVER merge even with similar colors ---
    script_b: dict[int, list[Detection]] = {}
    frames_b: list[np.ndarray] = []
    current_bib = {"val": "42"}
    for f in range(24):
        fr = np.full((480, 960, 3), 70, dtype=np.uint8)
        fr[0, 0, 0] = f
        if f <= 5:
            box = BBox(100.0 + 10.0 * f, 100.0, 210.0 + 10.0 * f, 350.0)
            bib = _draw_rider(fr, box, helmet_bgr=(30, 30, 220), jersey_bgr=(200, 70, 20), bib_digits="42")
            script_b[f] = [_make_det(box, bib)]
        elif f >= 14:
            # Farther box so Trigger A does not fire prematurely before OCR reads bib "18"
            box = BBox(620.0 + 10.0 * (f - 14), 100.0, 730.0 + 10.0 * (f - 14), 350.0)
            bib = _draw_rider(fr, box, helmet_bgr=(30, 30, 220), jersey_bgr=(200, 70, 20), bib_digits="18")
            script_b[f] = [_make_det(box, bib)]
        else:
            script_b[f] = []
        frames_b.append(fr)

    pipe_b = BibCapturePipeline(
        detector=_ScriptedDetector(script_b),
        ocr_backend=_ScriptedOCR(lambda _c: (current_bib["val"], 0.95)),
        tracker=ByteTrackTracker(track_buffer=2, enable_appearance=False),
        sharpness_gate=SharpnessGate(target_ocr_hz=24.0, min_sharpness=5.0),
        consensus=TrackConsensus(),
        enable_tracklet_stitching=True,
        stitch_window_s=3.0,
    )
    for f, fr in enumerate(frames_b):
        current_bib["val"] = "42" if f <= 5 else "18"
        pipe_b.process_frame(fr, f, f / fps)
    events_b = pipe_b.finalize()
    assert pipe_b.stitched_tracks_count == 0
    assert {ev.bib_number for ev in events_b} == {"42", "18"}

    # --- Part C: Exceeding stitch_window_s (e.g., next lap) must NOT merge ---
    pipe_c = BibCapturePipeline(
        detector=_ScriptedDetector(script_a),
        ocr_backend=_ScriptedOCR(lambda _c: ("42", 0.95)),
        tracker=ByteTrackTracker(track_buffer=2, enable_appearance=False),
        sharpness_gate=SharpnessGate(target_ocr_hz=24.0, min_sharpness=5.0),
        consensus=TrackConsensus(),
        enable_tracklet_stitching=True,
        stitch_window_s=1.0,
    )
    for f, fr in enumerate(frames_a):
        # Jump 4 seconds forward at frame 14 (simulating a later lap pass).
        ts = (f / fps) if f < 14 else (4.5 + (f - 14) / fps)
        pipe_c.process_frame(fr, f, ts)
    events_c = pipe_c.finalize()
    assert pipe_c.stitched_tracks_count == 0
    assert len(events_c) == 2


# --------------------------------------------------------------------------------------
# 5. CPU latency micro-benchmark for 10-rider peloton frame
# --------------------------------------------------------------------------------------


def test_peloton_tracker_cpu_latency_budget() -> None:
    """10-rider peloton tracking + 3-band Re-ID stays lightweight on CPU."""
    tr = ByteTrackTracker(track_buffer=15, enable_appearance=True)
    frame = np.full((720, 1280, 3), 75, dtype=np.uint8)
    colors = [
        ((20, 30, 230), (220, 80, 20)),
        ((20, 220, 240), (40, 190, 40)),
        ((230, 230, 230), (190, 40, 160)),
        ((20, 140, 240), (30, 40, 60)),
        ((240, 200, 40), (20, 40, 220)),
    ]

    # Pre-build 20 frames with 10 simultaneous moving riders
    samples: list[tuple[np.ndarray, list[Detection]]] = []
    for f in range(20):
        fr = frame.copy()
        dets: list[Detection] = []
        for r in range(10):
            x1 = 40.0 + r * 110.0 + 4.0 * f
            y1 = 160.0 + (r % 2) * 40.0
            box = BBox(x1, y1, x1 + 85.0, y1 + 220.0)
            h_col, j_col = colors[r % len(colors)]
            bib = _draw_rider(fr, box, helmet_bgr=h_col, jersey_bgr=j_col, bib_digits=str(10 + r))
            dets.append(_make_det(box, bib))
        samples.append((fr, dets))

    # Warmup 2 frames
    for f in range(2):
        tr.update(samples[f][1], f, f / 30.0, frame_bgr=samples[f][0])

    t0 = time.perf_counter()
    for f in range(2, 20):
        states = tr.update(samples[f][1], f, f / 30.0, frame_bgr=samples[f][0])
        assert len(states) == 10
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    mean_ms = elapsed_ms / 18.0
    # Generous CI ceiling while verifying pure-CPU lightweight execution.
    assert mean_ms < 25.0, f"Tracker+Re-ID too slow on 10-rider frame: {mean_ms:.2f} ms/frame"
