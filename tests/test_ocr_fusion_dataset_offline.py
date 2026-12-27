"""Offline CPU tests for Phase 4: char-level OCR fusion, Pass-2 refinement, frame-plate ROI & dataset logger.

Zero network calls, zero model downloads, deterministic offline execution.
"""

from __future__ import annotations

from datetime import date, datetime, time
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import STATUT_PRET, TYPE_CLM  # noqa: E402
import database  # noqa: E402
from models import Base, Coureur, Course  # noqa: E402
import modules.detection_live as detection_live  # noqa: E402
from vision.bib_localizer import HybridBibLocalizer  # noqa: E402
from vision.consensus import TrackConsensus  # noqa: E402
from vision.pipeline import BibCapturePipeline  # noqa: E402
from vision.preprocess import SharpnessGate  # noqa: E402
from vision.tracking import ByteTrackTracker  # noqa: E402
from vision.types import BBox, BibReadEvent, Detection, OCRResult, TrackState  # noqa: E402


# --------------------------------------------------------------------------------------
# 1. Character-level probability fusion & digit confusion priors
# --------------------------------------------------------------------------------------


def test_char_level_fusion_resolves_three_way_partial_blur_tie() -> None:
    cons = TrackConsensus(min_votes=2, min_agreement=0.55)
    rider = BBox(100, 100, 200, 320)
    bib = BBox(120, 150, 180, 200)

    def _tr(f: int) -> TrackState:
        return TrackState(
            track_id=1,
            rider_bbox=rider,
            bib_bbox=bib,
            confidence=0.90,
            frame_idx=f,
            hits=f + 1,
            age=f + 1,
            time_since_update=0,
            bib_localized=True,
        )

    # 3-way whole-string tie ("13", "78", "18") where blurred digits have low char confidences
    cons.add_vote(_tr(0), OCRResult("13", "13", 0.72, 1.0, char_confidences=[0.95, 0.35]), 140.0, 0.00)
    cons.add_vote(_tr(1), OCRResult("78", "78", 0.72, 1.0, char_confidences=[0.35, 0.95]), 140.0, 0.05)
    cons.add_vote(_tr(2), OCRResult("18", "18", 0.72, 1.0, char_confidences=[0.88, 0.86]), 140.0, 0.10)

    ev = cons.get_event(1)
    assert ev.bib_number == "18"
    assert ev.status == "confirmed"

    # Even pure 2-read synthesis without an exact "18" frame ("13" + "78") fuses to "18"
    cons2 = TrackConsensus(min_votes=2, min_agreement=0.55)
    cons2.add_vote(_tr(0), OCRResult("13", "13", 0.75, 1.0, char_confidences=[0.96, 0.30]), 150.0, 0.00)
    cons2.add_vote(_tr(1), OCRResult("78", "78", 0.75, 1.0, char_confidences=[0.30, 0.96]), 150.0, 0.05)
    ev2 = cons2.get_event(1)
    assert ev2.bib_number == "18"


# --------------------------------------------------------------------------------------
# 2. Pass-2 deferred OCR refinement (resolves tentative, skips cleanly confirmed)
# --------------------------------------------------------------------------------------


def test_pass2_deferred_refinement_resolves_tentative_and_skips_confirmed() -> None:
    calls_by_width: list[int] = []

    class _Det:
        def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
            idx = int(frame_bgr[0, 0, 0])
            dets: list[Detection] = []
            # Track 1 (left): only seen on frame 0 -> 1 single weak Pass-1 vote (tentative!)
            if idx == 0:
                r1 = BBox(60, 80, 180, 320)
                b1 = BBox(85, 130, 155, 185)
                dets.append(Detection(bbox=b1, confidence=0.92, class_id=0, class_name="person", rider_bbox=r1, bib_localized=True))
            # Track 2 (right): seen cleanly on frames 0..3 -> 4 unanimous Pass-1 votes (confirmed!)
            if idx <= 3:
                r2 = BBox(360, 80, 480, 320)
                b2 = BBox(385, 130, 455, 185)
                dets.append(Detection(bbox=b2, confidence=0.95, class_id=0, class_name="person", rider_bbox=r2, bib_localized=True))
            return dets

    class _OCR:
        def read(self, crop_bgr: np.ndarray) -> OCRResult:
            w = int(crop_bgr.shape[1])
            calls_by_width.append(w)
            # Pass-2 wide variant (w >= 160) recovers clean "18" for the tentative track!
            if w >= 160:
                return OCRResult("18", "18", 0.94, 0.5, char_confidences=[0.95, 0.93])
            # Distinguish left (yellowish) vs right (bluish) crop independent of gray letterbox padding
            mean_b = float(np.mean(crop_bgr[:, :, 0]))
            mean_r = float(np.mean(crop_bgr[:, :, 2]))
            if mean_b > mean_r + 15.0:
                return OCRResult("42", "42", 0.96, 0.5, char_confidences=[0.96, 0.96])
            return OCRResult("18", "18", 0.86, 0.5, char_confidences=[0.88, 0.84])

    pipe = BibCapturePipeline(
        detector=_Det(),
        ocr_backend=_OCR(),
        tracker=ByteTrackTracker(track_buffer=1, enable_appearance=False),
        sharpness_gate=SharpnessGate(target_ocr_hz=30.0, min_sharpness=5.0),
        consensus=TrackConsensus(min_votes=2, min_agreement=0.55),
        enable_tracklet_stitching=False,
        enable_pass2_refinement=True,
    )

    for f in range(5):
        fr = np.full((400, 600, 3), 80, dtype=np.uint8)
        fr[0, 0, 0] = f
        # Left crop (yellowish BGR) with sharp bars
        cv2.rectangle(fr, (85, 130), (155, 185), (40, 220, 235), thickness=-1)
        cv2.rectangle(fr, (100, 145), (140, 170), (15, 15, 15), thickness=-1)
        # Right crop (bluish BGR) with sharp bars
        cv2.rectangle(fr, (385, 130), (455, 185), (240, 200, 50), thickness=-1)
        cv2.rectangle(fr, (400, 145), (440, 170), (15, 15, 15), thickness=-1)
        pipe.process_frame(fr, f, f / 24.0)

    events = pipe.finalize()
    by_bib = {ev.bib_number: ev for ev in events}
    assert pipe.pass2_refinements_count == 1, "Pass 2 should run ONLY on the 1 tentative track, skipping confirmed track #2"
    assert pipe.pass2_resolved_count == 1
    assert any(w >= 160 for w in calls_by_width)
    assert by_bib["18"].status == "confirmed"
    assert by_bib["42"].status == "confirmed"


# --------------------------------------------------------------------------------------
# 3. Bike frame-plate ROI fallback when torso bib is hidden
# --------------------------------------------------------------------------------------


def test_bike_frame_plate_roi_fallback_when_torso_bib_hidden() -> None:
    frame = np.full((500, 700, 3), 50, dtype=np.uint8)
    rider_box = BBox(200, 60, 340, 320)
    bike_box = BBox(160, 220, 420, 440)

    # Dark featureless torso (NO torso bib!)
    cv2.rectangle(frame, (200, 60), (340, 320), (35, 35, 45), thickness=-1)
    # Crisp white under-saddle frame plate inside upper bicycle_bbox with dark digits
    cv2.rectangle(frame, (255, 255), (325, 305), (242, 242, 242), thickness=-1)
    cv2.putText(frame, "42", (268, 294), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (15, 15, 15), 3, cv2.LINE_8)

    tr = TrackState(
        track_id=5,
        rider_bbox=rider_box,
        bib_bbox=BBox(210, 100, 330, 220),
        bicycle_bbox=bike_box,
        confidence=0.92,
        frame_idx=0,
        hits=1,
        age=1,
        time_since_update=0,
        bib_localized=False,
    )
    localizer = HybridBibLocalizer(enable_text_det_fallback=False)
    loc = localizer.refine_track(frame, tr, 0, 0.0, bib_side="auto")
    assert loc.localized is True
    assert loc.source == "plate"
    assert localizer.stats()["plate"] == 1


# --------------------------------------------------------------------------------------
# 4. Opt-in active-learning dataset logger (off by default, logs crops + frame + JSONL when on)
# --------------------------------------------------------------------------------------


@pytest.fixture()
def isolated_phase4_db(tmp_path: Path):
    prev_engine = database.engine
    prev_init = database.base_initialisee
    prev_bind = database.Session.kw.get("bind")

    db_path = tmp_path / "phase4_race.db"
    eng = create_engine(
        database.construire_url_sqlite(db_path),
        connect_args={"check_same_thread": False},
    )
    Base.metadata.create_all(bind=eng)
    TS = sessionmaker(bind=eng)
    s = TS()
    try:
        s.add(
            Course(
                nom="Course Phase 4",
                date=date(2026, 9, 29),
                lieu="Thonon",
                type_course=TYPE_CLM,
                heure_depart=time(9, 0, 0),
            )
        )
        s.add_all(
            [
                Coureur(nom="ALPHA", prenom="Alice", sexe="F", date_naissance=date(1996, 1, 1), categorie="Femme", dossard=42, heure_depart=time(9, 0, 0), statut=STATUT_PRET),
                Coureur(nom="BRAVO", prenom="Bob", sexe="M", date_naissance=date(1994, 2, 2), categorie="Open", dossard=18, heure_depart=time(9, 0, 30), statut=STATUT_PRET),
            ]
        )
        s.commit()
    finally:
        s.close()
        eng.dispose()

    database.initialiser_base(db_path)
    crops_root = tmp_path / "vision_crops"
    dataset_root = tmp_path / "vision_dataset"
    prev_crops = detection_live._service.review._crops_root
    prev_ds = detection_live._service.review.dataset_logger.dataset_root
    prev_lookup = detection_live._service.review._frame_lookup

    detection_live._service.review._crops_root = crops_root
    detection_live._service.review.dataset_logger.set_dataset_root(dataset_root)
    detection_live._service.review._recent_accepted_bibs.clear()
    detection_live._service.review._undo_stack.clear()

    try:
        yield tmp_path, dataset_root
    finally:
        detection_live._service.stop_worker()
        detection_live._service.review._crops_root = prev_crops
        detection_live._service.review.dataset_logger.set_dataset_root(prev_ds)
        detection_live._service.review._frame_lookup = prev_lookup
        if database.engine is not None and database.engine is not prev_engine:
            database.engine.dispose()
        database.engine = prev_engine
        database.base_initialisee = prev_init
        database.Session.configure(bind=prev_bind)


def test_active_learning_dataset_logger_opt_in_and_override_capture(isolated_phase4_db) -> None:
    _tmp, dataset_root = isolated_phase4_db
    review = detection_live._service.review
    review.update_settings({"confirmation_mode": "manual_only"})
    assert review.get_settings()["enable_dataset_logging"] is False

    fake_frame_jpg = b"\xff\xd8\xff\xe0RING_FRAME_JPEG\xff\xd9"
    review._frame_lookup = lambda _fidx: fake_frame_jpg

    anchor = datetime(2026, 9, 29, 9, 10, 0)
    crop_arr = np.full((50, 90, 3), 220, dtype=np.uint8)

    # 1. With enable_dataset_logging=False (default), validating writes NOTHING to dataset_root
    ev1 = BibReadEvent(
        track_id=1, bib_number="42", confidence=0.92, votes_count=3,
        agreement_ratio=1.0, weighted_agreement=1.0, in_start_list=True,
        first_seen_frame=0, last_seen_frame=10, first_seen_ts_s=0.0, last_seen_ts_s=0.5,
        best_frame_idx=5, best_sharpness=200.0, crossing_frame=7, crossing_ts_s=0.3,
        top_candidates=[("42", 1.0)], status="confirmed", best_frame_ts_s=0.25,
    )
    row1 = review.handle_track_event("sess_ds", ev1, [{"crop_bgr": crop_arr, "sharpness": 200.0}], is_final=True, anchor_wall_dt=anchor)
    review.accept_detection(row1["id"])
    assert not dataset_root.exists()

    # 2. Enable opt-in dataset logging, then override raw "13" -> final "18"
    updated = review.update_settings({"enable_dataset_logging": True})
    assert updated["enable_dataset_logging"] is True

    ev2 = BibReadEvent(
        track_id=2, bib_number="13", confidence=0.65, votes_count=2,
        agreement_ratio=0.5, weighted_agreement=0.5, in_start_list=False,
        first_seen_frame=20, last_seen_frame=30, first_seen_ts_s=1.0, last_seen_ts_s=1.5,
        best_frame_idx=25, best_sharpness=180.0, crossing_frame=28, crossing_ts_s=1.3,
        top_candidates=[("13", 0.5), ("18", 0.4)], status="tentative", best_frame_ts_s=1.2,
    )
    row2 = review.handle_track_event("sess_ds", ev2, [{"crop_bgr": crop_arr, "sharpness": 180.0}], is_final=True, anchor_wall_dt=anchor)
    review.override_detection(row2["id"], "18")

    manifest = dataset_root / "phase4_race" / "manifest.jsonl"
    assert manifest.is_file()
    lines = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 1
    entry = lines[0]
    assert entry["raw_bib"] == "13"
    assert entry["final_bib"] == "18"
    assert entry["was_corrected"] is True
    assert entry["decision"] == "corrected"
    assert len(entry["crop_files"]) == 1
    assert (dataset_root / "phase4_race" / entry["crop_files"][0]).is_file()
    assert entry["frame_file"] is not None
    assert (dataset_root / "phase4_race" / entry["frame_file"]).read_bytes() == fake_frame_jpg
