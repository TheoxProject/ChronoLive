"""Offline CPU tests for Phase 3: 2D angled finish line, direction filter, bike-front anchor & 60 FPS relock.

Zero network calls, zero model downloads, deterministic offline execution.
"""

from __future__ import annotations

from datetime import date, datetime, time
from pathlib import Path
import sys

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app as chronolive_app  # noqa: E402
from config import PORT_PRIVE, PORT_PUBLIC, STATUT_ARRIVE, STATUT_PRET, TYPE_CLM  # noqa: E402
from core import get_event_bus  # noqa: E402
import database  # noqa: E402
from models import Arrivee, Base, Coureur, Course, VisionDetection  # noqa: E402
import modules.detection_live as detection_live  # noqa: E402
from vision.consensus import TrackConsensus  # noqa: E402
from vision.tracking import ByteTrackTracker, compute_crossing_anchor  # noqa: E402
from vision.types import BBox, BibReadEvent, Detection, TrackState  # noqa: E402


# --------------------------------------------------------------------------------------
# 1. Arbitrary 2D angled finish-line sub-frame crossing & direction filter
# --------------------------------------------------------------------------------------


def test_2d_angled_finish_line_crossing_and_subframe_interpolation() -> None:
    # Diagonal line P1=(100, 350) -> P2=(900, 150) on 1000x500 frame; midpoint is (500, 250).
    cons = TrackConsensus(
        finish_line=((0.10, 0.70), (0.90, 0.30)),
        crossing_direction="any",
    )
    fps = 60.0
    anchor_hist = [
        (3, 3 / fps, 500.0, 310.0),
        (4, 4 / fps, 500.0, 270.0),
        (5, 5 / fps, 500.0, 220.0),  # crosses y=250 at alpha = (270 - 250) / (270 - 220) = 0.40
    ]
    tr = TrackState(
        track_id=1,
        rider_bbox=BBox(460, 100, 540, 220),
        bib_bbox=BBox(480, 140, 520, 170),
        confidence=0.95,
        frame_idx=5,
        hits=3,
        age=3,
        time_since_update=0,
        anchor_history=anchor_hist,
    )
    cons.update_track_sighting(tr, 5 / fps, frame_height=500, frame_width=1000)
    ev = cons.get_event(1)
    assert ev.crossing_frame == 4
    assert ev.crossing_ts_s == pytest.approx((4.0 + 0.40) / fps, abs=1e-6)


def test_2d_crossing_direction_filter_rejects_wrong_way_and_off_segment() -> None:
    # P1=(100, 350) -> P2=(900, 150): dx=+800, dy=-200.
    # Moving upward (y: 270 -> 220) at x=500 transitions s = dx*(y-350) - dy*(x-100) from +16000 to -24000 ("negative").
    cons = TrackConsensus(
        finish_line=((0.10, 0.70), (0.90, 0.30)),
        crossing_direction="negative",
    )

    # Valid direction (upward)
    tr_ok = TrackState(
        track_id=1,
        rider_bbox=BBox(460, 100, 540, 220),
        bib_bbox=BBox(480, 140, 520, 170),
        confidence=0.95,
        frame_idx=2,
        hits=2,
        age=2,
        time_since_update=0,
        anchor_history=[(1, 0.1, 500.0, 270.0), (2, 0.2, 500.0, 220.0)],
    )
    cons.update_track_sighting(tr_ok, 0.2, frame_height=500, frame_width=1000)
    assert cons.get_event(1).crossing_ts_s is not None

    # Wrong-way warmup rider (downward y: 220 -> 270) must be REJECTED
    tr_rev = TrackState(
        track_id=2,
        rider_bbox=BBox(460, 100, 540, 270),
        bib_bbox=BBox(480, 140, 520, 170),
        confidence=0.95,
        frame_idx=2,
        hits=2,
        age=2,
        time_since_update=0,
        anchor_history=[(1, 0.1, 500.0, 220.0), (2, 0.2, 500.0, 270.0)],
    )
    cons.update_track_sighting(tr_rev, 0.2, frame_height=500, frame_width=1000)
    assert cons.get_event(2).crossing_ts_s is None

    # Off-segment spectator at x=10 (well left of P1.x=100) must be REJECTED
    tr_off = TrackState(
        track_id=3,
        rider_bbox=BBox(0, 150, 20, 300),
        bib_bbox=BBox(2, 180, 18, 220),
        confidence=0.95,
        frame_idx=2,
        hits=2,
        age=2,
        time_since_update=0,
        anchor_history=[(1, 0.1, 10.0, 420.0), (2, 0.2, 10.0, 320.0)],
    )
    cons.update_track_sighting(tr_off, 0.2, frame_height=500, frame_width=1000)
    assert cons.get_event(3).crossing_ts_s is None


# --------------------------------------------------------------------------------------
# 2. Bike-front leading-edge anchor & ByteTrack propagation
# --------------------------------------------------------------------------------------


def test_bike_front_leading_edge_anchor_and_tracker_propagation() -> None:
    rider = BBox(100.0, 100.0, 200.0, 320.0)
    bike = BBox(90.0, 220.0, 245.0, 340.0)

    # Moving right -> front wheel right edge (245, 340)
    assert compute_crossing_anchor(rider, bike, (18.0, 0.0)) == (245.0, 340.0)
    # Moving left -> front wheel left edge (90, 340)
    assert compute_crossing_anchor(rider, bike, (-18.0, 0.0)) == (90.0, 340.0)
    # No bike -> rider bottom-center fallback (150, 320)
    assert compute_crossing_anchor(rider, None, (18.0, 0.0)) == (150.0, 320.0)

    # Tracker propagates bicycle_bbox and populates 2D anchor_history that crosses vertical line x=300
    tr = ByteTrackTracker(enable_appearance=False)
    cons = TrackConsensus(finish_line=((300.0, 50.0), (300.0, 450.0)), crossing_direction="any")
    for f in range(6):
        dx = 25.0 * f
        r_box = BBox(120.0 + dx, 100.0, 210.0 + dx, 320.0)
        b_box = BBox(110.0 + dx, 220.0, 255.0 + dx, 340.0)  # bike right edge hits 300 between f=1 (280) and f=2 (305)!
        det = Detection(
            bbox=BBox(140.0 + dx, 160.0, 190.0 + dx, 210.0),
            confidence=0.95,
            class_id=0,
            class_name="person",
            rider_bbox=r_box,
            bicycle_bbox=b_box,
            bib_localized=True,
        )
        states = tr.update([det], f, f / 30.0)
        assert len(states) == 1
        assert states[0].bicycle_bbox == b_box
        cons.update_track_sighting(states[0], f / 30.0, frame_height=500, frame_width=800)

    ev = cons.get_event(1)
    assert ev.crossing_frame == 2
    assert ev.crossing_ts_s is not None and ev.crossing_ts_s < (2.5 / 30.0)


# --------------------------------------------------------------------------------------
# 3. DB auto-migration, settings validation & atomic relock_timestamp (HTTP + 403 public)
# --------------------------------------------------------------------------------------


@pytest.fixture()
def isolated_phase3_db(tmp_path: Path):
    prev_engine = database.engine
    prev_init = database.base_initialisee
    prev_bind = database.Session.kw.get("bind")

    db_path = tmp_path / "phase3_race.db"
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
                nom="Critérium Phase 3",
                date=date(2026, 9, 29),
                lieu="Thonon",
                type_course=TYPE_CLM,
                heure_depart=time(9, 0, 0),
            )
        )
        s.add(
            Coureur(
                nom="MERCKX",
                prenom="Eddy",
                sexe="M",
                date_naissance=date(1995, 6, 17),
                categorie="Open",
                dossard=42,
                heure_depart=time(9, 0, 0),
                statut=STATUT_PRET,
            )
        )
        s.commit()
    finally:
        s.close()
        eng.dispose()

    database.initialiser_base(db_path)
    detection_live._service.review._recent_accepted_bibs.clear()
    detection_live._service.review._undo_stack.clear()

    try:
        yield tmp_path, db_path
    finally:
        detection_live._service.stop_worker()
        if database.engine is not None and database.engine is not prev_engine:
            database.engine.dispose()
        database.engine = prev_engine
        database.base_initialisee = prev_init
        database.Session.configure(bind=prev_bind)


def test_settings_2d_line_persistence_and_atomic_relock_timestamp(isolated_phase3_db) -> None:
    review = detection_live._service.review

    # Persist 2D angled finish line & direction
    updated = review.update_settings({
        "finish_line": [[0.12, 0.75], [0.88, 0.35]],
        "crossing_direction": "positive",
    })
    assert updated["finish_line"] == [[0.12, 0.75], [0.88, 0.35]]
    assert updated["finish_line_y"] is None
    assert updated["crossing_direction"] == "positive"

    with pytest.raises(ValueError):
        review.update_settings({"finish_line": [[0.5, 0.5], [0.51, 0.51]]})  # too short
    with pytest.raises(ValueError):
        review.update_settings({"crossing_direction": "sideways"})

    # Create & classify detection for bib #42 at 09:10:00.500 (600.50s = 60050 cs)
    anchor = datetime(2026, 9, 29, 9, 10, 0)
    ev = BibReadEvent(
        track_id=7,
        bib_number="42",
        confidence=0.95,
        votes_count=4,
        agreement_ratio=1.0,
        weighted_agreement=1.0,
        in_start_list=True,
        first_seen_frame=190,
        last_seen_frame=220,
        first_seen_ts_s=0.0,
        last_seen_ts_s=0.8,
        best_frame_idx=205,
        best_sharpness=300.0,
        crossing_frame=208,
        crossing_ts_s=0.500,
        top_candidates=[("42", 1.0)],
        status="confirmed",
        best_frame_ts_s=0.450,
    )
    row_dict = review.handle_track_event("sess_p3", ev, [], is_final=True, anchor_wall_dt=anchor)
    det_id = row_dict["id"]
    assert row_dict["decision"] == "auto_accepted"
    assert row_dict["arrivee_id"] is not None

    # Listen for ranking_updated on the Flask app's EventBus during relock
    ranking_events: list[str] = []
    with chronolive_app.app.app_context():
        bus = get_event_bus()

    def _on_ranking(**_kw):
        ranking_events.append("updated")

    bus.subscribe("ranking_updated", _on_ranking)
    try:
        client = chronolive_app.app.test_client()
        priv = f"http://127.0.0.1:{PORT_PRIVE}"
        pub = f"http://127.0.0.1:{PORT_PUBLIC}"

        # Public port strictly 403
        r_pub = client.post(
            f"/detection/review/{det_id}/relock_timestamp",
            json={"timestamp_iso": "2026-09-29T09:10:01.250000", "frame_idx": 211},
            base_url=pub,
        )
        assert r_pub.status_code == 403

        # Private port atomically re-locks VisionDetection + Arrivee + Coureur.temps_centisecondes
        r_ok = client.post(
            f"/detection/review/{det_id}/relock_timestamp",
            json={"timestamp_iso": "2026-09-29T09:10:01.250000", "frame_idx": 211},
            base_url=priv,
        )
        assert r_ok.status_code == 200
        body = r_ok.get_json()
        assert body["ok"] is True
        assert body["detection"]["crossing_frame"] == 211
        assert body["detection"]["locked_timestamp_iso"].startswith("2026-09-29T09:10:01.25")
        assert len(ranking_events) >= 1

        # Verify SQLite Arrivee & Coureur updated atomically
        s = database.Session()
        try:
            det_row = s.query(VisionDetection).filter_by(id=det_id).first()
            arr = s.query(Arrivee).filter_by(id=det_row.arrivee_id).first()
            rider = s.query(Coureur).filter_by(dossard=42).first()
            assert arr.timestamp == datetime(2026, 9, 29, 9, 10, 1, 250000)
            assert rider.statut == STATUT_ARRIVE
            assert rider.heure_arrivee == time(9, 10, 1, 250000)
            assert rider.temps_centisecondes == 60125
        finally:
            s.close()
    finally:
        bus.unsubscribe("ranking_updated", _on_ranking)
