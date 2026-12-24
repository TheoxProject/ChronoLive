"""Offline ChronoLive integration tests for real-time vision & Commissaire Review Loop.

All tests run on CPU with fake/stub detector & OCR backends and temporary SQLite
databases — zero network calls, zero model downloads.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from pathlib import Path
import tempfile
import threading
import time as pytime
from typing import Any

import numpy as np
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

import app as chronolive_app
from config import PORT_PRIVE, PORT_PUBLIC, STATUT_ARRIVE, STATUT_INSCRIT, STATUT_PRET, TYPE_CLM
import database
from models import Arrivee, Base, Coureur, Course, VisionDetection
import modules.detection_live as detection_live
from vision.review import CommissaireReviewEngine, build_candidate_chips, levenshtein_distance
from vision.sources import BoundedDropOldestQueue, FrameEnvelope, decode_rotation_byte, parse_android_camera_packet
from vision.types import BBox, BackendStatus, BibReadEvent, Detection, OCRResult
from vision.worker import VisionWorker, VisionWorkerConfig


# --------------------------------------------------------------------------------------
# Fixtures
# --------------------------------------------------------------------------------------


@pytest.fixture()
def isolated_race_db(tmp_path: Path):
    prev_engine = database.engine
    prev_init = database.base_initialisee
    prev_bind = database.Session.kw.get("bind")

    db_path = tmp_path / "integration_race.db"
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
                nom="Test Vision Race",
                date=date(2026, 9, 29),
                lieu="Thonon",
                type_course=TYPE_CLM,
                heure_depart=time(9, 0, 0),
            )
        )
        s.add_all(
            [
                Coureur(nom="ALPHA", prenom="Alice", sexe="F", date_naissance=date(1996, 1, 1), categorie="Femme", dossard=108, heure_depart=time(9, 0, 0), statut=STATUT_PRET),
                Coureur(nom="BRAVO", prenom="Bob", sexe="M", date_naissance=date(1994, 2, 2), categorie="Open", dossard=75, heure_depart=time(9, 0, 30), statut=STATUT_PRET),
                Coureur(nom="CHARLIE", prenom="Claire", sexe="F", date_naissance=date(1998, 3, 3), categorie="Femme", dossard=42, heure_depart=time(9, 1, 0), statut=STATUT_PRET),
                Coureur(nom="DELTA", prenom="Dan", sexe="M", date_naissance=date(1995, 4, 4), categorie="Open", dossard=109, heure_depart=time(9, 1, 30), statut=STATUT_PRET),
                Coureur(nom="UNREADY", prenom="Eve", sexe="F", date_naissance=date(1999, 5, 5), categorie="Femme", dossard=55, heure_depart=None, statut=STATUT_INSCRIT),
            ]
        )
        s.commit()
    finally:
        s.close()
        eng.dispose()

    database.initialiser_base(db_path)
    crops_root = tmp_path / "vision_crops"
    prev_crops = detection_live._service.review._crops_root
    detection_live._service.review._crops_root = crops_root
    detection_live._service.review._recent_accepted_bibs.clear()
    detection_live._service.review._undo_stack.clear()

    try:
        yield tmp_path, db_path, crops_root
    finally:
        detection_live._service.stop_worker()
        detection_live._service.review._crops_root = prev_crops
        if database.engine is not None and database.engine is not prev_engine:
            database.engine.dispose()
        database.engine = prev_engine
        database.base_initialisee = prev_init
        database.Session.configure(bind=prev_bind)


def _make_event(
    track_id: int,
    bib: str | None = "108",
    *,
    status: str = "confirmed",
    votes: int = 4,
    confidence: float = 0.92,
    agreement: float = 0.95,
    in_start_list: bool | None = True,
    crossing_ts_s: float | None = 1.5,
    best_frame_ts_s: float | None = 1.4,
    top_candidates: list[tuple[str, float]] | None = None,
) -> BibReadEvent:
    return BibReadEvent(
        track_id=track_id,
        bib_number=bib,
        confidence=confidence,
        votes_count=votes,
        agreement_ratio=agreement,
        weighted_agreement=agreement,
        in_start_list=in_start_list,
        first_seen_frame=0,
        last_seen_frame=10,
        first_seen_ts_s=0.0,
        last_seen_ts_s=2.0,
        best_frame_idx=5,
        best_sharpness=250.0,
        crossing_frame=8 if crossing_ts_s is not None else None,
        crossing_ts_s=crossing_ts_s,
        top_candidates=top_candidates if top_candidates is not None else ([(bib, 1.0)] if bib else []),
        status=status,  # type: ignore[arg-type]
        best_frame_ts_s=best_frame_ts_s,
    )


def _fake_crops(n: int = 3) -> list[dict[str, Any]]:
    return [
        {
            "crop_bgr": np.full((40, 80, 3), 220 - i * 10, dtype=np.uint8),
            "sharpness": 300.0 - i * 20.0,
        }
        for i in range(n)
    ]


# --------------------------------------------------------------------------------------
# 1. Queue & Non-blocking worker + warmup + expiry/EOF flush
# --------------------------------------------------------------------------------------


def test_bounded_drop_oldest_queue_never_blocks() -> None:
    q = BoundedDropOldestQueue(maxsize=2)
    base_dt = datetime(2026, 9, 29, 9, 10, 0)
    for i in range(5):
        q.put_drop_oldest(FrameEnvelope(frame_bgr=None, frame_idx=i, timestamp_s=i / 24.0, wall_dt=base_dt))
    assert q.qsize == 2
    assert q.dropped_count == 3
    first = q.get(timeout=0.1)
    second = q.get(timeout=0.1)
    assert first is not None and first.frame_idx == 3
    assert second is not None and second.frame_idx == 4


def test_worker_warmup_live_emit_expiry_flush_and_eof() -> None:
    warmup_calls = {"det": 0, "ocr": 0}
    events_log: list[tuple[int, str, bool]] = []
    anchor = datetime(2026, 9, 29, 9, 5, 0)

    class SlowDet:
        name = "stub_det"
        runtime = "stub"
        license = "MIT"

        def load(self):
            return BackendStatus("stub_det", "detector", "available", "cpu", "stub", "MIT")

        def warmup(self, shape=(720, 1280, 3), iterations=2):
            warmup_calls["det"] += 1
            return 1.0

        def detect(self, frame_bgr):
            # Rider disappears after frame 4 to trigger expiry flush.
            marker = int(frame_bgr[0, 0, 0])
            if marker >= 5:
                return []
            rider = BBox(100, 100, 220, 420)
            bib = BBox(130, 200, 190, 260)
            return [Detection(bbox=bib, confidence=0.95, class_id=0, class_name="person", rider_bbox=rider, bib_localized=True)]

    class StubOCR:
        name = "stub_ocr"
        runtime = "stub"
        license = "MIT"

        def load(self):
            return BackendStatus("stub_ocr", "ocr", "available", "cpu", "stub", "MIT")

        def warmup(self, shape=(64, 128, 3), iterations=2):
            warmup_calls["ocr"] += 1
            return 1.0

        def read(self, crop_bgr):
            return OCRResult(text="108", raw_text="108", confidence=0.96, latency_ms=0.1)

    class ListSource:
        def __init__(self, q: BoundedDropOldestQueue):
            self._q = q
            self.anchor_wall_dt = anchor
            self.is_connected = True
            self.last_error = ""

        def start(self):
            def _push():
                for i in range(12):
                    fr = np.full((480, 640, 3), 240, dtype=np.uint8)
                    fr[0, 0, 0] = i
                    # Add dark bar so Laplacian sharpness passes gate
                    fr[210:250, 140:180] = 10
                    self._q.put_drop_oldest(FrameEnvelope(fr, i, i / 10.0, anchor + timedelta(seconds=i / 10.0)))
                    pytime.sleep(0.01)
                self._q.mark_eof()

            threading.Thread(target=_push, daemon=True).start()

        def stop(self):
            self.is_connected = False

        def playback_snapshot(self):
            return {"source_type": "video", "source_label": "stub"}

    cfg = VisionWorkerConfig(session_id="s_test", source_type="video", track_buffer=2, queue_maxsize=16)
    worker_holder: dict[str, VisionWorker] = {}

    def on_ev(session_id, ev: BibReadEvent, top_crops, *, is_final, anchor_wall_dt):
        events_log.append((ev.track_id, ev.status, is_final))

    worker = VisionWorker(cfg, on_track_event=on_ev, detector=SlowDet(), ocr_backend=StubOCR())
    worker._injected_source = ListSource(worker.frame_queue)
    worker_holder["w"] = worker
    worker.start()

    deadline = pytime.monotonic() + 5.0
    while worker.state not in {"completed", "error", "unavailable"} and pytime.monotonic() < deadline:
        pytime.sleep(0.05)

    assert worker.state == "completed", worker.snapshot()
    assert warmup_calls == {"det": 1, "ocr": 1}
    assert any(is_final for _tid, _st, is_final in events_log)
    assert any(st == "confirmed" for _tid, st, _fin in events_log)


def test_worker_unavailable_status_when_backend_missing() -> None:
    class UnavailableDet:
        def load(self):
            return BackendStatus("missing", "detector", "unavailable", "cpu", "none", "none", reason="Package missing")

    cfg = VisionWorkerConfig(source_type="camera_ws")
    worker = VisionWorker(cfg, detector=UnavailableDet())
    worker.start()
    deadline = pytime.monotonic() + 3.0
    while worker.state == "starting" and pytime.monotonic() < deadline:
        pytime.sleep(0.02)
    snap = worker.snapshot()
    assert snap["state"] == "unavailable"
    assert "Package missing" in snap["last_error"]


# --------------------------------------------------------------------------------------
# 2. Android S24 WebSocket CL protocol
# --------------------------------------------------------------------------------------


def test_android_camera_cl_protocol_parser() -> None:
    assert decode_rotation_byte(0) == 0
    assert decode_rotation_byte(90) == 90
    assert decode_rotation_byte(180) == 180
    assert decode_rotation_byte(14) == 270
    assert decode_rotation_byte(45) is None

    rot, jpeg, err = parse_android_camera_packet(b"CL\x0e\xff\xd8\xff\xd9")
    assert rot == 270 and jpeg == b"\xff\xd8\xff\xd9" and err is None
    assert parse_android_camera_packet(b"XX\x00\x01")[2] == "signature_CL_absente"
    assert parse_android_camera_packet("text")[2] == "message_non_binaire"


# --------------------------------------------------------------------------------------
# 3. Commissaire Review Engine: modes, gates, badges, locked time, precedence & undo
# --------------------------------------------------------------------------------------


def test_hybrid_auto_gate_all_reason_badges_and_idempotency(isolated_race_db) -> None:
    _tmp, _db, crops_root = isolated_race_db
    engine = CommissaireReviewEngine(crops_root=crops_root)
    engine.update_settings({
        "confirmation_mode": "hybrid_auto",
        "auto_min_votes": 3,
        "auto_min_confidence": 0.80,
        "auto_min_agreement": 0.80,
        "require_start_list_for_auto": True,
        "duplicate_bib_cooldown_s": 30.0,
        "finish_line_y": 0.60,
    })
    anchor = datetime(2026, 9, 29, 9, 10, 0)

    # 1. Valid confirmed rider passes all gates -> auto_accepted + official Arrivee
    res_ok = engine.handle_track_event("sess1", _make_event(1, "108", crossing_ts_s=2.5), _fake_crops(3), is_final=False, anchor_wall_dt=anchor)
    assert res_ok["decision"] == "auto_accepted"
    assert res_ok["arrivee_id"] is not None
    assert res_ok["timestamp_locked_by_crossing"] is True
    assert res_ok["crops_count"] == 3

    # Re-emitting same (session_id, track_id) is strictly idempotent (no duplicate Arrivee).
    engine.handle_track_event("sess1", _make_event(1, "108", crossing_ts_s=5.0), _fake_crops(4), is_final=True, anchor_wall_dt=anchor)
    s = database.Session()
    try:
        assert s.query(Arrivee).count() == 1
        rider = s.query(Coureur).filter_by(dossard=108).first()
        assert rider is not None and rider.statut == STATUT_ARRIVE
    finally:
        s.close()

    # 2. Duplicate bib inside cooldown -> pending_review with DUPLICATE_COOLDOWN + ALREADY_FINISHED
    res_dup = engine.handle_track_event("sess1", _make_event(2, "108", crossing_ts_s=6.0), _fake_crops(1), is_final=True, anchor_wall_dt=anchor)
    assert res_dup["decision"] == "pending_review"
    assert "DUPLICATE_COOLDOWN" in res_dup["reason_badges"]
    assert "ALREADY_FINISHED" in res_dup["reason_badges"]

    # 3. Unlisted bib -> pending_review with UNLISTED_BIB (never silently dropped)
    res_unlisted = engine.handle_track_event("sess1", _make_event(3, "999", in_start_list=False, crossing_ts_s=7.0), _fake_crops(1), is_final=True, anchor_wall_dt=anchor)
    assert res_unlisted["decision"] == "pending_review"
    assert "UNLISTED_BIB" in res_unlisted["reason_badges"]

    # 4. Low confidence, low agreement, few votes, no crossing
    res_weak = engine.handle_track_event(
        "sess1",
        _make_event(4, "75", status="tentative", votes=1, confidence=0.50, agreement=0.50, crossing_ts_s=None),
        _fake_crops(1),
        is_final=True,
        anchor_wall_dt=anchor,
    )
    assert res_weak["decision"] == "pending_review"
    for expected in ("FEW_VOTES", "LOW_CONFIDENCE", "LOW_AGREEMENT", "NO_LINE_CROSSING"):
        assert expected in res_weak["reason_badges"]

    # 5. Unresolved bib
    res_unres = engine.handle_track_event("sess1", _make_event(5, None, status="unresolved", votes=0, confidence=0.0, agreement=0.0), [], is_final=True, anchor_wall_dt=anchor)
    assert res_unres["decision"] == "pending_review"
    assert "UNRESOLVED_BIB" in res_unres["reason_badges"]

    # 6. Registered but not ready rider (missing start time)
    res_not_ready = engine.handle_track_event("sess1", _make_event(6, "55", crossing_ts_s=9.0), [], is_final=True, anchor_wall_dt=anchor)
    assert res_not_ready["decision"] == "pending_review"
    assert "RIDER_NOT_READY" in res_not_ready["reason_badges"]

    # 7. Undo reverts auto_accepted passage back to pending_review & restores rider to STATUT_PRET
    undone = engine.revert_detection(res_ok["id"])
    assert undone["decision"] == "pending_review"
    assert undone["arrivee_id"] is None
    s = database.Session()
    try:
        assert s.query(Arrivee).count() == 0
        rider = s.query(Coureur).filter_by(dossard=108).first()
        assert rider is not None and rider.statut == STATUT_PRET and rider.temps_centisecondes is None
    finally:
        s.close()


def test_human_precedence_and_locked_crossing_timestamp(isolated_race_db) -> None:
    _tmp, _db, crops_root = isolated_race_db
    engine = CommissaireReviewEngine(crops_root=crops_root)
    engine.update_settings({"confirmation_mode": "manual_only"})
    anchor = datetime(2026, 9, 29, 9, 10, 0)

    pending = engine.handle_track_event("s2", _make_event(10, "109", crossing_ts_s=3.25), _fake_crops(2), is_final=False, anchor_wall_dt=anchor)
    assert pending["decision"] == "pending_review"
    assert "MANUAL_MODE" in pending["reason_badges"]
    locked_iso = pending["locked_timestamp_iso"]

    # Operator overrides 109 -> 108 and confirms
    corrected = engine.override_detection(pending["id"], "108")
    assert corrected["decision"] == "corrected"
    assert corrected["final_bib"] == "108"
    assert corrected["locked_timestamp_iso"] == locked_iso

    # Subsequent frame updates MUST NOT overwrite operator decision or locked timestamp
    after = engine.handle_track_event("s2", _make_event(10, "75", crossing_ts_s=9.99), _fake_crops(2), is_final=True, anchor_wall_dt=anchor)
    assert after["decision"] == "corrected"
    assert after["final_bib"] == "108"
    assert after["locked_timestamp_iso"] == locked_iso


def test_candidate_chips_edit_distance_1() -> None:
    assert levenshtein_distance("108", "109") == 1
    assert levenshtein_distance("42", "42") == 0
    roster = {
        "108": {"nom": "ALPHA", "prenom": "Alice", "categorie": "Femme", "statut": STATUT_PRET, "has_start_time": True, "has_arrival": False},
        "109": {"nom": "DELTA", "prenom": "Dan", "categorie": "Open", "statut": STATUT_PRET, "has_start_time": True, "has_arrival": False},
    }
    chips = build_candidate_chips("103", [("103", 0.7)], roster)
    bibs = [c["bib"] for c in chips]
    assert bibs[0] == "103"
    assert "108" in bibs and "109" in bibs


def test_http_endpoints_review_crops_undo_and_port_isolation(isolated_race_db) -> None:
    _tmp, _db, _crops = isolated_race_db
    flask_app = chronolive_app.create_app(disabled_modules=(), state_file=None)
    client = flask_app.test_client()
    priv = f"http://127.0.0.1:{PORT_PRIVE}"
    pub = f"http://127.0.0.1:{PORT_PUBLIC}"

    # Dual-port isolation: ALL /detection endpoints must return 403 on PORT_PUBLIC
    for path in (
        "/detection",
        "/detection/data",
        "/detection/events",
        "/detection/stream/annotated",
        "/detection/crops/s1/1/0.jpg",
    ):
        assert client.get(path, base_url=pub).status_code == 403
    for path in (
        "/detection/settings",
        "/detection/worker/start",
        "/detection/review/undo",
        "/detection/review/1/accept",
    ):
        assert client.post(path, json={}, base_url=pub).status_code == 403

    # Switch to manual_only via HTTP settings (live, no restart)
    resp = client.post("/detection/settings", json={"confirmation_mode": "manual_only"}, base_url=priv)
    assert resp.status_code == 200 and resp.get_json()["auto_timing_active"] is False

    # Inject a track event with crops
    ev = _make_event(42, "75", crossing_ts_s=12.0)
    det = detection_live._service.review.handle_track_event(
        "http_s1", ev, _fake_crops(3), is_final=True, anchor_wall_dt=datetime(2026, 9, 29, 9, 10, 0)
    )
    crop_url = det["crop_urls"][0]
    crop_resp = client.get(crop_url, base_url=priv)
    assert crop_resp.status_code == 200 and crop_resp.mimetype == "image/jpeg"
    assert len(crop_resp.data) > 100

    # Ranking updated event emitted on confirm and undo
    bus = flask_app.extensions["chronolive_events"]
    ranking_hits = []
    bus.subscribe("ranking_updated", lambda **_kw: ranking_hits.append(1))

    acc = client.post(f"/detection/review/{det['id']}/accept", json={}, base_url=priv)
    assert acc.status_code == 200 and acc.get_json()["detection"]["decision"] == "confirmed"
    assert len(ranking_hits) == 1

    # Ctrl+Z undo reverts passage & emits ranking_updated
    undo = client.post("/detection/review/undo", json={}, base_url=priv)
    assert undo.status_code == 200 and undo.get_json()["detection"]["decision"] == "pending_review"
    assert len(ranking_hits) == 2

    # Pending arrival fallback works for unlisted/unready riders
    unlisted = detection_live._service.review.handle_track_event(
        "http_s1", _make_event(43, "999", in_start_list=False), [], is_final=True, anchor_wall_dt=datetime(2026, 9, 29, 9, 11, 0)
    )
    pa = client.post(f"/detection/review/{unlisted['id']}/pending_arrival", json={}, base_url=priv)
    assert pa.status_code == 200 and pa.get_json()["detection"]["arrivee_id"] is not None

    # Dismiss works and undo reverts it
    third = detection_live._service.review.handle_track_event(
        "http_s1", _make_event(44, None, status="unresolved", votes=0, confidence=0.0, agreement=0.0), [], is_final=True
    )
    dis = client.post(f"/detection/review/{third['id']}/dismiss", json={}, base_url=priv)
    assert dis.status_code == 200 and dis.get_json()["detection"]["decision"] == "dismissed"
    undo2 = client.post("/detection/review/undo", json={}, base_url=priv)
    assert undo2.status_code == 200 and undo2.get_json()["detection"]["decision"] == "pending_review"


def test_vision_settings_auto_migrates_legacy_db_missing_column(tmp_path: Path) -> None:
    prev_engine = database.engine
    prev_init = database.base_initialisee
    prev_bind = database.Session.kw.get("bind")

    db_path = tmp_path / "legacy_race.db"
    eng = create_engine(database.construire_url_sqlite(db_path), connect_args={"check_same_thread": False})
    with eng.begin() as conn:
        conn.exec_driver_sql(
            """
            CREATE TABLE vision_settings (
                id INTEGER PRIMARY KEY,
                detector_backend VARCHAR NOT NULL,
                ocr_backend VARCHAR NOT NULL,
                bib_side VARCHAR NOT NULL,
                finish_line_y FLOAT,
                confirmation_mode VARCHAR NOT NULL,
                auto_min_votes INTEGER NOT NULL,
                auto_min_confidence FLOAT NOT NULL,
                auto_min_agreement FLOAT NOT NULL,
                require_start_list_for_auto BOOLEAN NOT NULL,
                duplicate_bib_cooldown_s FLOAT NOT NULL,
                roi_zone_json TEXT,
                updated_at DATETIME NOT NULL
            )
            """
        )
        conn.exec_driver_sql(
            """
            INSERT INTO vision_settings VALUES (
                1, 'yolo26n_openvino', 'rapidocr_openvino', 'auto', NULL,
                'hybrid_auto', 3, 0.8, 0.8, 1, 30.0, NULL, '2026-12-20 10:00:00'
            )
            """
        )
    eng.dispose()

    database.initialiser_base(db_path)
    try:
        engine = CommissaireReviewEngine(crops_root=tmp_path / "crops")
        settings = engine.get_settings()
        assert settings["enable_text_det_fallback"] is True
        assert settings["detector_device"] == "auto"
        assert settings["ocr_device"] == "auto"
        updated = engine.update_settings({"enable_text_det_fallback": False, "detector_device": "gpu", "ocr_device": "cpu"})
        assert updated["enable_text_det_fallback"] is False
        assert updated["detector_device"] == "gpu"
        assert updated["ocr_device"] == "cpu"
    finally:
        if database.engine is not None and database.engine is not prev_engine:
            database.engine.dispose()
        database.engine = prev_engine
        database.base_initialisee = prev_init
        database.Session.configure(bind=prev_bind)


def test_worker_universal_debug_pause_on_live_source() -> None:
    anchor = datetime(2026, 9, 29, 9, 5, 0)
    counter = {"frames": 0}

    class StubDet:
        name = "stub_det"
        runtime = "stub"
        license = "MIT"

        def load(self):
            return BackendStatus("stub_det", "detector", "available", "cpu", "stub", "MIT")

        def warmup(self, shape=(720, 1280, 3), iterations=2):
            return 1.0

        def detect(self, frame_bgr):
            return [
                Detection(
                    bbox=BBox(130, 180, 190, 240),
                    confidence=0.95,
                    class_id=0,
                    class_name="person",
                    rider_bbox=BBox(100, 100, 220, 420),
                    bib_localized=True,
                    bib_loc_source="cv",
                    search_bbox=BBox(105, 125, 215, 298),
                )
            ]

    class StubOCR:
        name = "stub_ocr"
        runtime = "stub"
        license = "MIT"

        def load(self):
            return BackendStatus("stub_ocr", "ocr", "available", "cpu", "stub", "MIT")

        def warmup(self, shape=(64, 128, 3), iterations=2):
            return 1.0

        def read(self, crop_bgr):
            return OCRResult(text="42", raw_text="42", confidence=0.95, latency_ms=0.1)

    class LiveSource:
        def __init__(self, q: BoundedDropOldestQueue):
            self._q = q
            self._stop = threading.Event()
            self.is_connected = True
            self.last_error = ""

        def start(self):
            def _push():
                while not self._stop.is_set():
                    i = counter["frames"]
                    counter["frames"] += 1
                    fr = np.full((480, 640, 3), 235, dtype=np.uint8)
                    fr[190:230, 140:180] = 15
                    self._q.put_drop_oldest(FrameEnvelope(fr, i, i / 10.0, anchor + timedelta(seconds=i / 10.0)))
                    pytime.sleep(0.02)

            threading.Thread(target=_push, daemon=True).start()

        def stop(self):
            self._stop.set()
            self.is_connected = False

        def playback_snapshot(self):
            return {"source_type": "camera_ws", "source_label": "ws-live"}

    cfg = VisionWorkerConfig(
        session_id="s_pause_live",
        source_type="camera_ws",
        enable_text_det_fallback=False,
    )
    worker = VisionWorker(cfg, detector=StubDet(), ocr_backend=StubOCR())
    worker._injected_source = LiveSource(worker.frame_queue)
    worker.start()

    try:
        deadline = pytime.monotonic() + 3.0
        while worker.snapshot()["frames_processed"] < 2 and pytime.monotonic() < deadline:
            pytime.sleep(0.02)
        assert worker.snapshot()["frames_processed"] >= 2

        # Pause works on a non-video live source!
        res_p = worker.control_playback("toggle_pause")
        assert res_p["ok"] is True and res_p["stream_paused"] is True
        # Wait briefly for any single in-flight frame to finish, then confirm stream stays frozen.
        pytime.sleep(0.08)
        snap_p1 = worker.snapshot()
        assert snap_p1["stream_paused"] is True
        processed_at_pause = snap_p1["frames_processed"]
        seq_at_pause = worker._latest_frame_seq

        pytime.sleep(0.20)
        assert worker.snapshot()["frames_processed"] == processed_at_pause

        # Toggling show_bib_roi while paused immediately re-renders the frozen annotated frame.
        worker.update_live_config(show_bib_roi=True)
        assert worker._latest_frame_seq > seq_at_pause

        # Resume continues processing live frames.
        res_r = worker.control_playback("toggle_pause")
        assert res_r["ok"] is True and res_r["stream_paused"] is False
        deadline2 = pytime.monotonic() + 2.0
        while worker.snapshot()["frames_processed"] <= processed_at_pause and pytime.monotonic() < deadline2:
            pytime.sleep(0.02)
        assert worker.snapshot()["frames_processed"] > processed_at_pause
        assert worker.snapshot()["bib_loc_stats"]["cv"] >= 1
    finally:
        worker.stop()


def test_settings_enable_text_det_fallback_http(isolated_race_db) -> None:
    _tmp, _db, _crops = isolated_race_db
    flask_app = chronolive_app.create_app(disabled_modules=(), state_file=None)
    client = flask_app.test_client()
    priv = f"http://127.0.0.1:{PORT_PRIVE}"

    resp = client.post("/detection/settings", json={"enable_text_det_fallback": False}, base_url=priv)
    assert resp.status_code == 200
    assert resp.get_json()["settings"]["enable_text_det_fallback"] is False

    data = client.get("/detection/data", base_url=priv).get_json()
    assert data["settings"]["enable_text_det_fallback"] is False
    assert "stream_paused" in data["worker"]
    assert "bib_loc_stats" in data["worker"]

    # Device setting roundtrip (legacy shorthand + independent detector_device / ocr_device)
    r_gpu = client.post("/detection/settings", json={"device": "gpu"}, base_url=priv)
    assert r_gpu.status_code == 200
    s_gpu = r_gpu.get_json()["settings"]
    assert s_gpu["device"] == "gpu" and s_gpu["detector_device"] == "gpu" and s_gpu["ocr_device"] == "gpu"

    r_split = client.post(
        "/detection/settings",
        json={"detector_device": "gpu", "ocr_device": "cpu"},
        base_url=priv,
    )
    assert r_split.status_code == 200
    s_split = r_split.get_json()["settings"]
    assert s_split["detector_device"] == "gpu" and s_split["ocr_device"] == "cpu"

    r_cuda = client.post("/detection/settings", json={"ocr_device": "cuda"}, base_url=priv)
    assert r_cuda.status_code == 200 and r_cuda.get_json()["settings"]["ocr_device"] == "gpu"

    r_bad = client.post("/detection/settings", json={"detector_device": "tpu"}, base_url=priv)
    assert r_bad.status_code == 400

    d2 = client.get("/detection/data", base_url=priv).get_json()
    assert d2["settings"]["detector_device"] == "gpu"
    assert d2["settings"]["ocr_device"] == "gpu"
    assert "active_detector_device" in d2["worker"] and "active_ocr_device" in d2["worker"]
    assert len(d2["vision_env"]["compute_devices"]) == 3


def test_worker_config_splits_detector_and_ocr_device() -> None:
    cfg = VisionWorkerConfig(detector_device="gpu", ocr_device="cpu")
    assert cfg.detector_device == "gpu"
    assert cfg.ocr_device == "cpu"

    cfg_legacy = VisionWorkerConfig(device="gpu")
    assert cfg_legacy.detector_device == "gpu"
    assert cfg_legacy.ocr_device == "gpu"
