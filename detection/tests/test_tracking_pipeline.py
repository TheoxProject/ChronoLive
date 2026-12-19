import json
import socket
import time
import urllib.request
from types import SimpleNamespace

import cv2
import numpy as np

from apercu_pc import LatestDisplaySlot
from async_ocr import AsyncBibOCRWorker, BibOCRJob
from buffer_frames import FrameBuffer, FramePacket
from detection_coureur import BibTrackHistory, DetectionApplication
from ocr_engine import _normalize_rapidocr_output, create_ocr_engine
from traitement_images import (
    BibObservation,
    associate_riders_and_bicycles,
    compute_sharpness_score,
    locate_bib_plate,
    read_bib_from_crop,
)
from video_source import ReplayVideoSource


class Tensor:
    def __init__(self, values):
        self.values = np.asarray(values)

    def cpu(self):
        return self

    def numpy(self):
        return self.values


class MultiClassFakeBoxes:
    def __init__(self, xyxy, conf, track_ids, cls_ids):
        self.xyxy = Tensor(xyxy)
        self.conf = Tensor(conf)
        self.id = Tensor(track_ids)
        self.cls = Tensor(cls_ids)

    def __len__(self):
        return len(self.xyxy.values)


class SequenceFakeModel:
    def __init__(self, frames_boxes):
        self.frames_boxes = list(frames_boxes)
        self.calls = 0

    def track(self, image, **kwargs):
        idx = min(self.calls, len(self.frames_boxes) - 1)
        self.calls += 1
        return [SimpleNamespace(boxes=self.frames_boxes[idx])]


class StubOCR:
    engine_name = "stubocr"

    def __init__(self, number="247", confidence=0.91):
        self.number = number
        self.confidence = confidence
        self.calls = 0

    def readtext(self, image, **kwargs):
        self.calls += 1
        return [
            ([[10, 10], [120, 10], [120, 48], [10, 48]], self.number, self.confidence)
        ]


def _make_packet(seq: int, image: np.ndarray) -> FramePacket:
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok
    return FramePacket(
        sequence_id=seq,
        received_monotonic_ns=1_000_000_000 + seq * 20_000_000,
        received_wall_time_ns=1_800_000_000_000_000_000 + seq * 20_000_000,
        rotation_degrees=0,
        jpeg_bytes=encoded.tobytes(),
    )


def test_associate_riders_and_bicycles_and_latch_across_frames():
    # Frame 1: Track 7 has a bicycle overlapping/below; Track 8 is a pedestrian without bike.
    frame1 = MultiClassFakeBoxes(
        xyxy=[
            [100, 40, 220, 240],   # Track 7 (rider)
            [115, 150, 210, 290],  # Bicycle near Track 7
            [350, 50, 430, 250],   # Track 8 (bystander)
        ],
        conf=[0.94, 0.89, 0.91],
        track_ids=[7, 99, 8],
        cls_ids=[0, 1, 0],
    )
    # Frame 2: Bicycle temporarily occluded, Track 7 remains latched as cyclist.
    frame2 = MultiClassFakeBoxes(
        xyxy=[
            [104, 42, 224, 242],
            [352, 52, 432, 252],
        ],
        conf=[0.93, 0.90],
        track_ids=[7, 8],
        cls_ids=[0, 0],
    )

    slot = LatestDisplaySlot()
    app = DetectionApplication(slot, enable_bridge=False, use_async_ocr=False)
    app._model = SequenceFakeModel([frame1, frame2])
    app._ocr_reader = StubOCR("142", 0.93)

    img = np.full((360, 640, 3), 60, dtype=np.uint8)
    _, _, dets1 = app._analyze_packet(_make_packet(1, img), mode="BURST")
    assert len(dets1) == 1
    assert dets1[0]["track_id"] == 7
    assert dets1[0]["is_rider"] is True

    _, _, dets2 = app._analyze_packet(_make_packet(2, img), mode="BURST")
    assert len(dets2) == 1
    assert dets2[0]["track_id"] == 7
    assert dets2[0]["is_rider"] is True

    # Switching live to all_persons includes bystander Track 8.
    app.update_runtime_config({"filter_mode": "all_persons"})
    _, _, dets3 = app._analyze_packet(_make_packet(3, img), mode="BURST")
    assert {d["track_id"] for d in dets3} == {7, 8}


def test_roi_zone_filters_out_detections_outside_corridor():
    boxes = MultiClassFakeBoxes(
        xyxy=[
            [40, 40, 120, 220],    # center x=80/640 = 0.125 (outside ROI)
            [280, 60, 380, 260],   # center x=330/640 = 0.515 (inside ROI)
        ],
        conf=[0.92, 0.94],
        track_ids=[1, 2],
        cls_ids=[0, 0],
    )
    app = DetectionApplication(
        LatestDisplaySlot(),
        enable_bridge=False,
        filter_mode="all_persons",
        use_async_ocr=False,
    )
    app._model = SequenceFakeModel([boxes])
    app._ocr_reader = StubOCR("55", 0.90)
    app.update_runtime_config({"roi_zone": [0.35, 0.10, 0.75, 0.95]})

    img = np.full((360, 640, 3), 75, dtype=np.uint8)
    _, _, dets = app._analyze_packet(_make_packet(1, img), mode="SURVEILLANCE")
    assert [d["track_id"] for d in dets] == [2]


def test_back_bib_plate_localization_and_sharpness_scoring():
    # Dark jersey background with bright white rectangular back bib.
    roi = np.full((180, 160, 3), (35, 25, 20), dtype=np.uint8)
    cv2.rectangle(roi, (40, 55), (120, 125), (240, 240, 240), -1)
    cv2.putText(roi, "42", (52, 105), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (15, 15, 15), 3)

    plate, box = locate_bib_plate(roi)
    assert plate is not None
    assert box is not None
    assert 30 <= box[0] <= 45 and 115 <= box[2] <= 135

    blurred = cv2.GaussianBlur(roi, (15, 15), 0)
    assert compute_sharpness_score(roi) > compute_sharpness_score(blurred)


def test_soft_roster_bonus_breaks_ties_without_blocking_unregistered_bibs():
    history = BibTrackHistory(track_id=11)
    # 1 reading for "108" (in roster) vs 1 reading for "103" (not in roster): tie broken toward "108".
    history.add("103", 0.85, 1, roster_bibs={"108"})
    num, stable, _ = history.add("108", 0.82, 2, roster_bibs={"108"})
    assert num == "108"
    assert stable is False

    # Unregistered bib "999" still stabilizes when consistently repeated.
    unregistered = BibTrackHistory(track_id=12)
    for idx in range(3):
        num, stable, _ = unregistered.add("999", 0.91, idx + 1, roster_bibs={"108"})
    assert num == "999"
    assert stable is True


def test_async_bib_ocr_worker_coalesces_and_delivers_results():
    delivered = []
    reader = StubOCR("314", 0.94)
    worker = AsyncBibOCRWorker(
        reader,
        lambda job, obs, ms: delivered.append((job.track_id, obs.number, ms)),
        engine_name="stub",
    )
    worker.start()
    try:
        crop = np.full((120, 120, 3), 120, dtype=np.uint8)
        for seq in range(5):
            worker.submit(
                BibOCRJob(
                    track_id=4,
                    sequence_id=seq,
                    timestamp_ns=1000 + seq,
                    crop_bgr=crop,
                    sharpness=40.0 + seq,
                    bbox_area=12000.0,
                    quality_score=40.0 + seq,
                )
            )
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and not delivered:
            time.sleep(0.02)
        assert delivered
        assert delivered[0][0] == 4
        assert delivered[0][1] == "314"
        snap = worker.snapshot()
        assert snap["ocr_jobs_submitted"] == 5
        assert snap["ocr_jobs_completed"] >= 1
    finally:
        worker.stop()


def test_web_bridge_serves_state_config_crop_and_mjpeg(tmp_path):
    # Find free localhost port.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    # Create a tiny synthetic AVI video so ReplayVideoSource drives the full pipeline.
    video_path = tmp_path / "test_riders.avi"
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        15.0,
        (320, 240),
    )
    assert writer.isOpened()
    frame = np.full((240, 320, 3), 45, dtype=np.uint8)
    cv2.rectangle(frame, (110, 60), (210, 160), (235, 235, 235), -1)
    for _ in range(8):
        writer.write(frame)
    writer.release()

    boxes = MultiClassFakeBoxes(
        xyxy=[[80, 20, 240, 220], [90, 120, 230, 235]],
        conf=[0.95, 0.90],
        track_ids=[5, 50],
        cls_ids=[0, 1],
    )
    slot = LatestDisplaySlot()
    app = DetectionApplication(
        slot,
        source=str(video_path),
        bridge_host="127.0.0.1",
        bridge_port=port,
        enable_bridge=True,
    )
    app._model = SequenceFakeModel([boxes])
    app._ocr_reader = StubOCR("77", 0.95)
    app._ocr_engine_name = "stubocr"
    app.start()

    try:
        deadline = time.monotonic() + 5.0
        state = {}
        while time.monotonic() < deadline:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state", timeout=1.0) as resp:
                state = json.loads(resp.read().decode("utf-8"))
            if state.get("recent_tracks") and state["recent_tracks"][0].get("bib_number") == "77":
                break
            time.sleep(0.05)

        assert state.get("online") is True
        assert state["recent_tracks"][0]["bib_number"] == "77"

        # Verify crop JPEG endpoint.
        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/api/tracks/5/crop.jpg", timeout=1.0
        ) as resp:
            crop_bytes = resp.read()
        assert crop_bytes.startswith(b"\xff\xd8")

        # Verify MJPEG stream delivers at least one multipart frame.
        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}/stream/annotated.mjpg", timeout=2.0
        ) as resp:
            chunk = resp.read(1024)
        assert b"--frame" in chunk
        assert b"Content-Type: image/jpeg" in chunk

        # Verify live config update & playback pause.
        cfg_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/config",
            data=json.dumps({"filter_mode": "all_persons", "show_bib_roi": True}).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(cfg_req, timeout=1.0) as resp:
            cfg_res = json.loads(resp.read().decode("utf-8"))
        assert cfg_res["ok"] is True
        assert cfg_res["config"]["filter_mode"] == "all_persons"
        assert cfg_res["config"]["show_bib_roi"] is True

        pb_req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/playback",
            data=json.dumps({"action": "pause"}).encode("utf-8"),
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(pb_req, timeout=1.0) as resp:
            pb_res = json.loads(resp.read().decode("utf-8"))
        assert pb_res["ok"] is True
        assert pb_res["playback"]["paused"] is True
    finally:
        app.stop()


def test_associate_riders_without_bicycles_marks_all_false():
    persons = [{"bbox": [10, 10, 100, 200]}]
    associate_riders_and_bicycles(persons, [])
    assert persons[0]["bike_matched"] is False


def test_create_ocr_engine_rejects_invalid_preference():
    try:
        create_ocr_engine(preference="unknown_engine")
        assert False, "Expected ValueError"
    except ValueError:
        pass


def test_normalize_rapidocr_output_supports_modern_and_legacy_shapes():
    box = [[0, 0], [40, 0], [40, 20], [0, 20]]
    modern = SimpleNamespace(
        boxes=np.asarray([box, box]),
        txts=("142", "99"),
        scores=(0.95, 0.82),
    )
    normalized = _normalize_rapidocr_output(modern)
    assert len(normalized) == 2
    assert np.array_equal(normalized[0][0], box)
    assert normalized[0][1:] == ("142", 0.95)
    assert np.array_equal(normalized[1][0], box)
    assert normalized[1][1:] == ("99", 0.82)

    empty_modern = SimpleNamespace(boxes=None, txts=None, scores=None)
    assert _normalize_rapidocr_output(empty_modern) == []

    legacy = ([[box, "42", 0.91]], [0.01])
    assert _normalize_rapidocr_output(legacy) == [(box, "42", 0.91)]
    assert _normalize_rapidocr_output((None, None)) == []


class RecOnlyFastOCR:
    engine_name = "rapidocr (openvino)"
    expects_bgr = True
    supports_rec_only = True

    def __init__(self, rec_results=(), det_results=()):
        self.rec_results = list(rec_results)
        self.det_results = list(det_results)
        self.rec_calls = 0
        self.det_calls = 0

    def read_rec_only(self, image_bgr):
        self.rec_calls += 1
        return list(self.rec_results)

    def readtext(self, image, **kwargs):
        self.det_calls += 1
        return list(self.det_results)


def _make_back_bib_crop(number: str = "247") -> np.ndarray:
    roi = np.full((220, 190, 3), (40, 30, 20), dtype=np.uint8)
    cv2.rectangle(roi, (45, 75), (145, 145), (242, 242, 242), -1)
    cv2.putText(roi, number, (52, 125), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (15, 15, 15), 3)
    return roi


def test_read_bib_from_crop_uses_rec_only_fast_path():
    roi = _make_back_bib_crop("247")
    reader = RecOnlyFastOCR(rec_results=[(None, "247", 0.99)])
    obs = read_bib_from_crop(roi, reader)
    assert obs.number == "247"
    assert obs.fast_path is True
    assert reader.rec_calls == 1
    assert reader.det_calls == 0


def test_read_bib_from_crop_runs_single_det_fallback_without_third_pass():
    roi = _make_back_bib_crop("247")
    reader = RecOnlyFastOCR(rec_results=[], det_results=[])
    obs = read_bib_from_crop(roi, reader)
    assert obs.number is None
    assert obs.fast_path is False
    assert reader.rec_calls == 1
    assert reader.det_calls == 1


def test_roster_single_read_fast_lock_and_non_roster_two_vote_lock():
    roster_track = BibTrackHistory(track_id=21)
    num, stable, _ = roster_track.add("108", 0.94, 1, roster_bibs={"108"})
    assert num == "108"
    assert stable is True
    assert roster_track.is_locked_for_ocr() is True

    non_roster_track = BibTrackHistory(track_id=22)
    num1, stable1, _ = non_roster_track.add("999", 0.94, 1, roster_bibs={"108"})
    assert num1 == "999"
    assert stable1 is False
    assert non_roster_track.is_locked_for_ocr() is False
    num2, stable2, _ = non_roster_track.add("999", 0.94, 2, roster_bibs={"108"})
    assert num2 == "999"
    assert stable2 is True
    assert non_roster_track.is_locked_for_ocr() is True


def test_detection_application_stops_ocr_after_track_is_locked():
    boxes = MultiClassFakeBoxes(
        xyxy=[[40, 20, 180, 220], [50, 120, 170, 235]],
        conf=[0.95, 0.90],
        track_ids=[14, 140],
        cls_ids=[0, 1],
    )
    app = DetectionApplication(
        LatestDisplaySlot(),
        enable_bridge=False,
        use_async_ocr=False,
    )
    app._model = SequenceFakeModel([boxes])
    app._ocr_reader = StubOCR("108", 0.96)
    app.update_runtime_config({"roster_bibs": ["108"]})

    img = np.full((240, 240, 3), 75, dtype=np.uint8)
    for seq in range(1, 10):
        app._analyze_packet(_make_packet(seq, img), mode="BURST")

    # Roster match at 0.96 locks on the very first read; frames 2..9 skip OCR.
    assert app._ocr_reader.calls == 1
    assert app._bib_history[14].stable_number == "108"
    assert app._bib_history[14].is_locked_for_ocr() is True


def test_async_ocr_prioritizes_unconfirmed_tracks_before_confirmed_tracks():
    order = []

    class RecordingOCR:
        engine_name = "rec"

        def readtext(self, image, **kwargs):
            val = int(image[0, 0, 0])
            order.append(val)
            return [([[0, 0], [40, 0], [40, 20], [0, 20]], str(val), 0.95)]

    worker = AsyncBibOCRWorker(
        RecordingOCR(),
        lambda job, obs, ms: None,
        engine_name="rec",
        num_workers=1,
    )
    # Enqueue directly before starting the worker thread so selection order is deterministic.
    confirmed_crop = np.full((80, 80, 3), 11, dtype=np.uint8)
    unread_crop = np.full((80, 80, 3), 22, dtype=np.uint8)
    worker.submit(
        BibOCRJob(
            track_id=1,
            sequence_id=1,
            timestamp_ns=1000,
            crop_bgr=confirmed_crop,
            sharpness=200.0,
            bbox_area=50000.0,
            quality_score=999.0,
            needs_confirmation=False,
        )
    )
    worker.submit(
        BibOCRJob(
            track_id=2,
            sequence_id=2,
            timestamp_ns=2000,
            crop_bgr=unread_crop,
            sharpness=40.0,
            bbox_area=10000.0,
            quality_score=50.0,
            needs_confirmation=True,
        )
    )
    worker.start()
    try:
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and len(order) < 2:
            time.sleep(0.01)
        assert order == [22, 11]
    finally:
        worker.stop()

