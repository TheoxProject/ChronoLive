from types import SimpleNamespace

import cv2
import numpy as np

from apercu_pc import LatestDisplaySlot
from buffer_frames import FramePacket
from detection_coureur import DetectionApplication


class FakeTensor:
    def __init__(self, array):
        self.array = np.asarray(array)

    def cpu(self):
        return self

    def numpy(self):
        return self.array


class FakeBoxes:
    def __init__(self):
        self.xyxy = FakeTensor([[40, 20, 180, 220]])
        self.conf = FakeTensor([0.93])
        self.id = FakeTensor([12])

    def __len__(self):
        return 1


class FakeModel:
    def __init__(self, expected_classes=None):
        self.expected_classes = [0, 1] if expected_classes is None else expected_classes

    def track(self, image, **kwargs):
        assert kwargs["persist"] is True
        assert kwargs["classes"] == self.expected_classes
        return [SimpleNamespace(boxes=FakeBoxes())]


class FakeOCR:
    def __init__(self):
        self.calls = 0
        self.kwargs_per_call = []

    def readtext(self, image, **kwargs):
        self.calls += 1
        self.kwargs_per_call.append(dict(kwargs))
        return [
            ([[10, 10], [120, 10], [120, 48], [10, 48]], "1234", 0.92)
        ]


def test_detection_processing_returns_original_and_annotated_same_sequence():
    display_slot = LatestDisplaySlot()
    app = DetectionApplication(display_slot)
    app._model = FakeModel()
    app._ocr_reader = FakeOCR()

    image = np.zeros((240, 240, 3), dtype=np.uint8)
    image[:, :] = (80, 80, 80)
    encoded_ok, encoded = cv2.imencode(".jpg", image)
    assert encoded_ok
    packet = FramePacket(
        sequence_id=17,
        received_monotonic_ns=1_000_000_000,
        received_wall_time_ns=1_800_000_000_000_000_000,
        rotation_degrees=0,
        jpeg_bytes=encoded.tobytes(),
    )

    processed = app._analyze_packet(packet, mode="SURVEILLANCE")
    assert processed is not None
    original, annotated, detections = processed
    assert original.shape == annotated.shape
    assert detections[0]["track_id"] == 12
    assert detections[0]["raw_bib_number"] == "1234"
    assert detections[0]["bib_number"] == "1234"
    assert detections[0]["bib_stable"] is False

    app._publish_display(packet, original, annotated)
    shown = display_slot.latest()
    assert shown is not None
    assert shown.sequence_id == 17
    assert shown.original_bgr.shape == shown.annotated_bgr.shape


def test_latest_display_slot_replaces_pending_view_without_queueing_old_frames():
    from apercu_pc import DisplayFrame

    slot = LatestDisplaySlot()
    frame_a = np.zeros((16, 16, 3), dtype=np.uint8)
    frame_b = np.full((16, 16, 3), 64, dtype=np.uint8)
    frame_c = np.full((16, 16, 3), 128, dtype=np.uint8)

    slot.publish(DisplayFrame(1, 1_800_000_000_000_000_001, frame_a, frame_a))
    slot.publish(DisplayFrame(2, 1_800_000_000_000_000_002, frame_b, frame_b))
    slot.publish(DisplayFrame(3, 1_800_000_000_000_000_003, frame_c, frame_c))

    latest = slot.latest()
    assert latest is not None
    assert latest.sequence_id == 3
    assert int(latest.original_bgr[0, 0, 0]) == 128
    assert int(latest.annotated_bgr[0, 0, 0]) == 128
    assert slot.snapshot()["display_updates_replaced"] == 2


def test_ocr_runs_once_every_five_processed_frames_per_track():
    display_slot = LatestDisplaySlot()
    app = DetectionApplication(display_slot)
    app._model = FakeModel()
    app._ocr_reader = FakeOCR()

    image = np.full((240, 240, 3), 80, dtype=np.uint8)
    encoded_ok, encoded = cv2.imencode(".jpg", image)
    assert encoded_ok
    jpeg_bytes = encoded.tobytes()
    base_timestamp = __import__("time").monotonic_ns()

    for index in range(11):
        packet = FramePacket(
            sequence_id=index,
            received_monotonic_ns=base_timestamp + index * 1_000_000,
            received_wall_time_ns=1_800_000_000_000_000_000 + index,
            rotation_degrees=0,
            jpeg_bytes=jpeg_bytes,
        )
        result = app._analyze_packet(packet, mode="BURST")
        assert result is not None

    # OCR runs on frames 1 and 4 (interval=3), locks on 2 matching votes, then stops on 5..11.
    assert app._ocr_reader.calls == 2
    assert len(app._bib_history[12].observations) == 2
    assert app._bib_history[12].stable_number == "1234"


def test_runtime_metrics_keep_last_real_ocr_duration_between_scheduled_reads():
    from detection_coureur import RuntimeStats

    runtime = RuntimeStats()
    packet = FramePacket(
        sequence_id=1,
        received_monotonic_ns=__import__("time").monotonic_ns(),
        received_wall_time_ns=1_800_000_000_000_000_000,
        rotation_degrees=0,
        jpeg_bytes=b"unused-in-metrics-test",
    )
    runtime.record_result(
        packet=packet,
        mode="BURST",
        yolo_ms=20.0,
        ocr_ms=4000.0,
        total_processing_ms=4020.0,
        latency_ms=4020.0,
        detections=[],
        resolution=(1920, 1080),
    )
    packet_next = FramePacket(
        sequence_id=2,
        received_monotonic_ns=packet.received_monotonic_ns + 1_000_000,
        received_wall_time_ns=packet.received_wall_time_ns + 1_000_000,
        rotation_degrees=0,
        jpeg_bytes=b"unused-in-metrics-test",
    )
    runtime.record_result(
        packet=packet_next,
        mode="BURST",
        yolo_ms=19.0,
        ocr_ms=0.0,
        total_processing_ms=19.0,
        latency_ms=5000.0,
        detections=[],
        resolution=(1920, 1080),
    )
    snapshot = runtime.snapshot()
    assert snapshot["last_ocr_ms"] == 4000.0
    assert snapshot["frames_with_ocr"] == 1
