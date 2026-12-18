import time

from apercu_pc import LatestDisplaySlot
from buffer_frames import FrameBuffer, FramePacket
from camera_receiver import CameraReceiver
from detection_coureur import DetectionApplication
from config_detection import RECONNECT_TIMEOUT_SECONDS


def active_burst_app() -> DetectionApplication:
    app = DetectionApplication(LatestDisplaySlot())
    app.frame_buffer = FrameBuffer(
        max_buffer_bytes=10_000,
        prebuffer_frames=10,
        stop_headroom_bytes=100,
    )
    app.receiver = CameraReceiver(app.frame_buffer)
    packets = [
        FramePacket(
            sequence_id=sequence,
            received_monotonic_ns=time.monotonic_ns() + sequence,
            received_wall_time_ns=time.time_ns() + sequence,
            rotation_degrees=0,
            jpeg_bytes=b"x" * 64,
        )
        for sequence in range(3)
    ]
    for packet in packets:
        assert app.frame_buffer.push(packet)
    app.frame_buffer.start_burst(packets[-1])
    return app


def test_reconnect_within_timeout_resumes_the_same_burst():
    app = active_burst_app()
    disconnected_at = time.monotonic_ns()
    app.receiver.connection_events.put((False, disconnected_at))
    app._process_connection_events()
    deadline = app._burst_disconnect_deadline_ns
    timeout_ns = int(RECONNECT_TIMEOUT_SECONDS * 1_000_000_000)
    assert deadline == disconnected_at + timeout_ns
    assert app.frame_buffer.burst_accepting

    app.receiver.connection_events.put((True, disconnected_at + 2_000_000_000))
    app._process_connection_events()
    assert app._burst_disconnect_deadline_ns is None
    assert app.frame_buffer.burst_accepting
    assert app.frame_buffer.snapshot()["burst_truncated"] is False


def test_reconnect_after_timeout_stops_the_burst_and_marks_it_incomplete():
    app = active_burst_app()
    disconnected_at = time.monotonic_ns()
    app.receiver.connection_events.put((False, disconnected_at))
    app._process_connection_events()

    timeout_ns = int(RECONNECT_TIMEOUT_SECONDS * 1_000_000_000)
    app.receiver.connection_events.put((True, disconnected_at + timeout_ns + 1_000_000_000))
    app._process_connection_events()
    snapshot = app.frame_buffer.snapshot()
    assert app._burst_disconnect_deadline_ns is None
    assert snapshot["burst_accepting"] is False
    assert snapshot["burst_truncated"] is True
    assert "reconnexion" in snapshot["last_event_reason"].lower()
