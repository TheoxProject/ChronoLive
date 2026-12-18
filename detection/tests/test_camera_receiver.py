import asyncio
import socket
import time

from websockets.asyncio.client import connect

from buffer_frames import FrameBuffer
from camera_receiver import CameraReceiver


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_websocket_receiver_accepts_android_packet_format():
    port = _free_port()
    buffer = FrameBuffer(max_buffer_bytes=100_000, prebuffer_frames=10, stop_headroom_bytes=100)
    receiver = CameraReceiver(buffer, host="127.0.0.1", port=port)
    receiver.start()

    async def send_packet():
        error = None
        websocket = None
        for _ in range(40):
            try:
                websocket = await connect(
                    f"ws://127.0.0.1:{port}/camera",
                    open_timeout=0.25,
                )
                break
            except Exception as exc:
                error = exc
                await asyncio.sleep(0.05)
        assert websocket is not None, f"Le serveur ne démarre pas : {error}"
        async with websocket:
            # 270° est transmis par le client Android existant sous la valeur byte 14.
            await websocket.send(b"CL" + bytes([14]) + b"\xff\xd8fake-jpeg-data")
            await asyncio.sleep(0.05)

    try:
        asyncio.run(send_packet())
        deadline = time.monotonic() + 2.0
        packet = None
        while time.monotonic() < deadline:
            packet = buffer.get_idle_candidate(after_sequence=-1, timeout=0.05)
            if packet is not None:
                break
        assert packet is not None
        assert packet.sequence_id == 0
        assert packet.rotation_degrees == 270
        assert bytes(packet.jpeg_bytes) == b"\xff\xd8fake-jpeg-data"
        assert isinstance(packet.jpeg_bytes, memoryview)
        disconnected_deadline = time.monotonic() + 1.0
        while receiver.metrics.snapshot()["camera_connected"] and time.monotonic() < disconnected_deadline:
            time.sleep(0.01)
        metrics = receiver.metrics.snapshot()
        assert metrics["received_frames_total"] == 1
        assert metrics["camera_connected"] is False  # le client a fermé proprement
    finally:
        receiver.stop()


def _start_burst(buffer: FrameBuffer) -> None:
    from buffer_frames import FramePacket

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
        assert buffer.push(packet)
    buffer.start_burst(packets[-1])


def test_reconnect_timer_stops_burst_when_camera_does_not_return(monkeypatch):
    import camera_receiver as receiver_module

    monkeypatch.setattr(receiver_module, "RECONNECT_TIMEOUT_SECONDS", 0.06)
    buffer = FrameBuffer(max_buffer_bytes=10_000, prebuffer_frames=10, stop_headroom_bytes=100)
    _start_burst(buffer)
    receiver = CameraReceiver(buffer)
    receiver._set_connection_state(True)
    receiver._set_connection_state(False)

    try:
        deadline = time.monotonic() + 1.0
        while buffer.burst_accepting and time.monotonic() < deadline:
            time.sleep(0.01)
        assert not buffer.burst_accepting
        snapshot = buffer.snapshot()
        assert snapshot["burst_truncated"] is True
        assert "reconnexion expiré" in snapshot["last_event_reason"].lower()
    finally:
        receiver.stop()


def test_reconnect_before_timeout_cancels_timer(monkeypatch):
    import camera_receiver as receiver_module

    monkeypatch.setattr(receiver_module, "RECONNECT_TIMEOUT_SECONDS", 0.06)
    buffer = FrameBuffer(max_buffer_bytes=10_000, prebuffer_frames=10, stop_headroom_bytes=100)
    _start_burst(buffer)
    receiver = CameraReceiver(buffer)
    receiver._set_connection_state(True)
    receiver._set_connection_state(False)
    time.sleep(0.01)
    receiver._set_connection_state(True)

    try:
        time.sleep(0.09)
        assert buffer.burst_accepting
        assert receiver.metrics.snapshot()["camera_connected"] is True
    finally:
        receiver.stop()


def test_reconnection_after_timer_expiry_cannot_reopen_burst(monkeypatch):
    import camera_receiver as receiver_module

    monkeypatch.setattr(receiver_module, "RECONNECT_TIMEOUT_SECONDS", 0.05)
    buffer = FrameBuffer(max_buffer_bytes=10_000, prebuffer_frames=10, stop_headroom_bytes=100)
    _start_burst(buffer)
    receiver = CameraReceiver(buffer)
    receiver._set_connection_state(True)
    receiver._set_connection_state(False)

    try:
        time.sleep(0.08)
        assert not buffer.burst_accepting
        receiver._set_connection_state(True)
        assert not buffer.burst_accepting
        assert buffer.snapshot()["burst_truncated"]
    finally:
        receiver.stop()
