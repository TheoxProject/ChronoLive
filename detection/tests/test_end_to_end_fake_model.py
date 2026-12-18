import asyncio
import socket
import time
from types import SimpleNamespace

import cv2
import numpy as np
from websockets.asyncio.client import connect

from apercu_pc import LatestDisplaySlot
from detection_coureur import DetectionApplication


class Tensor:
    def __init__(self, values):
        self.values = np.asarray(values)

    def cpu(self):
        return self

    def numpy(self):
        return self.values


class FakeBoxes:
    def __init__(self):
        self.xyxy = Tensor([[35, 15, 180, 220]])
        self.conf = Tensor([0.95])
        self.id = Tensor([3])

    def __len__(self):
        return 1


class FakeYOLO:
    def track(self, frame, **kwargs):
        return [SimpleNamespace(boxes=FakeBoxes())]


class FakeOCR:
    def readtext(self, image, **kwargs):
        return [
            ([[10, 10], [120, 10], [120, 48], [10, 48]], "412", 0.91)
        ]


def free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_websocket_to_buffer_to_fake_yolo_to_synchronized_preview():
    port = free_port()
    slot = LatestDisplaySlot()
    app = DetectionApplication(slot)
    app._model = FakeYOLO()
    app._ocr_reader = FakeOCR()
    app.receiver.host = "127.0.0.1"
    app.receiver.port = port
    app.start()

    image = np.zeros((240, 240, 3), dtype=np.uint8)
    image[:, :] = (0, 0, 255)
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok
    packet_bytes = encoded.tobytes()

    async def send_frames():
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
            for _ in range(10):
                await websocket.send(b"CL" + bytes([0]) + packet_bytes)
                await asyncio.sleep(0.025)

    try:
        asyncio.run(send_frames())
        deadline = time.monotonic() + 5.0
        latest = None
        while time.monotonic() < deadline:
            latest = slot.latest()
            metrics = app.snapshot()
            if (
                latest is not None
                and metrics["received_frames_total"] == 10
                and metrics["frames_analyzed"] >= 10
                and metrics["events_started"] >= 1
            ):
                break
            time.sleep(0.02)

        assert latest is not None
        assert latest.sequence_id >= 0
        assert latest.original_bgr.shape == latest.annotated_bgr.shape
        metrics = app.snapshot()
        assert metrics["received_frames_total"] == 10
        assert metrics["frames_analyzed"] >= 10
        assert metrics["events_started"] >= 1
        assert metrics["frames_burst_analyzed"] >= 1
        assert metrics["buffered_bytes"] <= metrics["buffer_limit_mib"] * 1024 * 1024
    finally:
        app.stop()
