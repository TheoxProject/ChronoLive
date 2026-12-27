"""Offline CPU tests for Phase 2: CL2 protocol, RTT sync, lossless 60 FPS burst queue & ring buffer.

Zero network calls, zero model downloads, deterministic offline execution.
"""

from __future__ import annotations

from datetime import datetime, timedelta
import sys
import threading
import time as pytime
from pathlib import Path

import cv2
import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import app as chronolive_app  # noqa: E402
from config import PORT_PRIVE, PORT_PUBLIC  # noqa: E402
import modules.detection_live as detection_live  # noqa: E402
from vision.sources import (  # noqa: E402
    ClockSyncTracker,
    FrameRingBuffer,
    LosslessBurstQueue,
    MotionBurstGate,
    RawFramePacket,
    build_cl2_packet,
    parse_android_camera_packet,
    parse_camera_packet,
)
from vision.types import BBox, BackendStatus, BibReadEvent, Detection, OCRResult  # noqa: E402
from vision.worker import VisionWorker, VisionWorkerConfig  # noqa: E402


def _make_jpeg(bgr: np.ndarray, quality: int = 85) -> bytes:
    ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    assert ok
    return enc.tobytes()


# --------------------------------------------------------------------------------------
# 1. CL2 + legacy CL v1 binary packet parsing
# --------------------------------------------------------------------------------------


def test_cl2_and_legacy_cl_packet_parsing() -> None:
    payload = b"\xff\xd8\xff\xe0FAKE_JPEG_DATA\xff\xd9"

    # CL2 round-trip across all valid Android orientations
    for rot in (0, 90, 180, 270):
        pkt = build_cl2_packet(payload, rotation=rot, frame_seq=421, sensor_ts_ns=987_654_321_000)
        parsed, err = parse_camera_packet(pkt)
        assert err is None and parsed is not None
        assert parsed.protocol == "CL2"
        assert parsed.rotation == rot
        assert parsed.frame_seq == 421
        assert parsed.sensor_ts_ns == 987_654_321_000
        assert parsed.jpeg_bytes == payload

        # Backward-compatible parser also accepts CL2 cleanly
        rot_compat, jpeg_compat, err_compat = parse_android_camera_packet(pkt)
        assert err_compat is None and rot_compat == rot and jpeg_compat == payload

    # Legacy CL v1 packet still works seamlessly
    legacy = b"CL" + bytes([14]) + payload
    parsed_v1, err_v1 = parse_camera_packet(legacy)
    assert err_v1 is None and parsed_v1 is not None
    assert parsed_v1.protocol == "CL"
    assert parsed_v1.rotation == 270
    assert parsed_v1.frame_seq is None
    assert parsed_v1.sensor_ts_ns is None
    assert parsed_v1.jpeg_bytes == payload

    # Error cases
    assert parse_camera_packet("text")[1] == "message_non_binaire"
    assert parse_camera_packet(b"CL")[1] == "message_trop_court"
    assert parse_camera_packet(b"CL2" + b"\x00" * 10)[1] == "message_cl2_trop_court"
    assert parse_camera_packet(b"CL2" + bytes([33]) + b"\x00" * 13)[1] == "rotation_invalide"
    assert parse_camera_packet(b"XX\x00\xff\xd8")[1] == "signature_CL_absente"


# --------------------------------------------------------------------------------------
# 2. ClockSyncTracker RTT min-filter & spike rejection
# --------------------------------------------------------------------------------------


def test_clock_sync_rtt_min_filter_spike_rejection_and_mapping() -> None:
    sync = ClockSyncTracker(max_rtt_ms=25.0, window_size=10, ema_alpha=0.25)
    base_wall = datetime(2026, 9, 29, 14, 30, 0)
    fallback = datetime(2026, 9, 29, 14, 0, 0)

    # Unsynced returns fallback
    mapped0, ok0 = sync.sensor_ts_to_wall_dt(1_000_000_000, fallback_wall_dt=fallback)
    assert not ok0 and mapped0 == fallback

    # Sync pong echo format
    pong = sync.build_sync_pong(client_mono_ns=123456, server_recv_ns=500000, server_send_ns=500100)
    assert pong["type"] == "sync_pong" and pong["client_mono_ns"] == 123456

    # Server monotonic clock is +10.000s ahead of phone monotonic clock -> offset = +10e9 ns
    true_offset_ns = 10_000_000_000
    server_mono_anchor = 50_000_000_000

    assert sync.record_sample(
        rtt_ns=3_000_000,
        offset_ns=true_offset_ns + 1_000_000,
        server_mono_ns=server_mono_anchor,
        server_wall_dt=base_wall,
    )
    assert sync.record_sample(
        rtt_ns=1_500_000,
        offset_ns=true_offset_ns,
        server_mono_ns=server_mono_anchor,
        server_wall_dt=base_wall,
    )
    # Huge 60 ms Wi-Fi queue spike with bogus +500 ms offset must be rejected!
    assert not sync.record_sample(
        rtt_ns=60_000_000,
        offset_ns=true_offset_ns + 500_000_000,
        server_mono_ns=server_mono_anchor,
        server_wall_dt=base_wall,
    )

    snap = sync.snapshot()
    assert snap["synced"] is True
    assert snap["rtt_ms"] == pytest.approx(1.5, abs=0.05)
    assert snap["samples_accepted"] == 2
    assert snap["samples_rejected"] == 1

    # Map a Camera2 SENSOR_TIMESTAMP 2.500s after anchor (phone mono = 42.5s -> server mono = 52.5s)
    sensor_ts = (server_mono_anchor - true_offset_ns) + 2_500_000_000
    mapped, ok = sync.sensor_ts_to_wall_dt(sensor_ts, fallback_wall_dt=fallback)
    assert ok is True
    expected = base_wall + timedelta(seconds=2.5)
    assert abs((mapped - expected).total_seconds()) < 0.002


# --------------------------------------------------------------------------------------
# 3. LosslessBurstQueue zero-drop behavior & RAM safety cap
# --------------------------------------------------------------------------------------


def test_lossless_burst_queue_zero_drops_and_ram_cap() -> None:
    q = LosslessBurstQueue(max_frames=100, max_bytes=10_000)
    base_dt = datetime(2026, 9, 29, 14, 30, 0)

    # 50 packets of 100 bytes each = 5,000 B (< 10,000 B) -> zero drops!
    for i in range(50):
        pkt = RawFramePacket(frame_idx=i, timestamp_s=i / 60.0, wall_dt=base_dt, jpeg_bytes=b"x" * 100)
        assert q.put_packet(pkt) is False
    assert q.qsize == 50
    assert q.bytes_used == 5000
    assert q.overflow_dropped_count == 0

    # Push 80 more packets of 100 bytes (total 13,000 B > 10,000 B cap) -> evicts oldest safely
    for i in range(50, 130):
        pkt = RawFramePacket(frame_idx=i, timestamp_s=i / 60.0, wall_dt=base_dt, jpeg_bytes=b"x" * 100)
        q.put_packet(pkt)
    assert q.bytes_used <= 10_000
    assert q.overflow_dropped_count == 30
    first = q.get(timeout=0.1)
    assert first is not None and first.frame_idx == 30


# --------------------------------------------------------------------------------------
# 4. MotionBurstGate IDLE -> pre-roll flush -> BURST -> hold -> IDLE/DRAINING
# --------------------------------------------------------------------------------------


def test_motion_burst_gate_idle_preroll_burst_hold_and_track_override() -> None:
    q = LosslessBurstQueue(max_frames=500, max_bytes=32 * 1024 * 1024)
    gate = MotionBurstGate(
        mode="motion_lossless",
        idle_target_fps=10.0,
        preroll_frames=12,
        hold_seconds=1.0,
        motion_diff_thresh=15,
        motion_ratio_thresh=0.015,
    )
    base_dt = datetime(2026, 9, 29, 14, 30, 0)
    quiet_img = np.full((180, 320, 3), 70, dtype=np.uint8)
    quiet_jpg = _make_jpeg(quiet_img)

    # 30 quiet 60 FPS frames (0.0s .. 0.483s): stays IDLE and throttles to ~10 FPS
    for i in range(30):
        ts = i / 60.0
        pkt = RawFramePacket(frame_idx=i, timestamp_s=ts, wall_dt=base_dt, jpeg_bytes=quiet_jpg)
        state = gate.submit(pkt, q, frame_bgr_hint=quiet_img)
    assert state == "idle" or state == "draining"
    idle_emitted = q.qsize
    assert 4 <= idle_emitted <= 7, f"Expected ~5 idle frames at 10 FPS over 0.5s, got {idle_emitted}"

    # Drain idle frames so we can observe pre-roll flush cleanly
    seen_ids: list[int] = []
    while q.qsize > 0:
        seen_ids.append(q.get(timeout=0.05).frame_idx)

    # Frame 30: Rider bursts into the frame! Triggers IDLE -> BURST + pre-roll flush
    rider_img = quiet_img.copy()
    cv2.rectangle(rider_img, (80, 30), (220, 160), (235, 220, 40), thickness=-1)
    rider_jpg = _make_jpeg(rider_img)
    state_trig = gate.submit(
        RawFramePacket(frame_idx=30, timestamp_s=30 / 60.0, wall_dt=base_dt, jpeg_bytes=rider_jpg),
        q,
        frame_bgr_hint=rider_img,
    )
    assert state_trig == "burst"
    # Pre-roll flushed un-emitted frames (<30) + frame 30 itself without duplicating already-emitted IDs!
    flushed_ids: list[int] = []
    while q.qsize > 0:
        flushed_ids.append(q.get(timeout=0.05).frame_idx)
    assert 30 in flushed_ids
    assert len(flushed_ids) >= 8, f"Expected pre-roll flush + current frame, got {flushed_ids}"
    assert set(flushed_ids).isdisjoint(set(seen_ids)), "Pre-roll duplicated already-emitted idle frames"

    # Next 20 frames inside hold window (quiet again) must ALL be enqueued losslessly (60 FPS)
    for i in range(31, 51):
        gate.submit(
            RawFramePacket(frame_idx=i, timestamp_s=i / 60.0, wall_dt=base_dt, jpeg_bytes=quiet_jpg),
            q,
            frame_bgr_hint=quiet_img,
        )
    assert q.qsize == 20
    assert gate.current_state(q.qsize) == "burst"

    # Jump past hold window (t = 3.0s) with quiet frame -> exits BURST -> DRAINING (since queue > 2)
    state_after = gate.submit(
        RawFramePacket(frame_idx=180, timestamp_s=3.0, wall_dt=base_dt, jpeg_bytes=quiet_jpg),
        q,
        frame_bgr_hint=quiet_img,
    )
    assert state_after == "draining"
    while q.qsize > 0:
        q.get(timeout=0.05)
    assert gate.current_state(q.qsize) == "idle"

    # Active track notification keeps BURST engaged even with zero visual motion
    gate.notify_active_tracks(1, timestamp_s=3.1)
    assert gate.current_state(0) == "burst"


# --------------------------------------------------------------------------------------
# 5. FrameRingBuffer lookup, rotation, window & eviction
# --------------------------------------------------------------------------------------


def test_frame_ring_buffer_lookup_rotation_window_and_eviction() -> None:
    ring = FrameRingBuffer(max_frames=10, max_bytes=10 * 1024 * 1024)
    base_dt = datetime(2026, 9, 29, 14, 30, 0)
    # Landscape 120x60 image rotated 90 deg should become 60x120 portrait on get_jpeg
    img = np.full((60, 120, 3), 140, dtype=np.uint8)
    jpg = _make_jpeg(img)

    for i in range(15):
        ring.put(i, i / 60.0, base_dt + timedelta(seconds=i / 60.0), jpg, rotation=90 if i == 10 else 0, frame_seq=100 + i)

    st = ring.stats()
    assert st["frames"] == 10
    assert st["min_frame_idx"] == 5 and st["max_frame_idx"] == 14
    assert ring.get_jpeg(4) is None  # evicted

    # Frame 10 was stored with rotation=90 -> get_jpeg lazily returns rotated upright portrait JPEG
    rot_bytes = ring.get_jpeg(10)
    assert rot_bytes is not None
    dec = cv2.imdecode(np.frombuffer(rot_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert dec is not None and dec.shape[:2] == (120, 60)

    win = ring.get_window(10, radius=2)
    assert [entry["frame_idx"] for entry in win] == [8, 9, 10, 11, 12]
    assert ring.find_nearest_frame(11.1 / 60.0) == 11


# --------------------------------------------------------------------------------------
# 6. VisionWorker lazy RawFramePacket decode + CL2 synchronized wall timestamp
# --------------------------------------------------------------------------------------


def test_worker_lazy_raw_packet_decode_and_cl2_synced_timestamp() -> None:
    synced_base = datetime(2026, 9, 29, 15, 0, 0)
    received_anchors: list[datetime] = []

    class StubDet:
        name = "stub_det"
        runtime = "stub"
        license = "MIT"

        def load(self):
            return BackendStatus("stub_det", "detector", "available", "cpu", "stub", "MIT")

        def warmup(self, shape=(720, 1280, 3), iterations=2):
            return 0.5

        def detect(self, frame_bgr):
            rider = BBox(100, 80, 220, 380)
            bib = BBox(130, 170, 190, 230)
            return [Detection(bbox=bib, confidence=0.95, class_id=0, class_name="person", rider_bbox=rider, bib_localized=True)]

    class StubOCR:
        name = "stub_ocr"
        runtime = "stub"
        license = "MIT"

        def load(self):
            return BackendStatus("stub_ocr", "ocr", "available", "cpu", "stub", "MIT")

        def warmup(self, shape=(64, 128, 3), iterations=2):
            return 0.5

        def read(self, crop_bgr):
            return OCRResult(text="42", raw_text="42", confidence=0.96, latency_ms=0.1)

    class RawPacketSource:
        def __init__(self, q: LosslessBurstQueue, ring: FrameRingBuffer):
            self._q = q
            self._ring = ring
            self.anchor_wall_dt = datetime(2026, 9, 29, 14, 0, 0)  # Deliberately 1h off from synced CL2
            self.is_connected = True
            self.last_error = ""

        def start(self):
            def _push():
                fr = np.full((420, 400, 3), 230, dtype=np.uint8)
                cv2.rectangle(fr, (140, 180), (180, 220), (15, 15, 15), thickness=-1)
                jpg = _make_jpeg(fr)
                for i in range(6):
                    ts_s = i / 60.0
                    wall = synced_base + timedelta(seconds=ts_s)
                    self._ring.put(i, ts_s, wall, jpg, rotation=0, frame_seq=i)
                    self._q.put_packet(
                        RawFramePacket(
                            frame_idx=i,
                            timestamp_s=ts_s,
                            wall_dt=wall,
                            jpeg_bytes=jpg,
                            rotation=0,
                            frame_seq=i,
                            protocol="CL2",
                            ts_synced=True,
                        )
                    )
                self._q.mark_eof()

            threading.Thread(target=_push, daemon=True).start()

        def stop(self):
            self.is_connected = False

        def playback_snapshot(self):
            return {
                "source_type": "camera_ws",
                "protocol_version": "CL2",
                "clock_sync": {"synced": True, "rtt_ms": 1.8},
            }

    def on_ev(_sess, _ev: BibReadEvent, _crops, *, is_final, anchor_wall_dt):
        if is_final:
            received_anchors.append(anchor_wall_dt)

    cfg = VisionWorkerConfig(session_id="cl2_sess", source_type="camera_ws", buffer_mode="always_lossless")
    worker = VisionWorker(cfg, on_track_event=on_ev, detector=StubDet(), ocr_backend=StubOCR())
    assert worker._ring_buffer is not None
    worker._injected_source = RawPacketSource(worker.frame_queue, worker._ring_buffer)
    worker.start()

    deadline = pytime.monotonic() + 5.0
    while worker.state not in {"completed", "error", "unavailable"} and pytime.monotonic() < deadline:
        pytime.sleep(0.05)

    snap = worker.snapshot()
    assert worker.state == "completed", snap
    assert snap["protocol_version"] == "CL2"
    assert snap["clock_sync_synced"] is True
    assert snap["clock_sync_rtt_ms"] == pytest.approx(1.8)
    assert snap["ring_buffer_frames"] == 6
    assert received_anchors and abs((received_anchors[0] - synced_base).total_seconds()) < 0.005


# --------------------------------------------------------------------------------------
# 7. Private-port HTTP ring endpoints & 403 isolation on PORT_PUBLIC
# --------------------------------------------------------------------------------------


def test_ring_http_endpoints_private_only_and_403_on_public_port() -> None:
    cfg = VisionWorkerConfig(session_id="ring_http", source_type="camera_ws", buffer_mode="motion_lossless")
    worker = VisionWorker(cfg)
    assert worker._ring_buffer is not None
    base_dt = datetime(2026, 9, 29, 15, 0, 0)
    jpg = _make_jpeg(np.full((80, 120, 3), 180, dtype=np.uint8))
    for i in range(3, 8):
        worker._ring_buffer.put(i, i / 60.0, base_dt + timedelta(seconds=i / 60.0), jpg, frame_seq=i)

    prev_worker = detection_live._service._worker
    detection_live._service._worker = worker
    try:
        client = chronolive_app.app.test_client()
        priv = f"http://127.0.0.1:{PORT_PRIVE}"
        pub = f"http://127.0.0.1:{PORT_PUBLIC}"

        # Private port serves window JSON & frame JPEG
        r_win = client.get("/detection/ring/window/5?radius=2", base_url=priv)
        assert r_win.status_code == 200
        body = r_win.get_json()
        assert body["ok"] is True
        assert [f["frame_idx"] for f in body["frames"]] == [3, 4, 5, 6, 7]

        r_img = client.get("/detection/ring/frame/5.jpg", base_url=priv)
        assert r_img.status_code == 200
        assert r_img.mimetype == "image/jpeg"
        assert r_img.data.startswith(b"\xff\xd8")

        r_miss = client.get("/detection/ring/frame/999.jpg", base_url=priv)
        assert r_miss.status_code == 404

        # Public port strictly rejects both ring endpoints with 403
        r_pub_win = client.get("/detection/ring/window/5", base_url=pub)
        assert r_pub_win.status_code == 403
        r_pub_img = client.get("/detection/ring/frame/5.jpg", base_url=pub)
        assert r_pub_img.status_code == 403
    finally:
        detection_live._service._worker = prev_worker
