"""Non-blocking frame sources, CL2 hardware-timestamp sync, lossless 60 FPS burst queue, and ring buffer.

All OpenCV, NumPy, and websockets imports are strictly lazy so importing this
module never pulls heavy CV or network libraries at Flask startup.
"""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta
import json
from pathlib import Path
import struct
import threading
import time
from typing import Any, Literal, Optional

from vision.types import resolve_video_path

CAMERA_PROTOCOL_MAGIC = b"CL"
CAMERA_PROTOCOL_V2_MAGIC = b"CL2"
CAMERA_PROTOCOL_V2_HEADER_FMT = ">3sBIQ"  # magic(3B) + rot(1B) + frame_seq(4B) + sensor_ts_ns(8B)
CAMERA_PROTOCOL_V2_HEADER_SIZE = struct.calcsize(CAMERA_PROTOCOL_V2_HEADER_FMT)
CAMERA_MAX_MESSAGE_BYTES = 16 * 1024 * 1024
CAMERA_PATH = "/camera"

BufferMode = Literal["motion_lossless", "always_lossless", "drop_oldest"]
VALID_BUFFER_MODES: tuple[BufferMode, ...] = ("motion_lossless", "always_lossless", "drop_oldest")


def normalize_buffer_mode(mode: Optional[str]) -> BufferMode:
    """Normalize buffer mode string to ``'motion_lossless' | 'always_lossless' | 'drop_oldest'``."""
    raw = str(mode or "").strip().lower()
    if raw in ("", "motion_lossless", "motion", "burst"):
        return "motion_lossless"
    if raw in ("always_lossless", "lossless"):
        return "always_lossless"
    if raw in ("drop_oldest", "legacy"):
        return "drop_oldest"
    raise ValueError(f"Unsupported buffer_mode {mode!r}; expected one of {VALID_BUFFER_MODES}.")


def decode_rotation_byte(raw_value: int) -> Optional[int]:
    """Decode the Android Camera2 signed-byte rotation angle.

    Java stores the angle in a signed byte, so 270 is sent modulo 256 as 14.
    """
    if raw_value == 14:
        return 270
    if raw_value in (0, 90, 180):
        return raw_value
    return None


@dataclass(frozen=True)
class ParsedCameraPacket:
    """Decoded header & JPEG payload from either legacy ``CL`` v1 or ``CL2`` v2 binary frames."""

    protocol: Literal["CL", "CL2"]
    rotation: int
    jpeg_bytes: bytes
    frame_seq: Optional[int] = None
    sensor_ts_ns: Optional[int] = None


def build_cl2_packet(
    jpeg_bytes: bytes,
    *,
    rotation: int = 0,
    frame_seq: int = 0,
    sensor_ts_ns: int = 0,
) -> bytes:
    """Build a valid ``CL2`` binary WebSocket packet (useful for tests & protocol tooling)."""
    rot_byte = 14 if int(rotation) == 270 else int(rotation)
    if decode_rotation_byte(rot_byte) is None:
        raise ValueError(f"Unsupported rotation={rotation!r}")
    header = struct.pack(
        CAMERA_PROTOCOL_V2_HEADER_FMT,
        CAMERA_PROTOCOL_V2_MAGIC,
        rot_byte,
        int(frame_seq) & 0xFFFFFFFF,
        int(sensor_ts_ns) & 0xFFFFFFFFFFFFFFFF,
    )
    return header + bytes(jpeg_bytes)


def parse_camera_packet(message: Any) -> tuple[Optional[ParsedCameraPacket], Optional[str]]:
    """Parse either a ``CL2`` v2 packet (with ``frame_seq`` & ``sensor_ts_ns``) or legacy ``CL`` v1."""
    if not isinstance(message, (bytes, bytearray, memoryview)):
        return None, "message_non_binaire"
    raw = bytes(message)
    if len(raw) < 4:
        return None, "message_trop_court"

    if raw[:3] == CAMERA_PROTOCOL_V2_MAGIC:
        if len(raw) < CAMERA_PROTOCOL_V2_HEADER_SIZE + 1:
            return None, "message_cl2_trop_court"
        _magic, rot_raw, frame_seq, sensor_ts_ns = struct.unpack(
            CAMERA_PROTOCOL_V2_HEADER_FMT, raw[:CAMERA_PROTOCOL_V2_HEADER_SIZE]
        )
        rotation = decode_rotation_byte(rot_raw)
        if rotation is None:
            return None, "rotation_invalide"
        jpeg = raw[CAMERA_PROTOCOL_V2_HEADER_SIZE:]
        if not jpeg:
            return None, "jpeg_vide"
        return (
            ParsedCameraPacket(
                protocol="CL2",
                rotation=rotation,
                jpeg_bytes=jpeg,
                frame_seq=int(frame_seq),
                sensor_ts_ns=int(sensor_ts_ns),
            ),
            None,
        )

    if raw[:2] != CAMERA_PROTOCOL_MAGIC:
        return None, "signature_CL_absente"
    rotation = decode_rotation_byte(raw[2])
    if rotation is None:
        return None, "rotation_invalide"
    jpeg = raw[3:]
    if not jpeg:
        return None, "jpeg_vide"
    return (
        ParsedCameraPacket(
            protocol="CL",
            rotation=rotation,
            jpeg_bytes=jpeg,
            frame_seq=None,
            sensor_ts_ns=None,
        ),
        None,
    )


def parse_android_camera_packet(
    message: Any,
) -> tuple[Optional[int], Optional[bytes], Optional[str]]:
    """Backward-compatible parser returning ``(rotation_degrees, jpeg_bytes, error_reason)``."""
    parsed, err = parse_camera_packet(message)
    if err is not None or parsed is None:
        return None, None, err
    return parsed.rotation, parsed.jpeg_bytes, None


class ClockSyncTracker:
    """WebSocket NTP-style RTT min-filter clock synchronizer for ``CL2`` sensor timestamps.

    Maintains a rolling window of RTT/offset samples, rejects Wi-Fi queue spikes above
    ``max_rtt_ms``, selects the minimum-RTT offset, and EMA-smooths oscillator drift.
    """

    def __init__(
        self,
        *,
        max_rtt_ms: float = 25.0,
        window_size: int = 20,
        ema_alpha: float = 0.20,
    ) -> None:
        self.max_rtt_ms = float(max_rtt_ms)
        self.window_size = max(1, int(window_size))
        self.ema_alpha = float(max(0.01, min(1.0, ema_alpha)))

        self._lock = threading.Lock()
        self._samples: deque[tuple[int, int]] = deque(maxlen=self.window_size)  # (rtt_ns, offset_ns)
        self._smoothed_offset_ns: Optional[float] = None
        self._min_rtt_ns: Optional[int] = None
        self._anchor_mono_ns: int = time.monotonic_ns()
        self._anchor_wall_dt: datetime = datetime.now()
        self._samples_accepted: int = 0
        self._samples_rejected: int = 0

    def reset(self) -> None:
        with self._lock:
            self._samples.clear()
            self._smoothed_offset_ns = None
            self._min_rtt_ns = None
            self._anchor_mono_ns = time.monotonic_ns()
            self._anchor_wall_dt = datetime.now()
            self._samples_accepted = 0
            self._samples_rejected = 0

    @staticmethod
    def build_sync_pong(
        client_mono_ns: int,
        *,
        server_recv_ns: Optional[int] = None,
        server_send_ns: Optional[int] = None,
        server_wall_epoch_ns: Optional[int] = None,
    ) -> dict[str, Any]:
        """Build the immediate ``sync_pong`` JSON payload answering a client ``sync_ping``."""
        recv_ns = int(server_recv_ns) if server_recv_ns is not None else time.monotonic_ns()
        send_ns = int(server_send_ns) if server_send_ns is not None else time.monotonic_ns()
        wall_ns = int(server_wall_epoch_ns) if server_wall_epoch_ns is not None else time.time_ns()
        return {
            "type": "sync_pong",
            "client_mono_ns": int(client_mono_ns),
            "server_recv_ns": recv_ns,
            "server_send_ns": send_ns,
            "server_wall_epoch_ns": wall_ns,
        }

    def record_sample(
        self,
        rtt_ns: int,
        offset_ns: int,
        *,
        server_mono_ns: Optional[int] = None,
        server_wall_dt: Optional[datetime] = None,
    ) -> bool:
        """Record a measured ``(rtt_ns, offset_ns)`` sample; returns False if rejected as spike."""
        rtt = int(rtt_ns)
        off = int(offset_ns)
        max_rtt_ns = int(round(self.max_rtt_ms * 1_000_000.0))
        with self._lock:
            if rtt < 0 or rtt > max_rtt_ns:
                self._samples_rejected += 1
                return False

            self._samples.append((rtt, off))
            self._samples_accepted += 1
            best_rtt, best_off = min(self._samples, key=lambda pair: pair[0])
            self._min_rtt_ns = int(best_rtt)
            if self._smoothed_offset_ns is None:
                self._smoothed_offset_ns = float(best_off)
            else:
                a = self.ema_alpha
                self._smoothed_offset_ns = (1.0 - a) * self._smoothed_offset_ns + a * float(best_off)

            self._anchor_mono_ns = (
                int(server_mono_ns) if server_mono_ns is not None else time.monotonic_ns()
            )
            self._anchor_wall_dt = server_wall_dt if server_wall_dt is not None else datetime.now()
            return True

    def sensor_ts_to_wall_dt(
        self,
        sensor_ts_ns: int,
        *,
        fallback_wall_dt: datetime,
    ) -> tuple[datetime, bool]:
        """Map an Android ``SENSOR_TIMESTAMP`` (ns) onto the synchronized PC wall clock."""
        with self._lock:
            if self._smoothed_offset_ns is None:
                return fallback_wall_dt, False
            frame_server_mono_ns = int(sensor_ts_ns) + int(round(self._smoothed_offset_ns))
            delta_s = float(frame_server_mono_ns - self._anchor_mono_ns) / 1_000_000_000.0
            # Guard against grossly corrupted/uninitialized device timestamps (> 1 hour off).
            if abs(delta_s) > 3600.0:
                return fallback_wall_dt, False
            return self._anchor_wall_dt + timedelta(seconds=delta_s), True

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "synced": self._smoothed_offset_ns is not None,
                "rtt_ms": (
                    round(float(self._min_rtt_ns) / 1_000_000.0, 2)
                    if self._min_rtt_ns is not None
                    else None
                ),
                "offset_ms": (
                    round(float(self._smoothed_offset_ns) / 1_000_000.0, 2)
                    if self._smoothed_offset_ns is not None
                    else None
                ),
                "samples_accepted": self._samples_accepted,
                "samples_rejected": self._samples_rejected,
            }


@dataclass
class FrameEnvelope:
    """Single decoded BGR frame carrying monotonic index, stream timestamp, and wall clock."""

    frame_bgr: Any
    frame_idx: int
    timestamp_s: float
    wall_dt: datetime
    frame_seq: Optional[int] = None
    protocol: str = "opencv"
    ts_synced: bool = False


@dataclass
class RawFramePacket:
    """Compressed raw-JPEG (or pre-decoded BGR) frame packet for low-RAM lossless 60 FPS bursts."""

    frame_idx: int
    timestamp_s: float
    wall_dt: datetime
    jpeg_bytes: Optional[bytes] = None
    rotation: int = 0
    frame_bgr: Any = None
    frame_seq: Optional[int] = None
    protocol: str = "opencv"
    ts_synced: bool = False

    @property
    def approx_bytes(self) -> int:
        if self.jpeg_bytes is not None:
            return len(self.jpeg_bytes)
        if self.frame_bgr is not None:
            return int(getattr(self.frame_bgr, "nbytes", 0))
        return 0

    def to_frame_envelope(self) -> Optional[FrameEnvelope]:
        """Lazily decode compressed JPEG bytes into a BGR ``FrameEnvelope``."""
        if self.frame_bgr is not None:
            bgr = self.frame_bgr
        elif self.jpeg_bytes is not None:
            bgr = _decode_and_rotate_jpeg(self.jpeg_bytes, self.rotation)
            if bgr is None:
                return None
        else:
            return None
        return FrameEnvelope(
            frame_bgr=bgr,
            frame_idx=self.frame_idx,
            timestamp_s=self.timestamp_s,
            wall_dt=self.wall_dt,
            frame_seq=self.frame_seq,
            protocol=self.protocol,
            ts_synced=self.ts_synced,
        )


def _packet_approx_bytes(item: Any) -> int:
    if isinstance(item, RawFramePacket):
        return item.approx_bytes
    bgr = getattr(item, "frame_bgr", None)
    if bgr is not None:
        return int(getattr(bgr, "nbytes", 0))
    return 0


class BoundedDropOldestQueue:
    """Thread-safe bounded FIFO queue that drops the oldest unread item when full.

    Producers (camera capture / WebSocket receive) never block on slow inference.
    """

    def __init__(self, maxsize: int = 4) -> None:
        self.maxsize = max(1, int(maxsize))
        self._deque: deque[Any] = deque()
        self._cond = threading.Condition()
        self._dropped_count = 0
        self._eof = False
        self._closed = False

    def put_drop_oldest(self, item: Any) -> bool:
        """Enqueue ``item`` without blocking; returns True if an older frame was dropped."""
        dropped = False
        with self._cond:
            if self._closed:
                return False
            while len(self._deque) >= self.maxsize:
                self._deque.popleft()
                self._dropped_count += 1
                dropped = True
            self._deque.append(item)
            self._cond.notify()
        return dropped

    def put_packet(self, item: Any) -> bool:
        return self.put_drop_oldest(item)

    def get(self, timeout: float = 0.25) -> Optional[Any]:
        """Pop the next frame, waiting up to ``timeout`` seconds. Returns None on timeout/close/EOF."""
        deadline = time.monotonic() + max(0.0, float(timeout))
        with self._cond:
            while not self._deque and not self._closed and not self._eof:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return None
                self._cond.wait(timeout=remaining)
            if self._deque:
                return self._deque.popleft()
            return None

    def mark_eof(self) -> None:
        """Signal that no more items will be pushed (allowing consumers to drain remaining frames)."""
        with self._cond:
            self._eof = True
            self._cond.notify_all()

    def clear(self) -> None:
        """Remove all buffered frames and reset the EOF flag (used on video replay restart)."""
        with self._cond:
            self._deque.clear()
            self._eof = False
            self._cond.notify_all()

    def close(self) -> None:
        """Wake all waiting consumers and reject further pushes."""
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    @property
    def is_eof(self) -> bool:
        with self._cond:
            return self._eof

    @property
    def qsize(self) -> int:
        with self._cond:
            return len(self._deque)

    @property
    def bytes_used(self) -> int:
        return 0

    @property
    def dropped_count(self) -> int:
        with self._cond:
            return self._dropped_count

    @property
    def overflow_dropped_count(self) -> int:
        return self.dropped_count


class LosslessBurstQueue:
    """Thread-safe lossless raw-JPEG FIFO burst queue bounded by frame count and RAM cap.

    During a 60 FPS peloton sprint, every incoming frame is retained losslessly until the
    worker drains the backlog. Only if the hard safety cap (default 1800 frames / 256 MiB)
    is exceeded does the queue evict the oldest unread packet.
    """

    def __init__(
        self,
        *,
        max_frames: int = 1800,
        max_bytes: int = 256 * 1024 * 1024,
    ) -> None:
        self.max_frames = max(1, int(max_frames))
        self.maxsize = self.max_frames
        self.max_bytes = max(1024, int(max_bytes))
        self._deque: deque[tuple[Any, int]] = deque()
        self._bytes_used = 0
        self._overflow_dropped = 0
        self._eof = False
        self._closed = False
        self._cond = threading.Condition()

    def put_packet(self, item: Any) -> bool:
        """Enqueue ``item`` losslessly unless the frame or byte cap is reached."""
        item_bytes = max(0, _packet_approx_bytes(item))
        dropped = False
        with self._cond:
            if self._closed:
                return False
            while self._deque and (
                len(self._deque) >= self.max_frames
                or (self._bytes_used + item_bytes) > self.max_bytes
            ):
                _evicted, ev_bytes = self._deque.popleft()
                self._bytes_used = max(0, self._bytes_used - ev_bytes)
                self._overflow_dropped += 1
                dropped = True
            self._deque.append((item, item_bytes))
            self._bytes_used += item_bytes
            self._cond.notify()
        return dropped

    def put_drop_oldest(self, item: Any) -> bool:
        """Drop-in compatibility alias for sources calling ``put_drop_oldest``."""
        return self.put_packet(item)

    def get(self, timeout: float = 0.25) -> Optional[Any]:
        """Pop the oldest packet, waiting up to ``timeout`` seconds."""
        deadline = time.monotonic() + max(0.0, float(timeout))
        with self._cond:
            while not self._deque and not self._closed and not self._eof:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return None
                self._cond.wait(timeout=remaining)
            if self._deque:
                item, item_bytes = self._deque.popleft()
                self._bytes_used = max(0, self._bytes_used - item_bytes)
                return item
            return None

    def mark_eof(self) -> None:
        with self._cond:
            self._eof = True
            self._cond.notify_all()

    def clear(self) -> None:
        with self._cond:
            self._deque.clear()
            self._bytes_used = 0
            self._eof = False
            self._cond.notify_all()

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()

    @property
    def is_eof(self) -> bool:
        with self._cond:
            return self._eof

    @property
    def qsize(self) -> int:
        with self._cond:
            return len(self._deque)

    @property
    def bytes_used(self) -> int:
        with self._cond:
            return self._bytes_used

    @property
    def bytes_mb(self) -> float:
        return float(self.bytes_used) / (1024.0 * 1024.0)

    @property
    def overflow_dropped_count(self) -> int:
        with self._cond:
            return self._overflow_dropped

    @property
    def dropped_count(self) -> int:
        return self.overflow_dropped_count


@dataclass
class _RingEntry:
    frame_idx: int
    frame_seq: Optional[int]
    timestamp_s: float
    wall_dt: datetime
    jpeg_bytes: bytes
    rotation: int


class FrameRingBuffer:
    """Thread-safe rolling raw-JPEG ring buffer for instant +/- 16.6 ms commissaire scrubbing."""

    def __init__(
        self,
        *,
        max_frames: int = 1800,
        max_bytes: int = 256 * 1024 * 1024,
    ) -> None:
        self.max_frames = max(1, int(max_frames))
        self.max_bytes = max(1024, int(max_bytes))
        self._lock = threading.Lock()
        self._order: deque[int] = deque()
        self._entries: dict[int, _RingEntry] = {}
        self._bytes_used = 0

    def clear(self) -> None:
        with self._lock:
            self._order.clear()
            self._entries.clear()
            self._bytes_used = 0

    def put(
        self,
        frame_idx: int,
        timestamp_s: float,
        wall_dt: datetime,
        jpeg_bytes: bytes,
        *,
        rotation: int = 0,
        frame_seq: Optional[int] = None,
    ) -> None:
        if not jpeg_bytes:
            return
        fid = int(frame_idx)
        size = len(jpeg_bytes)
        entry = _RingEntry(
            frame_idx=fid,
            frame_seq=frame_seq,
            timestamp_s=float(timestamp_s),
            wall_dt=wall_dt,
            jpeg_bytes=bytes(jpeg_bytes),
            rotation=int(rotation),
        )
        with self._lock:
            prev = self._entries.pop(fid, None)
            if prev is not None:
                self._bytes_used = max(0, self._bytes_used - len(prev.jpeg_bytes))
            while self._order and (
                len(self._entries) >= self.max_frames
                or (self._bytes_used + size) > self.max_bytes
            ):
                old_id = self._order.popleft()
                old = self._entries.pop(old_id, None)
                if old is not None:
                    self._bytes_used = max(0, self._bytes_used - len(old.jpeg_bytes))
            self._entries[fid] = entry
            self._order.append(fid)
            self._bytes_used += size

    def put_bgr(
        self,
        frame_idx: int,
        timestamp_s: float,
        wall_dt: datetime,
        frame_bgr: Any,
        *,
        quality: int = 80,
        frame_seq: Optional[int] = None,
    ) -> None:
        """Encode a BGR frame to compact JPEG and store it in the ring buffer."""
        if frame_bgr is None or getattr(frame_bgr, "size", 0) == 0:
            return
        try:
            import cv2  # noqa: PLC0415

            ok, enc = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
            if not ok:
                return
            self.put(
                frame_idx,
                timestamp_s,
                wall_dt,
                enc.tobytes(),
                rotation=0,
                frame_seq=frame_seq,
            )
        except Exception:
            return

    def get_jpeg(self, frame_idx: int) -> Optional[bytes]:
        """Return upright JPEG bytes for ``frame_idx`` (rotating lazily only if needed)."""
        with self._lock:
            entry = self._entries.get(int(frame_idx))
        if entry is None:
            return None
        if entry.rotation == 0:
            return entry.jpeg_bytes
        try:
            import cv2  # noqa: PLC0415

            rotated = _decode_and_rotate_jpeg(entry.jpeg_bytes, entry.rotation)
            if rotated is None:
                return entry.jpeg_bytes
            ok, enc = cv2.imencode(".jpg", rotated, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            return enc.tobytes() if ok else entry.jpeg_bytes
        except Exception:
            return entry.jpeg_bytes

    def get_window(self, center_frame_idx: int, radius: int = 30) -> list[dict[str, Any]]:
        """Return chronological frame metadata within ``[center - radius, center + radius]``."""
        center = int(center_frame_idx)
        rad = max(0, min(300, int(radius)))
        lo = center - rad
        hi = center + rad
        with self._lock:
            items = [
                entry
                for fid, entry in self._entries.items()
                if lo <= fid <= hi
            ]
        items.sort(key=lambda e: e.frame_idx)
        return [
            {
                "frame_idx": e.frame_idx,
                "frame_seq": e.frame_seq,
                "timestamp_s": round(e.timestamp_s, 4),
                "wall_time": e.wall_dt.strftime("%H:%M:%S.%f")[:-3],
                "wall_iso": e.wall_dt.isoformat(),
            }
            for e in items
        ]

    def find_nearest_frame(self, timestamp_s: float) -> Optional[int]:
        """Return the buffered ``frame_idx`` whose timestamp is closest to ``timestamp_s``."""
        target = float(timestamp_s)
        with self._lock:
            if not self._entries:
                return None
            best = min(self._entries.values(), key=lambda e: abs(e.timestamp_s - target))
            return best.frame_idx

    def stats(self) -> dict[str, Any]:
        with self._lock:
            if not self._entries:
                return {
                    "frames": 0,
                    "bytes_mb": 0.0,
                    "min_frame_idx": None,
                    "max_frame_idx": None,
                }
            return {
                "frames": len(self._entries),
                "bytes_mb": round(float(self._bytes_used) / (1024.0 * 1024.0), 2),
                "min_frame_idx": min(self._entries.keys()),
                "max_frame_idx": max(self._entries.keys()),
            }


class MotionBurstGate:
    """Motion-triggered IDLE (10 FPS) <-> BURST (60 FPS lossless) frame gate with pre-roll.

    During quiet periods, forwards ~10 FPS to keep CPU cool and live latency near zero while
    retaining a short raw-JPEG pre-roll ring. The instant motion enters the ROI (or the worker
    reports active tracks), flushes the pre-roll and enqueues every frame losslessly until
    ``hold_seconds`` after activity clears.
    """

    def __init__(
        self,
        *,
        mode: BufferMode = "motion_lossless",
        idle_target_fps: float = 10.0,
        preroll_frames: int = 30,
        hold_seconds: float = 2.0,
        motion_diff_thresh: int = 18,
        motion_ratio_thresh: float = 0.012,
        roi_zone: Optional[tuple[float, float, float, float]] = None,
    ) -> None:
        self.mode: BufferMode = normalize_buffer_mode(mode)
        self.idle_target_fps = max(1.0, float(idle_target_fps))
        self.preroll_frames = max(0, int(preroll_frames))
        self.hold_seconds = max(0.1, float(hold_seconds))
        self.motion_diff_thresh = int(motion_diff_thresh)
        self.motion_ratio_thresh = float(motion_ratio_thresh)

        self._lock = threading.Lock()
        self._roi_zone: Optional[tuple[float, float, float, float]] = (
            tuple(roi_zone) if roi_zone is not None else None  # type: ignore[assignment]
        )
        self._preroll: deque[Any] = deque(maxlen=max(1, self.preroll_frames))
        self._emitted_in_idle: set[int] = set()
        self._prev_thumb: Any = None
        self._last_motion_check_ts: Optional[float] = None
        self._last_idle_emit_ts: Optional[float] = None
        self._burst_until_ts: float = -1e9
        self._active_tracks_count: int = 0
        self._is_bursting: bool = False
        self._last_ts_s: float = 0.0

    def reset(self) -> None:
        with self._lock:
            self._preroll.clear()
            self._emitted_in_idle.clear()
            self._prev_thumb = None
            self._last_motion_check_ts = None
            self._last_idle_emit_ts = None
            self._burst_until_ts = -1e9
            self._active_tracks_count = 0
            self._is_bursting = False
            self._last_ts_s = 0.0

    def set_roi_zone(self, roi_zone: Optional[tuple[float, float, float, float]]) -> None:
        with self._lock:
            self._roi_zone = tuple(roi_zone) if roi_zone is not None else None  # type: ignore[assignment]
            self._prev_thumb = None

    def notify_active_tracks(self, count: int, timestamp_s: Optional[float] = None) -> None:
        """Keep burst mode engaged while the pipeline is actively tracking >= 1 rider."""
        with self._lock:
            self._active_tracks_count = max(0, int(count))
            if self._active_tracks_count > 0:
                ref_ts = float(timestamp_s) if timestamp_s is not None else self._last_ts_s
                self._burst_until_ts = max(self._burst_until_ts, ref_ts + self.hold_seconds)
                self._is_bursting = True

    def current_state(self, queue_depth: int) -> Literal["idle", "burst", "draining"]:
        with self._lock:
            if self.mode == "always_lossless":
                return "burst"
            if self._is_bursting or self._active_tracks_count > 0:
                return "burst"
            if int(queue_depth) > 2:
                return "draining"
            return "idle"

    def _check_motion(self, packet: Any, frame_bgr_hint: Any = None) -> bool:
        """Compute lightweight 160x90 ROI frame-diff (<0.15 ms) to detect approaching riders."""
        try:
            import cv2  # noqa: PLC0415
            import numpy as np  # noqa: PLC0415
        except ImportError:
            return True

        bgr = frame_bgr_hint
        if bgr is None:
            if isinstance(packet, RawFramePacket):
                if packet.frame_bgr is not None:
                    bgr = packet.frame_bgr
                elif packet.jpeg_bytes is not None:
                    bgr = _decode_and_rotate_jpeg(packet.jpeg_bytes, packet.rotation)
            else:
                bgr = getattr(packet, "frame_bgr", None)
        if bgr is None or getattr(bgr, "size", 0) == 0:
            return False

        h, w = bgr.shape[:2]
        with self._lock:
            roi = self._roi_zone
        if roi is not None and w > 0 and h > 0:
            x1 = max(0, min(w - 1, int(round(roi[0] * w))))
            y1 = max(0, min(h - 1, int(round(roi[1] * h))))
            x2 = max(x1 + 1, min(w, int(round(roi[2] * w))))
            y2 = max(y1 + 1, min(h, int(round(roi[3] * h))))
            sub = bgr[y1:y2, x1:x2]
        else:
            sub = bgr

        if sub.size == 0:
            return False

        small = cv2.resize(sub, (160, 90), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small

        with self._lock:
            prev = self._prev_thumb
            self._prev_thumb = gray

        if prev is None or prev.shape != gray.shape:
            return False

        diff = cv2.absdiff(gray, prev)
        changed = float(np.count_nonzero(diff >= self.motion_diff_thresh)) / float(diff.size)
        return changed >= self.motion_ratio_thresh

    def submit(
        self,
        packet: Any,
        queue: Any,
        *,
        frame_bgr_hint: Any = None,
    ) -> Literal["idle", "burst", "draining"]:
        """Route ``packet`` through idle-throttling or lossless burst enqueue."""
        if self.mode != "motion_lossless":
            queue.put_packet(packet)
            return "burst" if self.mode == "always_lossless" else "idle"

        ts_s = float(getattr(packet, "timestamp_s", 0.0))
        fid = int(getattr(packet, "frame_idx", 0))
        idle_dt = 1.0 / self.idle_target_fps

        with self._lock:
            self._last_ts_s = ts_s
            currently_bursting = (self._active_tracks_count > 0) or (ts_s <= self._burst_until_ts)
            if not currently_bursting:
                self._is_bursting = False
            should_check_motion = (
                self._last_motion_check_ts is None
                or (ts_s - self._last_motion_check_ts) >= ((0.25 if currently_bursting else idle_dt) - 1e-6)
            )
            if should_check_motion:
                self._last_motion_check_ts = ts_s

        motion_hit = self._check_motion(packet, frame_bgr_hint=frame_bgr_hint) if should_check_motion else False

        to_enqueue: list[Any] = []
        with self._lock:
            if motion_hit:
                self._burst_until_ts = max(self._burst_until_ts, ts_s + self.hold_seconds)
                if not self._is_bursting:
                    # Transition IDLE -> BURST: flush un-emitted pre-roll frames in order.
                    self._is_bursting = True
                    for pre_pkt in self._preroll:
                        pre_fid = int(getattr(pre_pkt, "frame_idx", -1))
                        if pre_fid not in self._emitted_in_idle:
                            to_enqueue.append(pre_pkt)
                    self._preroll.clear()
                    self._emitted_in_idle.clear()
                to_enqueue.append(packet)
            elif self._is_bursting or self._active_tracks_count > 0 or ts_s <= self._burst_until_ts:
                self._is_bursting = True
                to_enqueue.append(packet)
            else:
                # Quiet IDLE state: keep pre-roll and forward ~10 FPS for smooth preview.
                if self.preroll_frames > 0:
                    self._preroll.append(packet)
                    # Prune emitted set to pre-roll IDs so it stays tiny.
                    valid_ids = {int(getattr(p, "frame_idx", -1)) for p in self._preroll}
                    self._emitted_in_idle.intersection_update(valid_ids)
                if self._last_idle_emit_ts is None or (ts_s - self._last_idle_emit_ts) >= (idle_dt - 1e-6):
                    self._last_idle_emit_ts = ts_s
                    self._emitted_in_idle.add(fid)
                    to_enqueue.append(packet)

        for pkt in to_enqueue:
            queue.put_packet(pkt)

        return self.current_state(queue.qsize)


def _decode_and_rotate_jpeg(jpeg_bytes: bytes, rotation_degrees: int) -> Any:
    import cv2  # noqa: PLC0415
    import numpy as np  # noqa: PLC0415

    arr = np.frombuffer(jpeg_bytes, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        return None
    if rotation_degrees == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if rotation_degrees == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    if rotation_degrees == 270:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return frame


class OpenCVFrameSource:
    """Capture frames from a USB webcam, RTSP/HTTP stream, or local MP4 file."""

    def __init__(
        self,
        frame_queue: Any,
        source_type: str,
        source_value: str | int,
        *,
        loop: bool = False,
        pace_realtime: bool = True,
        anchor_wall_dt: Optional[datetime] = None,
        burst_gate: Optional[MotionBurstGate] = None,
        ring_buffer: Optional[FrameRingBuffer] = None,
    ) -> None:
        self.frame_queue = frame_queue
        self.source_type = source_type.strip().lower()
        self.source_value = source_value
        self.loop = bool(loop)
        self.pace_realtime = bool(pace_realtime)
        self._explicit_anchor = anchor_wall_dt
        self._anchor_wall_dt = anchor_wall_dt or datetime.now()
        self._burst_gate = burst_gate
        self._ring_buffer = ring_buffer

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._paused = False
        self._restart_requested = False
        self._connected = False
        self._last_error = ""
        self._frame_idx = 0
        self._frame_count = 0
        self._source_fps = 24.0
        self._resolution = (0, 0)
        self._capture_times: deque[float] = deque()

        if self.source_type == "webcam":
            raw = str(source_value).strip()
            self._capture_target: int | str = int(raw) if raw.isdigit() else 0
            self._source_label = f"Webcam USB ({self._capture_target})"
        elif self.source_type == "rtsp":
            self._capture_target = str(source_value).strip()
            self._source_label = f"Flux réseau ({self._capture_target})"
        elif self.source_type == "video":
            resolved = resolve_video_path(str(source_value).strip().strip('"'))
            self._capture_target = str(resolved)
            self._source_label = resolved.name
        else:
            raise ValueError(f"Unsupported OpenCV source_type={source_type!r}")

    @property
    def anchor_wall_dt(self) -> datetime:
        with self._lock:
            return self._anchor_wall_dt

    @property
    def is_connected(self) -> bool:
        with self._lock:
            return self._connected

    @property
    def last_error(self) -> str:
        with self._lock:
            return self._last_error

    def pause(self) -> None:
        with self._lock:
            self._paused = True

    def resume(self) -> None:
        with self._lock:
            self._paused = False

    def restart(self) -> None:
        with self._lock:
            self._restart_requested = True
            self._paused = False
            self._anchor_wall_dt = self._explicit_anchor or datetime.now()
        self.frame_queue.clear()
        if self._ring_buffer is not None:
            self._ring_buffer.clear()
        if self._burst_gate is not None:
            self._burst_gate.reset()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        if self.source_type == "video" and not Path(str(self._capture_target)).exists():
            msg = f"Fichier vidéo introuvable : {self._capture_target}"
            with self._lock:
                self._last_error = msg
            raise FileNotFoundError(msg)
        self._stop_event.clear()
        with self._lock:
            self._anchor_wall_dt = self._explicit_anchor or datetime.now()
        self._thread = threading.Thread(
            target=self._run,
            name="chronolive-vision-capture",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        thread = self._thread
        self._thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=3.0)

    def playback_snapshot(self) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            recent = [ts for ts in self._capture_times if now - ts <= 1.0]
            return {
                "source_type": self.source_type,
                "source_label": self._source_label,
                "protocol_version": "opencv",
                "paused": self._paused,
                "loop": self.loop,
                "frame_index": self._frame_idx,
                "frame_count": self._frame_count,
                "video_fps": round(self._source_fps, 2),
                "capture_fps": float(len(recent)),
                "resolution": (
                    f"{self._resolution[0]} × {self._resolution[1]}"
                    if self._resolution[0] > 0 and self._resolution[1] > 0
                    else "—"
                ),
                "anchor_time": self._anchor_wall_dt.strftime("%H:%M:%S"),
            }

    def _run(self) -> None:
        try:
            import cv2  # noqa: PLC0415
        except ImportError as exc:
            with self._lock:
                self._last_error = f"OpenCV (cv2) indisponible : {exc}"
            self.frame_queue.mark_eof()
            return

        cap = cv2.VideoCapture(self._capture_target)
        if not cap.isOpened():
            with self._lock:
                self._last_error = f"Impossible d'ouvrir la source vidéo : {self._capture_target}"
                self._connected = False
            self.frame_queue.mark_eof()
            return

        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if fps <= 1.0 or fps > 240.0:
                fps = 24.0 if self.source_type == "video" else 30.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

            with self._lock:
                self._source_fps = fps
                self._frame_count = max(0, total_frames)
                self._resolution = (width, height)
                self._connected = True
                self._last_error = ""

            is_file = self.source_type == "video"
            frame_interval = 1.0 / fps
            next_deadline = time.monotonic()
            start_mono = time.monotonic()
            local_idx = 0

            while not self._stop_event.is_set():
                with self._lock:
                    paused = self._paused
                    restart = self._restart_requested
                    if restart:
                        self._restart_requested = False

                if restart and is_file:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    local_idx = 0
                    with self._lock:
                        self._frame_idx = 0
                    next_deadline = time.monotonic()

                if paused:
                    self._stop_event.wait(0.05)
                    next_deadline = time.monotonic()
                    continue

                ok, frame_bgr = cap.read()
                if not ok or frame_bgr is None:
                    if is_file and self.loop:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        local_idx = 0
                        with self._lock:
                            self._frame_idx = 0
                        next_deadline = time.monotonic()
                        continue
                    if is_file:
                        self.frame_queue.mark_eof()
                        break
                    self._stop_event.wait(0.05)
                    continue

                ts_s = (local_idx / fps) if is_file else (time.monotonic() - start_mono)
                with self._lock:
                    anchor = self._anchor_wall_dt
                    self._frame_idx = local_idx + 1
                    if width == 0 or height == 0:
                        height, width = frame_bgr.shape[:2]
                        self._resolution = (int(width), int(height))
                    now_m = time.monotonic()
                    self._capture_times.append(now_m)
                    while self._capture_times and now_m - self._capture_times[0] > 2.0:
                        self._capture_times.popleft()

                wall_dt = anchor + timedelta(seconds=float(ts_s))

                # Compact JPEG encoding when backed by LosslessBurstQueue / FrameRingBuffer
                # keeps 60 FPS replay memory under ~250 MB instead of gigabytes of raw BGR.
                if isinstance(self.frame_queue, LosslessBurstQueue) or self._ring_buffer is not None:
                    enc_ok, enc = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
                    jpeg_bytes = enc.tobytes() if enc_ok else None
                else:
                    jpeg_bytes = None

                if self._ring_buffer is not None and jpeg_bytes is not None:
                    self._ring_buffer.put(
                        local_idx,
                        float(ts_s),
                        wall_dt,
                        jpeg_bytes,
                        rotation=0,
                        frame_seq=local_idx,
                    )

                if isinstance(self.frame_queue, LosslessBurstQueue) and jpeg_bytes is not None:
                    pkt: Any = RawFramePacket(
                        frame_idx=local_idx,
                        timestamp_s=float(ts_s),
                        wall_dt=wall_dt,
                        jpeg_bytes=jpeg_bytes,
                        rotation=0,
                        frame_seq=local_idx,
                        protocol="opencv",
                        ts_synced=False,
                    )
                else:
                    pkt = FrameEnvelope(
                        frame_bgr=frame_bgr,
                        frame_idx=local_idx,
                        timestamp_s=float(ts_s),
                        wall_dt=wall_dt,
                        frame_seq=local_idx,
                        protocol="opencv",
                        ts_synced=False,
                    )

                if self._burst_gate is not None and not is_file:
                    self._burst_gate.submit(pkt, self.frame_queue, frame_bgr_hint=frame_bgr)
                else:
                    self.frame_queue.put_drop_oldest(pkt)

                local_idx += 1

                if is_file and self.pace_realtime:
                    next_deadline += frame_interval
                    sleep_for = next_deadline - time.monotonic()
                    if sleep_for > 0:
                        self._stop_event.wait(sleep_for)
                    elif sleep_for < -0.5:
                        next_deadline = time.monotonic()
        except Exception as exc:
            with self._lock:
                self._last_error = f"Erreur de capture vidéo : {exc}"
            self.frame_queue.mark_eof()
        finally:
            cap.release()
            with self._lock:
                self._connected = False


class AndroidWebSocketSource:
    """WebSocket receiver supporting both ``CL2`` (hardware timestamps + RTT sync) & legacy ``CL`` v1."""

    def __init__(
        self,
        frame_queue: Any,
        *,
        host: str = "0.0.0.0",
        port: int = 8765,
        path: str = CAMERA_PATH,
        anchor_wall_dt: Optional[datetime] = None,
        burst_gate: Optional[MotionBurstGate] = None,
        ring_buffer: Optional[FrameRingBuffer] = None,
        clock_sync: Optional[ClockSyncTracker] = None,
    ) -> None:
        self.frame_queue = frame_queue
        self.host = host
        self.port = int(port)
        self.path = path
        self._explicit_anchor = anchor_wall_dt
        self._anchor_wall_dt = anchor_wall_dt or datetime.now()
        self._burst_gate = burst_gate
        self._ring_buffer = ring_buffer
        self.clock_sync = clock_sync if clock_sync is not None else ClockSyncTracker()

        self._lock = threading.Lock()
        self._stop_requested = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._decode_thread: Optional[threading.Thread] = None
        self._raw_packets: deque[tuple[int, bytes, float, datetime, Optional[int], str, bool]] = deque()
        self._raw_cond = threading.Condition()
        self._loop: Any = None
        self._stop_async: Any = None

        self._connected = False
        self._client_connected = False
        self._last_error = ""
        self._frame_idx = 0
        self._invalid_messages = 0
        self._protocol_version = "CL"
        self._first_sensor_ts_ns: Optional[int] = None
        self._resolution = (0, 0)
        self._capture_times: deque[float] = deque()

    @property
    def anchor_wall_dt(self) -> datetime:
        with self._lock:
            return self._anchor_wall_dt

    @property
    def is_connected(self) -> bool:
        with self._lock:
            return self._connected

    @property
    def last_error(self) -> str:
        with self._lock:
            return self._last_error

    @property
    def _use_raw_packet_mode(self) -> bool:
        return isinstance(self.frame_queue, LosslessBurstQueue)

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_requested.clear()
        with self._lock:
            self._anchor_wall_dt = self._explicit_anchor or datetime.now()
            self._last_error = ""

        if not self._use_raw_packet_mode:
            self._decode_thread = threading.Thread(
                target=self._decode_loop,
                name="chronolive-camera-ws-decode",
                daemon=True,
            )
            self._decode_thread.start()

        self._thread = threading.Thread(
            target=self._thread_main,
            name="chronolive-camera-ws",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_requested.set()
        with self._raw_cond:
            self._raw_cond.notify_all()
        loop = self._loop
        stop_async = self._stop_async
        if loop is not None and stop_async is not None and loop.is_running():
            try:
                loop.call_soon_threadsafe(stop_async.set)
            except RuntimeError:
                pass
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        if self._decode_thread is not None and self._decode_thread.is_alive():
            self._decode_thread.join(timeout=2.0)

    def playback_snapshot(self) -> dict[str, Any]:
        now = time.monotonic()
        sync_snap = self.clock_sync.snapshot()
        with self._lock:
            recent = [ts for ts in self._capture_times if now - ts <= 1.0]
            return {
                "source_type": "camera_ws",
                "source_label": f"Caméra S24 (ws://{self.host}:{self.port}{self.path})",
                "protocol_version": self._protocol_version,
                "clock_sync": sync_snap,
                "paused": False,
                "loop": False,
                "frame_index": self._frame_idx,
                "frame_count": 0,
                "video_fps": 0.0,
                "capture_fps": float(len(recent)),
                "invalid_messages": self._invalid_messages,
                "resolution": (
                    f"{self._resolution[0]} × {self._resolution[1]}"
                    if self._resolution[0] > 0 and self._resolution[1] > 0
                    else "—"
                ),
                "anchor_time": self._anchor_wall_dt.strftime("%H:%M:%S"),
            }

    def _decode_loop(self) -> None:
        """Legacy drop-oldest JPEG decode thread when backed by ``BoundedDropOldestQueue``."""
        while not self._stop_requested.is_set():
            with self._raw_cond:
                while not self._raw_packets and not self._stop_requested.is_set():
                    self._raw_cond.wait(timeout=0.2)
                if not self._raw_packets:
                    continue
                rotation, jpeg_bytes, ts_s, wall_dt, frame_seq, proto, synced = self._raw_packets.popleft()

            try:
                frame_bgr = _decode_and_rotate_jpeg(jpeg_bytes, rotation)
            except Exception as exc:
                with self._lock:
                    self._last_error = f"Décodage JPEG impossible : {exc}"
                continue
            if frame_bgr is None:
                continue

            h, w = frame_bgr.shape[:2]
            with self._lock:
                frame_idx = self._frame_idx
                self._frame_idx += 1
                self._resolution = (int(w), int(h))

            self.frame_queue.put_drop_oldest(
                FrameEnvelope(
                    frame_bgr=frame_bgr,
                    frame_idx=frame_idx,
                    timestamp_s=ts_s,
                    wall_dt=wall_dt,
                    frame_seq=frame_seq,
                    protocol=proto,
                    ts_synced=synced,
                )
            )

    def _thread_main(self) -> None:
        try:
            asyncio.run(self._server_main())
        except Exception as exc:
            with self._lock:
                self._last_error = f"Serveur WebSocket caméra : {exc}"

    async def _server_main(self) -> None:
        from websockets.asyncio.server import serve  # noqa: PLC0415

        self._loop = asyncio.get_running_loop()
        self._stop_async = asyncio.Event()
        async with serve(
            self._handler,
            self.host,
            self.port,
            max_size=CAMERA_MAX_MESSAGE_BYTES,
            max_queue=64,
            compression=None,
        ):
            if self._stop_requested.is_set():
                self._stop_async.set()
            await self._stop_async.wait()

    async def _handle_text_message(self, websocket: Any, text: str) -> None:
        recv_ns = time.monotonic_ns()
        try:
            msg = json.loads(text)
        except (ValueError, TypeError):
            with self._lock:
                self._invalid_messages += 1
            return
        if not isinstance(msg, dict):
            return

        msg_type = str(msg.get("type", "")).strip().lower()
        if msg_type == "sync_ping":
            client_mono_ns = msg.get("client_mono_ns")
            if client_mono_ns is None:
                return
            pong = self.clock_sync.build_sync_pong(int(client_mono_ns), server_recv_ns=recv_ns)
            await websocket.send(json.dumps(pong))
        elif msg_type == "sync_report":
            rtt_ns = msg.get("rtt_ns")
            offset_ns = msg.get("offset_ns")
            if rtt_ns is not None and offset_ns is not None:
                self.clock_sync.record_sample(int(rtt_ns), int(offset_ns), server_mono_ns=recv_ns)

    async def _handler(self, websocket: Any) -> None:
        request = getattr(websocket, "request", None)
        request_path = str(getattr(request, "path", self.path)).split("?", 1)[0]
        if request_path != self.path:
            with self._lock:
                self._invalid_messages += 1
            await websocket.close(code=1008, reason="Expected /camera")
            return

        if self._client_connected:
            await websocket.close(code=1013, reason="Une caméra est déjà connectée")
            return

        self._client_connected = True
        start_mono = time.monotonic()
        self.clock_sync.reset()
        with self._lock:
            self._connected = True
            self._last_error = ""
            self._first_sensor_ts_ns = None
            if self._explicit_anchor is None:
                self._anchor_wall_dt = datetime.now()
            anchor = self._anchor_wall_dt

        try:
            async for message in websocket:
                if isinstance(message, str):
                    await self._handle_text_message(websocket, message)
                    continue

                parsed, err = parse_camera_packet(message)
                if err is not None or parsed is None:
                    with self._lock:
                        self._invalid_messages += 1
                    continue

                now_mono = time.monotonic()
                fallback_ts_s = now_mono - start_mono
                fallback_wall_dt = anchor + timedelta(seconds=float(fallback_ts_s))

                ts_synced = False
                if parsed.protocol == "CL2" and parsed.sensor_ts_ns is not None and parsed.sensor_ts_ns > 0:
                    with self._lock:
                        if self._first_sensor_ts_ns is None:
                            self._first_sensor_ts_ns = parsed.sensor_ts_ns
                        base_sensor = self._first_sensor_ts_ns
                        self._protocol_version = "CL2"
                    # Hardware-exact relative dt immune to Wi-Fi burst jitter.
                    hw_dt_s = float(parsed.sensor_ts_ns - base_sensor) / 1_000_000_000.0
                    ts_s = hw_dt_s if (0.0 <= hw_dt_s <= 86400.0) else fallback_ts_s
                    wall_dt, ts_synced = self.clock_sync.sensor_ts_to_wall_dt(
                        parsed.sensor_ts_ns,
                        fallback_wall_dt=anchor + timedelta(seconds=float(ts_s)),
                    )
                else:
                    with self._lock:
                        self._protocol_version = parsed.protocol
                    ts_s = fallback_ts_s
                    wall_dt = fallback_wall_dt

                with self._lock:
                    self._capture_times.append(now_mono)
                    while self._capture_times and now_mono - self._capture_times[0] > 2.0:
                        self._capture_times.popleft()

                if self._use_raw_packet_mode:
                    with self._lock:
                        fid = self._frame_idx
                        self._frame_idx += 1

                    if self._ring_buffer is not None:
                        self._ring_buffer.put(
                            fid,
                            float(ts_s),
                            wall_dt,
                            parsed.jpeg_bytes,
                            rotation=parsed.rotation,
                            frame_seq=parsed.frame_seq,
                        )

                    pkt = RawFramePacket(
                        frame_idx=fid,
                        timestamp_s=float(ts_s),
                        wall_dt=wall_dt,
                        jpeg_bytes=parsed.jpeg_bytes,
                        rotation=parsed.rotation,
                        frame_seq=parsed.frame_seq,
                        protocol=parsed.protocol,
                        ts_synced=ts_synced,
                    )
                    if self._burst_gate is not None:
                        self._burst_gate.submit(pkt, self.frame_queue)
                    else:
                        self.frame_queue.put_packet(pkt)
                else:
                    with self._raw_cond:
                        while len(self._raw_packets) >= self.frame_queue.maxsize:
                            self._raw_packets.popleft()
                        self._raw_packets.append(
                            (
                                parsed.rotation,
                                parsed.jpeg_bytes,
                                float(ts_s),
                                wall_dt,
                                parsed.frame_seq,
                                parsed.protocol,
                                ts_synced,
                            )
                        )
                        self._raw_cond.notify()
        except Exception as exc:
            if not self._stop_requested.is_set():
                with self._lock:
                    self._last_error = f"Connexion caméra interrompue : {exc}"
        finally:
            self._client_connected = False
            with self._lock:
                self._connected = False
