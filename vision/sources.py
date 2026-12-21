"""Non-blocking frame sources and bounded drop-oldest queue for live vision streaming.

All OpenCV, NumPy, and websockets imports are strictly lazy so importing this
module never pulls heavy CV or network libraries at Flask startup.
"""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
import threading
import time
from typing import Any, Optional

from vision.types import resolve_video_path

CAMERA_PROTOCOL_MAGIC = b"CL"
CAMERA_MAX_MESSAGE_BYTES = 16 * 1024 * 1024
CAMERA_PATH = "/camera"


def decode_rotation_byte(raw_value: int) -> Optional[int]:
    """Decode the Android Camera2 signed-byte rotation angle.

    Java stores the angle in a signed byte, so 270 is sent modulo 256 as 14.
    """
    if raw_value == 14:
        return 270
    if raw_value in (0, 90, 180):
        return raw_value
    return None


def parse_android_camera_packet(
    message: Any,
) -> tuple[Optional[int], Optional[bytes], Optional[str]]:
    """Validate and split a raw Android S24 WebSocket packet.

    Protocol: ``b"CL" + <1-byte rotation> + <JPEG payload>``.
    Returns ``(rotation_degrees, jpeg_bytes, error_reason)``.
    """
    if not isinstance(message, (bytes, bytearray, memoryview)):
        return None, None, "message_non_binaire"
    raw = bytes(message)
    if len(raw) < 4:
        return None, None, "message_trop_court"
    if raw[:2] != CAMERA_PROTOCOL_MAGIC:
        return None, None, "signature_CL_absente"
    rotation = decode_rotation_byte(raw[2])
    if rotation is None:
        return None, None, "rotation_invalide"
    jpeg = raw[3:]
    if not jpeg:
        return None, None, "jpeg_vide"
    return rotation, jpeg, None


@dataclass
class FrameEnvelope:
    """Single decoded BGR frame carrying monotonic index, stream timestamp, and wall clock."""

    frame_bgr: Any
    frame_idx: int
    timestamp_s: float
    wall_dt: datetime


class BoundedDropOldestQueue:
    """Thread-safe bounded FIFO queue that drops the oldest unread item when full.

    Producers (camera capture / WebSocket receive) never block on slow inference.
    """

    def __init__(self, maxsize: int = 4) -> None:
        self.maxsize = max(1, int(maxsize))
        self._deque: deque[FrameEnvelope] = deque()
        self._cond = threading.Condition()
        self._dropped_count = 0
        self._eof = False
        self._closed = False

    def put_drop_oldest(self, item: FrameEnvelope) -> bool:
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

    def get(self, timeout: float = 0.25) -> Optional[FrameEnvelope]:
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
    def dropped_count(self) -> int:
        with self._cond:
            return self._dropped_count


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
        frame_queue: BoundedDropOldestQueue,
        source_type: str,
        source_value: str | int,
        *,
        loop: bool = False,
        pace_realtime: bool = True,
        anchor_wall_dt: Optional[datetime] = None,
    ) -> None:
        self.frame_queue = frame_queue
        self.source_type = source_type.strip().lower()
        self.source_value = source_value
        self.loop = bool(loop)
        self.pace_realtime = bool(pace_realtime)
        self._explicit_anchor = anchor_wall_dt
        self._anchor_wall_dt = anchor_wall_dt or datetime.now()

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
                    # Live stream glitch: brief backoff then retry reading.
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
                env = FrameEnvelope(
                    frame_bgr=frame_bgr,
                    frame_idx=local_idx,
                    timestamp_s=float(ts_s),
                    wall_dt=wall_dt,
                )
                self.frame_queue.put_drop_oldest(env)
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
    """WebSocket receiver for the Android S24 Camera2 binary protocol (``CL`` + rot + JPEG)."""

    def __init__(
        self,
        frame_queue: BoundedDropOldestQueue,
        *,
        host: str = "0.0.0.0",
        port: int = 8765,
        path: str = CAMERA_PATH,
        anchor_wall_dt: Optional[datetime] = None,
    ) -> None:
        self.frame_queue = frame_queue
        self.host = host
        self.port = int(port)
        self.path = path
        self._explicit_anchor = anchor_wall_dt
        self._anchor_wall_dt = anchor_wall_dt or datetime.now()

        self._lock = threading.Lock()
        self._stop_requested = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._decode_thread: Optional[threading.Thread] = None
        self._raw_packets: deque[tuple[int, bytes, float, datetime]] = deque()
        self._raw_cond = threading.Condition()
        self._loop: Any = None
        self._stop_async: Any = None

        self._connected = False
        self._client_connected = False
        self._last_error = ""
        self._frame_idx = 0
        self._invalid_messages = 0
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

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_requested.clear()
        with self._lock:
            self._anchor_wall_dt = self._explicit_anchor or datetime.now()
            self._last_error = ""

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
        with self._lock:
            recent = [ts for ts in self._capture_times if now - ts <= 1.0]
            return {
                "source_type": "camera_ws",
                "source_label": f"Caméra S24 (ws://{self.host}:{self.port}{self.path})",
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
        """Decode JPEG frames off the asyncio event loop so WebSocket reception never stalls."""
        while not self._stop_requested.is_set():
            with self._raw_cond:
                while not self._raw_packets and not self._stop_requested.is_set():
                    self._raw_cond.wait(timeout=0.2)
                if not self._raw_packets:
                    continue
                rotation, jpeg_bytes, ts_s, wall_dt = self._raw_packets.popleft()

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
            max_queue=16,
            compression=None,
        ):
            if self._stop_requested.is_set():
                self._stop_async.set()
            await self._stop_async.wait()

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
        with self._lock:
            self._connected = True
            self._last_error = ""
            if self._explicit_anchor is None:
                self._anchor_wall_dt = datetime.now()
            anchor = self._anchor_wall_dt

        try:
            async for message in websocket:
                rotation, jpeg_bytes, err = parse_android_camera_packet(message)
                if err is not None or rotation is None or jpeg_bytes is None:
                    with self._lock:
                        self._invalid_messages += 1
                    continue

                now_mono = time.monotonic()
                ts_s = now_mono - start_mono
                wall_dt = anchor + timedelta(seconds=float(ts_s))
                with self._lock:
                    self._capture_times.append(now_mono)
                    while self._capture_times and now_mono - self._capture_times[0] > 2.0:
                        self._capture_times.popleft()

                with self._raw_cond:
                    # Keep only the freshest raw JPEG packets so decode never builds backlog.
                    while len(self._raw_packets) >= self.frame_queue.maxsize:
                        self._raw_packets.popleft()
                    self._raw_packets.append((rotation, jpeg_bytes, ts_s, wall_dt))
                    self._raw_cond.notify()
        except Exception as exc:
            if not self._stop_requested.is_set():
                with self._lock:
                    self._last_error = f"Connexion caméra interrompue : {exc}"
        finally:
            self._client_connected = False
            with self._lock:
                self._connected = False
