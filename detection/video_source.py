"""Local video file and webcam replay source compatible with CameraReceiver interface."""

from __future__ import annotations

import queue
import threading
import time
from pathlib import Path
from typing import Optional

import cv2

from buffer_frames import FrameBuffer, FramePacket
from camera_receiver import ReceiverMetrics


class ReplayVideoSource:
    """Feeds frames from a local video file or webcam into ``FrameBuffer``.

    Mirrors ``CameraReceiver``'s public attributes (``metrics``,
    ``connection_events``, ``last_disconnect_ns``, ``notify_burst_started``,
    ``start``, ``stop``) so the detection pipeline processes offline test clips
    and webcams identically to live Samsung S24 WebSocket frames.
    """

    def __init__(
        self,
        frame_buffer: FrameBuffer,
        source: str | int,
        *,
        loop: bool = True,
        speed: float = 1.0,
        jpeg_quality: int = 85,
    ) -> None:
        self.frame_buffer = frame_buffer
        self.source = source
        self.loop = bool(loop)
        self.speed = max(0.1, float(speed))
        self.jpeg_quality = max(30, min(100, int(jpeg_quality)))

        self.metrics = ReceiverMetrics()
        self.connection_events: queue.Queue[tuple[bool, int]] = queue.Queue()
        self.last_disconnect_ns: Optional[int] = None

        self._is_webcam = isinstance(source, int) or (
            isinstance(source, str) and source.strip().isdigit()
        )
        self._capture_target: int | str = (
            int(str(source).strip()) if self._is_webcam else str(source)
        )
        self._source_label = (
            f"Webcam ({self._capture_target})"
            if self._is_webcam
            else Path(str(source)).name
        )

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._paused = False
        self._restart_requested = False
        self._thread: Optional[threading.Thread] = None
        self._next_sequence = 0
        self._frame_index = 0
        self._frame_count = 0
        self._video_fps = 30.0

    def notify_burst_started(self) -> None:
        """No-op compatibility hook matching ``CameraReceiver``."""
        return None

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

    @property
    def is_paused(self) -> bool:
        with self._lock:
            return self._paused

    def playback_snapshot(self) -> dict[str, object]:
        with self._lock:
            return {
                "source_type": "webcam" if self._is_webcam else "video",
                "source_label": self._source_label,
                "paused": self._paused,
                "loop": self.loop,
                "frame_index": self._frame_index,
                "frame_count": self._frame_count,
                "video_fps": self._video_fps,
            }

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        if not self._is_webcam and not Path(str(self._capture_target)).exists():
            raise FileNotFoundError(
                f"Fichier vidéo introuvable : {self._capture_target}"
            )
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="chronolive-video-replay",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self.frame_buffer.wake_all()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=3.0)

    def _run_loop(self) -> None:
        cap = cv2.VideoCapture(self._capture_target)
        if not cap.isOpened():
            self.metrics.set_error(
                f"Impossible d'ouvrir la source vidéo : {self._capture_target}"
            )
            return

        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if fps <= 1.0 or fps > 240.0:
                fps = 30.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            with self._lock:
                self._video_fps = fps
                self._frame_count = max(0, total_frames)

            self.metrics.set_connected(True)
            self.metrics.set_error("")
            self.connection_events.put((True, time.monotonic_ns()))

            frame_interval = 1.0 / (fps * self.speed)
            next_deadline = time.monotonic()
            encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality]

            while not self._stop_event.is_set():
                with self._lock:
                    paused = self._paused
                    restart = self._restart_requested
                    if restart:
                        self._restart_requested = False

                if restart and not self._is_webcam:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    with self._lock:
                        self._frame_index = 0
                    next_deadline = time.monotonic()

                if paused:
                    self._stop_event.wait(0.05)
                    next_deadline = time.monotonic()
                    continue

                ok, frame = cap.read()
                if not ok or frame is None:
                    if not self._is_webcam and self.loop:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        with self._lock:
                            self._frame_index = 0
                        next_deadline = time.monotonic()
                        continue
                    break

                encoded_ok, encoded = cv2.imencode(".jpg", frame, encode_params)
                if encoded_ok:
                    jpeg_bytes = encoded.tobytes()
                    wall_ns = time.time_ns()
                    mono_ns = time.monotonic_ns()
                    packet = FramePacket(
                        sequence_id=self._next_sequence,
                        received_monotonic_ns=mono_ns,
                        received_wall_time_ns=wall_ns,
                        rotation_degrees=0,
                        jpeg_bytes=jpeg_bytes,
                    )
                    self._next_sequence += 1
                    with self._lock:
                        self._frame_index += 1
                    self.metrics.record_frame(len(jpeg_bytes), wall_ns)
                    self.frame_buffer.push(packet)

                if not self._is_webcam:
                    next_deadline += frame_interval
                    sleep_for = next_deadline - time.monotonic()
                    if sleep_for > 0:
                        self._stop_event.wait(sleep_for)
                    elif sleep_for < -0.5:
                        next_deadline = time.monotonic()
        except Exception as exc:
            self.metrics.set_error(f"Lecture vidéo interrompue : {exc}")
        finally:
            cap.release()
            if self.metrics.set_connected(False):
                self.connection_events.put((False, time.monotonic_ns()))
