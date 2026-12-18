"""Réception WebSocket des JPEG de l'application Camera2 Android."""

from __future__ import annotations

import asyncio
import queue
import threading
import time
from collections import deque
from typing import Optional

from websockets.asyncio.server import serve

from buffer_frames import FrameBuffer, FramePacket
from config_detection import (
    CAMERA_HOST,
    CAMERA_MAX_MESSAGE_BYTES,
    CAMERA_PATH,
    CAMERA_PORT,
    CAMERA_PROTOCOL_MAGIC,
    RECONNECT_TIMEOUT_SECONDS,
)


def decode_rotation_byte(raw_value: int) -> Optional[int]:
    """Décode la rotation du protocole Android actuel.

    Java stocke l'angle dans un byte. La valeur 270 est donc envoyée modulo
    256, soit 14 ; on la restaure ici sans modifier l'application Android.
    """

    if raw_value == 14:
        return 270
    if raw_value in (0, 90, 180):
        return raw_value
    return None


class ReceiverMetrics:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._valid_timestamps = deque()
        self.frames_received = 0
        self.bytes_received = 0
        self.invalid_messages = 0
        self.invalid_reasons = {}
        self.connected = False
        self.connections = 0
        self.last_error = ""
        self.last_frame_wall_time_ns: Optional[int] = None

    def record_frame(self, size_bytes: int, wall_time_ns: int) -> None:
        now = time.monotonic()
        with self._lock:
            self.frames_received += 1
            self.bytes_received += size_bytes
            self.last_frame_wall_time_ns = wall_time_ns
            self._valid_timestamps.append(now)
            while self._valid_timestamps and now - self._valid_timestamps[0] > 2.0:
                self._valid_timestamps.popleft()

    def record_invalid(self, reason: str) -> None:
        with self._lock:
            self.invalid_messages += 1
            self.invalid_reasons[reason] = self.invalid_reasons.get(reason, 0) + 1

    def set_connected(self, connected: bool) -> bool:
        """Met à jour l’état et indique si une transition a eu lieu."""

        with self._lock:
            if self.connected == connected:
                return False
            if connected:
                self.connections += 1
            self.connected = connected
            return True

    def set_error(self, message: str) -> None:
        with self._lock:
            self.last_error = message

    def snapshot(self) -> dict[str, object]:
        now = time.monotonic()
        with self._lock:
            recent = [stamp for stamp in self._valid_timestamps if now - stamp <= 1.0]
            return {
                "camera_connected": self.connected,
                "camera_connections": self.connections,
                "received_frames_total": self.frames_received,
                "received_bytes_total": self.bytes_received,
                "received_mib_total": self.bytes_received / (1024 * 1024),
                "received_fps": float(len(recent)),
                "invalid_messages": self.invalid_messages,
                "invalid_reasons": dict(self.invalid_reasons),
                "receiver_error": self.last_error,
                "last_frame_wall_time_ns": self.last_frame_wall_time_ns,
            }


class CameraReceiver:
    """Le callback de réception ne décode pas les images et ne lance pas YOLO."""

    def __init__(
        self,
        frame_buffer: FrameBuffer,
        host: str = CAMERA_HOST,
        port: int = CAMERA_PORT,
        path: str = CAMERA_PATH,
        max_message_bytes: int = CAMERA_MAX_MESSAGE_BYTES,
    ) -> None:
        self.frame_buffer = frame_buffer
        self.host = host
        self.port = int(port)
        self.path = path
        self.max_message_bytes = int(max_message_bytes)
        self.metrics = ReceiverMetrics()
        self.connection_events: queue.Queue[tuple[bool, int]] = queue.Queue()
        self._thread = None
        self._loop = None
        self._stop_async = None
        self._stop_requested = threading.Event()
        self._next_sequence = 0
        self._client_connected = False
        self._connection_lock = threading.Lock()
        self._last_disconnect_ns: Optional[int] = None
        self._reconnect_timer: Optional[threading.Timer] = None

    @property
    def last_disconnect_ns(self) -> Optional[int]:
        with self._connection_lock:
            return self._last_disconnect_ns

    def _cancel_reconnect_timer_locked(self) -> None:
        timer = self._reconnect_timer
        self._reconnect_timer = None
        if timer is not None:
            timer.cancel()

    def _schedule_reconnect_timer_locked(self, disconnect_ns: int) -> None:
        self._cancel_reconnect_timer_locked()
        deadline_ns = disconnect_ns + int(
            RECONNECT_TIMEOUT_SECONDS * 1_000_000_000
        )
        delay_seconds = max(
            0.0,
            (deadline_ns - time.monotonic_ns()) / 1_000_000_000,
        )
        timer = threading.Timer(
            delay_seconds,
            self._on_reconnect_timeout,
            args=(disconnect_ns, deadline_ns),
        )
        timer.name = "chronolive-reconnect-timeout"
        timer.daemon = True
        self._reconnect_timer = timer
        timer.start()

    def _on_reconnect_timeout(self, disconnect_ns: int, deadline_ns: int) -> None:
        with self._connection_lock:
            if self._last_disconnect_ns != disconnect_ns:
                return
            if self.metrics.snapshot()["camera_connected"]:
                return
            if time.monotonic_ns() < deadline_ns:
                return
            self._reconnect_timer = None

        if self.frame_buffer.has_burst:
            self.frame_buffer.stop_burst_accepting(
                "Délai de reconnexion expiré pendant le burst"
            )
            print("Délai de reconnexion expiré : burst marqué incomplet")

    def notify_burst_started(self) -> None:
        """Démarre aussi le délai si le flux s'est interrompu avant le déclenchement."""

        with self._connection_lock:
            connected = bool(self.metrics.snapshot()["camera_connected"])
            disconnect_ns = self._last_disconnect_ns
            if not connected and disconnect_ns is not None:
                self._schedule_reconnect_timer_locked(disconnect_ns)

    def _set_connection_state(self, connected: bool) -> None:
        timestamp_ns = time.monotonic_ns()
        changed = self.metrics.set_connected(connected)
        late_reconnection = False
        with self._connection_lock:
            if connected:
                previous_disconnect_ns = self._last_disconnect_ns
                if previous_disconnect_ns is not None:
                    reconnect_deadline_ns = (
                        previous_disconnect_ns
                        + int(RECONNECT_TIMEOUT_SECONDS * 1_000_000_000)
                    )
                    late_reconnection = timestamp_ns > reconnect_deadline_ns
                self._cancel_reconnect_timer_locked()
                self._last_disconnect_ns = None
            elif changed:
                self._last_disconnect_ns = timestamp_ns
                if self.frame_buffer.has_burst:
                    self._schedule_reconnect_timer_locked(timestamp_ns)

        # Appliquer l'expiration avant que le gestionnaire WebSocket accepte la
        # première image d'une reconnexion tardive.
        if late_reconnection and self.frame_buffer.has_burst:
            self.frame_buffer.stop_burst_accepting(
                "Délai de reconnexion expiré pendant le burst"
            )
        if changed:
            self.connection_events.put((connected, timestamp_ns))

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_requested.clear()
        self._thread = threading.Thread(
            target=self._thread_main,
            name="chronolive-camera-ws",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_requested.set()
        with self._connection_lock:
            self._cancel_reconnect_timer_locked()
        loop = self._loop
        stop_async = self._stop_async
        if loop is not None and stop_async is not None and loop.is_running():
            loop.call_soon_threadsafe(stop_async.set)
        self.frame_buffer.wake_all()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=3.0)

    def _thread_main(self) -> None:
        try:
            asyncio.run(self._server_main())
        except Exception as exc:
            message = f"Serveur WebSocket : {exc}"
            self.metrics.set_error(message)
            print(message)

    async def _server_main(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._stop_async = asyncio.Event()
        print(
            f"ChronoLive caméra : ws://{self.host}:{self.port}{self.path}"
        )
        async with serve(
            self._handler,
            self.host,
            self.port,
            max_size=self.max_message_bytes,
            max_queue=16,
            compression=None,
        ):
            if self._stop_requested.is_set():
                self._stop_async.set()
            await self._stop_async.wait()

    async def _handler(self, websocket) -> None:
        request = getattr(websocket, "request", None)
        request_path = getattr(request, "path", self.path)
        request_path = request_path.split("?", 1)[0]
        if request_path != self.path:
            self.metrics.record_invalid("chemin_websocket_invalide")
            await websocket.close(code=1008, reason="Expected /camera")
            return

        if self._client_connected:
            await websocket.close(code=1013, reason="Une caméra est déjà connectée")
            return

        self._client_connected = True
        self._set_connection_state(True)
        self.metrics.set_error("")
        print(f"Caméra connectée : {websocket.remote_address}")
        try:
            async for message in websocket:
                if not isinstance(message, bytes):
                    self.metrics.record_invalid("message_non_binaire")
                    continue
                if len(message) < 4:
                    self.metrics.record_invalid("message_trop_court")
                    continue
                if message[:2] != CAMERA_PROTOCOL_MAGIC:
                    self.metrics.record_invalid("signature_CL_absente")
                    continue

                rotation_degrees = decode_rotation_byte(message[2])
                if rotation_degrees is None:
                    self.metrics.record_invalid("rotation_invalide")
                    continue

                # Une vue évite de recopier chaque JPEG en mémoire : le paquet
                # conservé garde une référence au message WebSocket d'origine.
                jpeg_bytes = memoryview(message)[3:]
                if not jpeg_bytes:
                    self.metrics.record_invalid("jpeg_vide")
                    continue

                wall_time_ns = time.time_ns()
                packet = FramePacket(
                    sequence_id=self._next_sequence,
                    received_monotonic_ns=time.monotonic_ns(),
                    received_wall_time_ns=wall_time_ns,
                    rotation_degrees=rotation_degrees,
                    jpeg_bytes=jpeg_bytes,
                )
                self._next_sequence += 1
                self.metrics.record_frame(len(message), wall_time_ns)
                self.frame_buffer.push(packet)
        except Exception as exc:
            # Fermeture de socket, déconnexion du téléphone ou erreur serveur.
            if not self._stop_requested.is_set():
                message = f"Connexion caméra interrompue : {exc}"
                self.metrics.set_error(message)
                print(message)
        finally:
            self._set_connection_state(False)
            self._client_connected = False
            print("Caméra déconnectée")
