"""Zero-dependency localhost HTTP/MJPEG/SSE bridge for ChronoLive web tracking."""

from __future__ import annotations

import json
import os
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import TYPE_CHECKING, Any, Optional

import cv2

from config_detection import BRIDGE_HOST, BRIDGE_PORT, MJPEG_MAX_FPS, MJPEG_QUALITY

if TYPE_CHECKING:
    from detection_coureur import DetectionApplication


class _QuietThreadingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class DetectionWebBridge:
    """Exposes live detection telemetry, SSE updates, MJPEG streams, and crops over localhost."""

    def __init__(
        self,
        application: "DetectionApplication",
        *,
        host: str = BRIDGE_HOST,
        port: int = BRIDGE_PORT,
    ) -> None:
        self.application = application
        self.host = host
        self.port = int(port)
        self._server: Optional[_QuietThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._bound_port = self.port

    @property
    def bound_port(self) -> int:
        return self._bound_port

    def start(self) -> None:
        if self._server is not None:
            return
        self._stop_event.clear()
        bridge = self

        class BridgeHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return None

            def _send_json(self, payload: Any, status: int = 200) -> None:
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def _read_json_body(self) -> dict[str, Any]:
                try:
                    content_length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    return {}
                if content_length <= 0 or content_length > 1024 * 1024:
                    return {}
                raw = self.rfile.read(content_length)
                try:
                    data = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, ValueError):
                    return {}
                return data if isinstance(data, dict) else {}

            def do_GET(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0]

                if path == "/api/health":
                    self._send_json({"ok": True, "pid": os.getpid()})
                    return

                if path == "/api/state":
                    self._send_json(bridge.application.web_state_snapshot())
                    return

                if path == "/api/events":
                    self._handle_sse()
                    return

                if path == "/stream/annotated.mjpg":
                    self._handle_mjpeg(annotated=True)
                    return

                if path == "/stream/raw.mjpg":
                    self._handle_mjpeg(annotated=False)
                    return

                if path.startswith("/api/tracks/") and path.endswith("/crop.jpg"):
                    track_part = path[len("/api/tracks/") : -len("/crop.jpg")]
                    try:
                        track_id = int(track_part)
                    except ValueError:
                        self._send_json({"error": "Invalid track id"}, status=400)
                        return
                    jpeg = bridge.application.get_track_crop_jpeg(track_id)
                    if jpeg is None:
                        self._send_json({"error": "Crop unavailable"}, status=404)
                        return
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(jpeg)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(jpeg)
                    return

                self._send_json({"error": "Not found"}, status=404)

            def do_POST(self) -> None:  # noqa: N802
                path = self.path.split("?", 1)[0]
                payload = self._read_json_body()

                if path == "/api/config":
                    try:
                        config = bridge.application.update_runtime_config(payload)
                    except ValueError as exc:
                        self._send_json({"ok": False, "error": str(exc)}, status=400)
                        return
                    self._send_json({"ok": True, "config": config})
                    return

                if path == "/api/playback":
                    action = str(payload.get("action", "")).strip().lower()
                    result = bridge.application.control_playback(action)
                    status = 200 if result.get("ok") else 400
                    self._send_json(result, status=status)
                    return

                self._send_json({"error": "Not found"}, status=404)

            def _handle_sse(self) -> None:
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()

                try:
                    while not bridge._stop_event.is_set():
                        state = bridge.application.web_state_snapshot()
                        line = f"data: {json.dumps(state, ensure_ascii=False)}\n\n"
                        self.wfile.write(line.encode("utf-8"))
                        self.wfile.flush()
                        bridge._stop_event.wait(0.25)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return

            def _handle_mjpeg(self, *, annotated: bool) -> None:
                self.send_response(HTTPStatus.OK)
                self.send_header(
                    "Content-Type",
                    "multipart/x-mixed-replace; boundary=frame",
                )
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "close")
                self.end_headers()

                interval = 1.0 / max(1.0, MJPEG_MAX_FPS)
                encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), MJPEG_QUALITY]
                last_seq = -1

                try:
                    while not bridge._stop_event.is_set():
                        display_frame = bridge.application.display_slot.latest()
                        if display_frame is None or display_frame.sequence_id == last_seq:
                            bridge._stop_event.wait(0.025)
                            continue

                        last_seq = display_frame.sequence_id
                        image = (
                            display_frame.annotated_bgr
                            if annotated
                            else display_frame.original_bgr
                        )
                        ok, encoded = cv2.imencode(".jpg", image, encode_params)
                        if not ok:
                            continue
                        jpg_bytes = encoded.tobytes()
                        header = (
                            b"--frame\r\n"
                            b"Content-Type: image/jpeg\r\n"
                            + f"Content-Length: {len(jpg_bytes)}\r\n\r\n".encode("ascii")
                        )
                        self.wfile.write(header)
                        self.wfile.write(jpg_bytes)
                        self.wfile.write(b"\r\n")
                        self.wfile.flush()
                        bridge._stop_event.wait(interval)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return

        server = _QuietThreadingHTTPServer((self.host, self.port), BridgeHandler)
        self._server = server
        self._bound_port = int(server.server_address[1])
        self._thread = threading.Thread(
            target=server.serve_forever,
            name="chronolive-detection-bridge",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        server = self._server
        self._server = None
        if server is not None:
            try:
                server.shutdown()
            except Exception:
                pass
            try:
                server.server_close()
            except Exception:
                pass
        thread = self._thread
        self._thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
