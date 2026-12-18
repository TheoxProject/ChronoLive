"""Interface Tkinter : frame brute, frame annotée et métriques."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from typing import Callable, Optional

import cv2
import numpy as np
import tkinter as tk
from PIL import Image, ImageTk
from tkinter import ttk

from config_detection import (
    DISPLAY_REFRESH_MS,
    METRICS_REFRESH_MS,
    WINDOW_GEOMETRY,
    WINDOW_TITLE,
)


@dataclass(frozen=True, slots=True)
class DisplayFrame:
    sequence_id: int
    received_wall_time_ns: int
    original_bgr: np.ndarray
    annotated_bgr: np.ndarray


class LatestDisplaySlot:
    """Slot latest-only : l'aperçu ne met jamais en attente les images."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._latest: Optional[DisplayFrame] = None
        self._published = 0
        self._replaced = 0
        self._last_consumed_sequence = -1

    def publish(self, frame: DisplayFrame) -> None:
        with self._lock:
            if (
                self._latest is not None
                and self._latest.sequence_id > self._last_consumed_sequence
            ):
                self._replaced += 1
            self._latest = frame
            self._published += 1

    def mark_displayed(self, sequence_id: int) -> None:
        with self._lock:
            self._last_consumed_sequence = max(
                self._last_consumed_sequence,
                sequence_id,
            )

    def latest(self) -> Optional[DisplayFrame]:
        with self._lock:
            return self._latest

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return {
                "display_updates_published": self._published,
                "display_updates_replaced": self._replaced,
            }


class ApercuPC:
    """Toutes les opérations Tkinter restent dans le thread principal."""

    def __init__(
        self,
        display_slot: LatestDisplaySlot,
        status_provider: Callable[[], dict[str, object]],
        on_close: Callable[[], None],
    ) -> None:
        self.display_slot = display_slot
        self.status_provider = status_provider
        self.on_close = on_close
        self.root = tk.Tk()
        self.root.title(WINDOW_TITLE)
        self.root.geometry(WINDOW_GEOMETRY)
        self.root.minsize(900, 600)
        self.root.configure(background="#10151e")
        self.root.protocol("WM_DELETE_WINDOW", self.close)

        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("Root.TFrame", background="#10151e")
        style.configure("Panel.TFrame", background="#182230")
        style.configure(
            "PanelTitle.TLabel",
            background="#182230",
            foreground="#edf2f7",
            font=("Segoe UI", 11, "bold"),
            padding=(8, 7),
        )
        style.configure(
            "Status.TLabel",
            background="#10151e",
            foreground="#d7e0ea",
            font=("Consolas", 10),
            padding=(10, 5),
        )
        style.configure(
            "SubStatus.TLabel",
            background="#10151e",
            foreground="#9aa9bc",
            font=("Consolas", 9),
            padding=(10, 3),
        )

        self.container = ttk.Frame(self.root, style="Root.TFrame", padding=10)
        self.container.pack(fill="both", expand=True)
        self.container.columnconfigure(0, weight=1, uniform="images")
        self.container.columnconfigure(1, weight=1, uniform="images")
        self.container.rowconfigure(0, weight=1)

        self.original_title_label, self.original_label = self._create_image_panel(
            column=0,
            title="FRAME INITIALE — SANS ANNOTATION",
        )
        self.annotated_title_label, self.annotated_label = self._create_image_panel(
            column=1,
            title="FRAME AVEC DÉTECTION",
        )

        self.status_label = ttk.Label(
            self.container,
            text="En attente du flux caméra…",
            style="Status.TLabel",
            anchor="w",
            justify="left",
        )
        self.status_label.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(8, 0))

        self.warning_label = ttk.Label(
            self.container,
            text="",
            style="SubStatus.TLabel",
            anchor="w",
            justify="left",
        )
        self.warning_label.grid(row=2, column=0, columnspan=2, sticky="ew")

        self._original_photo = None
        self._annotated_photo = None
        self._shown_sequence = None
        self._last_metrics_refresh = 0.0
        self._display_timestamps = deque()
        self._displayed_fps = 0.0
        self._closed = False
        self.root.after(DISPLAY_REFRESH_MS, self._refresh)

    def _create_image_panel(self, column: int, title: str) -> tuple[ttk.Label, ttk.Label]:
        panel = ttk.Frame(self.container, style="Panel.TFrame", padding=4)
        panel.grid(row=0, column=column, sticky="nsew", padx=(0, 5) if column == 0 else (5, 0))
        panel.rowconfigure(1, weight=1)
        panel.columnconfigure(0, weight=1)

        title_label = ttk.Label(panel, text=title, style="PanelTitle.TLabel", anchor="center")
        title_label.grid(row=0, column=0, sticky="ew")

        image_label = ttk.Label(
            panel,
            text="En attente du S24…",
            anchor="center",
            background="#080b10",
            foreground="#9aa9bc",
        )
        image_label.grid(row=1, column=0, sticky="nsew")
        return title_label, image_label

    def _render_frame(self, frame_bgr: np.ndarray, widget: ttk.Label) -> ImageTk.PhotoImage:
        area_width = max(widget.winfo_width(), 320)
        area_height = max(widget.winfo_height(), 180)
        frame_height, frame_width = frame_bgr.shape[:2]
        scale = min(area_width / frame_width, area_height / frame_height)
        target_size = (
            max(1, int(frame_width * scale)),
            max(1, int(frame_height * scale)),
        )
        resized = cv2.resize(frame_bgr, target_size, interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        return ImageTk.PhotoImage(image=Image.fromarray(rgb))

    def _refresh(self) -> None:
        if self._closed:
            return

        display_frame = self.display_slot.latest()
        if display_frame is not None and display_frame.sequence_id != self._shown_sequence:
            self._original_photo = self._render_frame(
                display_frame.original_bgr,
                self.original_label,
            )
            self._annotated_photo = self._render_frame(
                display_frame.annotated_bgr,
                self.annotated_label,
            )
            sequence = display_frame.sequence_id
            clock = datetime.fromtimestamp(
                display_frame.received_wall_time_ns / 1_000_000_000
            ).strftime("%H:%M:%S.%f")[:-3]
            self.original_label.configure(
                image=self._original_photo,
                text="",
            )
            self.annotated_label.configure(
                image=self._annotated_photo,
                text="",
            )
            self.original_title_label.configure(
                text=f"FRAME INITIALE — SANS ANNOTATION — SÉQ. {sequence} — {clock}"
            )
            self.annotated_title_label.configure(
                text=f"FRAME AVEC DÉTECTION — SÉQ. {sequence} — {clock}"
            )
            self.root.title(f"{WINDOW_TITLE} — frame {sequence} — {clock}")
            self._shown_sequence = sequence
            self.display_slot.mark_displayed(sequence)
            self._display_timestamps.append(time.monotonic())

        now = time.monotonic()
        while self._display_timestamps and now - self._display_timestamps[0] > 1.0:
            self._display_timestamps.popleft()
        self._displayed_fps = float(len(self._display_timestamps))
        if now - self._last_metrics_refresh >= METRICS_REFRESH_MS / 1000.0:
            self._refresh_metrics(display_frame)
            self._last_metrics_refresh = now

        self.root.after(DISPLAY_REFRESH_MS, self._refresh)

    def _refresh_metrics(self, display_frame: Optional[DisplayFrame]) -> None:
        metrics = self.status_provider()
        receiver_state = "CONNECTÉE" if metrics.get("camera_connected") else "EN ATTENTE"
        mode = str(metrics.get("mode_buffer", "SURVEILLANCE"))
        receive_fps = float(metrics.get("received_fps", 0.0))
        analysis_fps = float(metrics.get("analysis_fps", 0.0))
        yolo_ms = float(metrics.get("last_yolo_ms", 0.0))
        ocr_ms = float(metrics.get("last_ocr_ms", 0.0))
        latency_ms = float(metrics.get("last_processing_latency_ms", 0.0))
        memory_mib = float(metrics.get("buffered_mib", 0.0))
        memory_limit = float(metrics.get("buffer_limit_mib", 512.0))
        frames_received = int(metrics.get("received_frames_total", 0))
        frames_processed = int(metrics.get("frames_analyzed", 0))
        frames_dropped = int(metrics.get("frames_dropped_by_buffer", 0))
        frames_skipped_idle = int(metrics.get("frames_skipped_idle", 0))
        incomplete = int(metrics.get("events_incomplete", 0))
        completed = int(metrics.get("events_completed", 0))
        mode_text = "BURST EXHAUSTIF" if metrics.get("burst_accepting") else mode

        sequence_text = (
            str(display_frame.sequence_id)
            if display_frame is not None
            else "—"
        )
        resolution = str(metrics.get("resolution", "—"))
        self.status_label.configure(
            text=(
                f"Caméra {receiver_state} | {resolution} | Réception {receive_fps:4.1f} FPS | "
                f"Analyse {analysis_fps:4.1f} FPS | Affichage {self._displayed_fps:4.1f} FPS | "
                f"YOLO {yolo_ms:5.1f} ms | Dernier OCR {ocr_ms:5.1f} ms "
                f"(frames avec OCR {metrics.get('frames_with_ocr', 0)}) | "
                f"Latence {latency_ms:6.1f} ms\n"
                f"Mode {mode_text} | Buffer {memory_mib:6.1f}/{memory_limit:.0f} Mio | "
                f"Reçues {frames_received} | Analysées {frames_processed} | "
                f"Séquence affichée {sequence_text}\n"
                f"Événements complets {completed} | Incomplets {incomplete} | "
                f"Images non conservées {frames_dropped}\n"
                f"Images sautées hors burst (échantillonnage) {frames_skipped_idle} | "
                f"Mises à jour d'aperçu remplacées {metrics.get('display_updates_replaced', 0)}"
            )
        )

        errors = []
        receiver_error = str(metrics.get("receiver_error", ""))
        processing_error = str(metrics.get("processing_error", ""))
        last_event_reason = str(metrics.get("last_event_reason", ""))
        if receiver_error:
            errors.append(receiver_error)
        if processing_error:
            errors.append(processing_error)
        ocr_errors = int(metrics.get("ocr_errors", 0))
        if ocr_errors:
            errors.append(f"Erreurs OCR cumulées : {ocr_errors}")
        if frames_dropped:
            errors.append("ATTENTION : des images n'ont pas été conservées ; vérifier les compteurs.")
        if last_event_reason and metrics.get("last_event_state") != "Événement complet":
            errors.append(last_event_reason)
        invalid_messages = int(metrics.get("invalid_messages", 0))
        if invalid_messages:
            errors.append(f"Paquets caméra invalides : {invalid_messages}")
        self.warning_label.configure(text="  •  ".join(errors))

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.on_close()
        finally:
            self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()
