"""Test EasyOCR sur les images reçues en direct depuis l'application Camera2.

Le serveur écoute le protocole existant du S24 sur /camera. Le flux est affiché
sans lancer YOLO/OCR en continu. Le bouton « Analyser la dernière frame » fige
une image et lance une unique détection des personnes puis une lecture EasyOCR
par personne détectée. Cela permet de mesurer les coûts OCR sans créer de backlog.
"""

from __future__ import annotations

import argparse
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import tkinter as tk
from PIL import Image, ImageTk
from tkinter import ttk

from buffer_frames import FrameBuffer, FramePacket
from camera_receiver import CameraReceiver
from config_detection import (
    BIB_OCR_GPU,
    CAMERA_HOST,
    CAMERA_PATH,
    CAMERA_PORT,
    YOLO_CONFIDENCE,
    YOLO_DEVICE,
    YOLO_IMAGE_SIZE,
    resolve_model_path,
)
from traitement_images import decode_frame
from test_easyocr_frame import (
    SinglePersonResult,
    analyze_single_frame,
    annotate_no_person,
    detect_person_boxes,
)


@dataclass(frozen=True)
class LiveAnalysisResult:
    sequence_id: int
    original_bgr: np.ndarray
    annotated_bgr: np.ndarray
    person_count: int
    person_results: list[SinglePersonResult]
    yolo_ms: float
    ocr_total_ms: float
    analysis_ms: float


def analyze_camera_frame_once(
    frame: np.ndarray,
    sequence_id: int,
    model: object,
    reader: object,
    confidence: float = YOLO_CONFIDENCE,
    image_size: int = YOLO_IMAGE_SIZE,
    device: str = YOLO_DEVICE,
) -> LiveAnalysisResult:
    """Exécute YOLO personne et EasyOCR une fois sur une frame capturée."""

    started = time.perf_counter()
    persons, yolo_ms = detect_person_boxes(
        frame,
        model,
        confidence=confidence,
        image_size=image_size,
        device=device,
    )

    if persons:
        annotated, results, ocr_total_ms = analyze_single_frame(frame, reader, persons)
    else:
        annotated = annotate_no_person(frame, "AUCUNE PERSONNE DETECTEE PAR YOLO")
        results = []
        ocr_total_ms = 0.0

    total_ms = (time.perf_counter() - started) * 1000.0
    return LiveAnalysisResult(
        sequence_id=sequence_id,
        original_bgr=frame.copy(),
        annotated_bgr=annotated,
        person_count=len(persons),
        person_results=results,
        yolo_ms=yolo_ms,
        ocr_total_ms=ocr_total_ms,
        analysis_ms=total_ms,
    )


class LiveEasyOCRWindow:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.frame_buffer = FrameBuffer()
        self.receiver = CameraReceiver(
            self.frame_buffer,
            host=args.host,
            port=args.port,
            path=CAMERA_PATH,
        )
        self.result_queue: queue.Queue[tuple[str, object]] = queue.Queue()
        self.stop_event = threading.Event()
        self.model = None
        self.reader = None
        self.models_ready = False
        self.analysis_running = False
        self.latest_packet: FramePacket | None = None
        self.latest_frame: np.ndarray | None = None
        self.latest_sequence = -1
        self.last_preview_sequence = -1
        self.last_analysis: LiveAnalysisResult | None = None
        self.yolo_load_ms = 0.0
        self.ocr_init_ms = 0.0
        self.ocr_gpu = False
        self.last_frame_size = "-"

        self.root = tk.Tk()
        self.root.title("ChronoLive — test EasyOCR depuis le flux caméra")
        self.root.geometry("1500x1000")
        self.root.minsize(1000, 720)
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
            "Title.TLabel",
            background="#10151e",
            foreground="#f0f4f8",
            font=("Segoe UI", 14, "bold"),
        )
        style.configure(
            "PanelTitle.TLabel",
            background="#182230",
            foreground="#edf2f7",
            font=("Segoe UI", 10, "bold"),
            padding=7,
        )
        style.configure(
            "Status.TLabel",
            background="#10151e",
            foreground="#d7e0ea",
            font=("Consolas", 10),
            padding=6,
        )
        style.configure(
            "Small.TLabel",
            background="#10151e",
            foreground="#9aa9bc",
            font=("Consolas", 9),
            padding=4,
        )

        container = ttk.Frame(self.root, style="Root.TFrame", padding=10)
        container.pack(fill="both", expand=True)
        container.columnconfigure(0, weight=1)
        container.rowconfigure(2, weight=1)
        container.rowconfigure(4, weight=2)

        ttk.Label(
            container,
            text="Test EasyOCR — flux caméra S24",
            style="Title.TLabel",
        ).grid(row=0, column=0, sticky="w", pady=(0, 5))

        toolbar = ttk.Frame(container, style="Root.TFrame")
        toolbar.grid(row=1, column=0, sticky="ew", pady=(0, 6))
        self.analyze_button = ttk.Button(
            toolbar,
            text="Analyser la dernière frame reçue",
            command=self.analyze_latest_frame,
            state="disabled",
        )
        self.analyze_button.pack(side="left", padx=(0, 8))
        ttk.Label(
            toolbar,
            text="Le flux continue de recevoir les images ; seule la frame choisie est analysée.",
            style="Small.TLabel",
        ).pack(side="left", fill="x", expand=True)

        live_panel = ttk.Frame(container, style="Panel.TFrame", padding=5)
        live_panel.grid(row=2, column=0, sticky="nsew", pady=(0, 7))
        live_panel.columnconfigure(0, weight=1)
        live_panel.rowconfigure(1, weight=1)
        ttk.Label(
            live_panel,
            text="FLUX CAMERA — aperçu en direct (sans OCR en continu)",
            style="PanelTitle.TLabel",
        ).grid(row=0, column=0, sticky="ew")
        self.live_image_label = ttk.Label(live_panel, anchor="center")
        self.live_image_label.grid(row=1, column=0, sticky="nsew")
        self.live_photo = None

        comparison = ttk.Frame(container, style="Root.TFrame")
        comparison.grid(row=4, column=0, sticky="nsew")
        comparison.columnconfigure(0, weight=1, uniform="result")
        comparison.columnconfigure(1, weight=1, uniform="result")
        comparison.rowconfigure(0, weight=1)

        original_panel = ttk.Frame(comparison, style="Panel.TFrame", padding=5)
        original_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 4))
        original_panel.columnconfigure(0, weight=1)
        original_panel.rowconfigure(1, weight=1)
        ttk.Label(
            original_panel,
            text="FRAME CAPTUREE — ORIGINALE",
            style="PanelTitle.TLabel",
        ).grid(row=0, column=0, sticky="ew")
        self.original_image_label = ttk.Label(original_panel, anchor="center")
        self.original_image_label.grid(row=1, column=0, sticky="nsew")

        annotated_panel = ttk.Frame(comparison, style="Panel.TFrame", padding=5)
        annotated_panel.grid(row=0, column=1, sticky="nsew", padx=(4, 0))
        annotated_panel.columnconfigure(0, weight=1)
        annotated_panel.rowconfigure(1, weight=1)
        ttk.Label(
            annotated_panel,
            text="YOLO PERSONNE + EASY OCR",
            style="PanelTitle.TLabel",
        ).grid(row=0, column=0, sticky="ew")
        self.annotated_image_label = ttk.Label(annotated_panel, anchor="center")
        self.annotated_image_label.grid(row=1, column=0, sticky="nsew")

        self.status_label = ttk.Label(
            container,
            text="Démarrage du serveur caméra et chargement des modèles…",
            style="Status.TLabel",
            justify="left",
            wraplength=1450,
        )
        self.status_label.grid(row=5, column=0, sticky="ew", pady=(7, 0))
        self.details_label = ttk.Label(
            container,
            text="",
            style="Small.TLabel",
            justify="left",
            wraplength=1450,
        )
        self.details_label.grid(row=6, column=0, sticky="ew")

        self.receiver.start()
        threading.Thread(
            target=self._initialize_models,
            name="easyocr-live-initialization",
            daemon=True,
        ).start()
        self.root.after(30, self._poll_camera)
        self.root.after(50, self._poll_results)

    def _initialize_models(self) -> None:
        model_path = Path(self.args.model).expanduser()
        if not model_path.exists():
            self.result_queue.put((
                "init_error",
                f"Modèle YOLO introuvable : {model_path}. Corrige --model.",
            ))
            return

        try:
            from ultralytics import YOLO
        except ImportError:
            self.result_queue.put((
                "init_error",
                "ultralytics n'est pas installé dans cet environnement Python.",
            ))
            return

        try:
            model_started = time.perf_counter()
            model = YOLO(str(model_path))
            yolo_load_ms = (time.perf_counter() - model_started) * 1000.0
        except Exception as exc:
            self.result_queue.put((
                "init_error",
                f"Chargement YOLO impossible : {type(exc).__name__}: {exc}",
            ))
            return

        try:
            import easyocr
        except ImportError:
            self.result_queue.put((
                "init_error",
                'EasyOCR absent. Installe-le avec : python -m pip install "easyocr>=1.7.2"',
            ))
            return

        use_gpu = bool(self.args.gpu or (BIB_OCR_GPU and not self.args.cpu))
        if self.args.cpu:
            use_gpu = False

        try:
            print(f"Initialisation EasyOCR (gpu={use_gpu})…")
            ocr_started = time.perf_counter()
            reader = easyocr.Reader(["en"], gpu=use_gpu, verbose=False)
            ocr_init_ms = (time.perf_counter() - ocr_started) * 1000.0
        except Exception as exc:
            self.result_queue.put((
                "init_error",
                f"Initialisation EasyOCR impossible : {type(exc).__name__}: {exc}. Essaie --cpu.",
            ))
            return

        self.result_queue.put((
            "models_ready",
            (model, reader, yolo_load_ms, ocr_init_ms, use_gpu),
        ))

    def _poll_camera(self) -> None:
        if self.stop_event.is_set():
            return

        try:
            packet = self.frame_buffer.get_idle_candidate(
                after_sequence=self.last_preview_sequence,
                timeout=0.0,
            )
            if packet is not None and packet.sequence_id > self.last_preview_sequence:
                frame = decode_frame(packet)
                self.last_preview_sequence = packet.sequence_id
                if frame is not None:
                    self.latest_packet = packet
                    self.latest_frame = frame.copy()
                    self.latest_sequence = packet.sequence_id
                    self.last_frame_size = f"{frame.shape[1]} × {frame.shape[0]}"
                    self._show_image(self.live_image_label, frame, (1450, 315), "live_photo")
        except Exception as exc:
            self.status_label.configure(text=f"Erreur lors du décodage du flux : {exc}")

        snapshot = self.receiver.metrics.snapshot()
        if not self.analysis_running and not self.models_ready:
            state = "Chargement des modèles YOLO et EasyOCR…"
        elif snapshot["camera_connected"]:
            state = "Caméra connectée — choisir une frame à analyser."
        elif snapshot["receiver_error"]:
            state = f"Serveur caméra : {snapshot['receiver_error']}"
        else:
            state = f"En attente du S24 sur ws://{self.args.host}:{self.args.port}{CAMERA_PATH}"

        self.status_label.configure(
            text=(
                f"{state}\n"
                f"Frames reçues : {snapshot['received_frames_total']} | "
                f"FPS reçues : {snapshot['received_fps']:.1f} | "
                f"Dernière séquence : {self.latest_sequence if self.latest_sequence >= 0 else '—'} | "
                f"Résolution : {self.last_frame_size}"
            )
        )
        self.root.after(30, self._poll_camera)

    def _poll_results(self) -> None:
        if self.stop_event.is_set():
            return
        try:
            while True:
                event, payload = self.result_queue.get_nowait()
                if event == "models_ready":
                    (
                        self.model,
                        self.reader,
                        self.yolo_load_ms,
                        self.ocr_init_ms,
                        self.ocr_gpu,
                    ) = payload
                    self.models_ready = True
                    self.analyze_button.configure(state="normal")
                    self.details_label.configure(
                        text=(
                            f"Modèles prêts — chargement YOLO : {self.yolo_load_ms:.0f} ms | "
                            f"initialisation EasyOCR : {self.ocr_init_ms:.0f} ms | "
                            f"GPU OCR : {self.ocr_gpu}"
                        )
                    )
                    print(
                        f"Modèles prêts : YOLO {self.yolo_load_ms:.0f} ms ; "
                        f"initialisation EasyOCR {self.ocr_init_ms:.0f} ms ; GPU OCR={self.ocr_gpu}"
                    )
                elif event == "init_error":
                    self.details_label.configure(text=str(payload))
                    self.analyze_button.configure(state="disabled")
                    print(f"ERREUR : {payload}")
                elif event == "analysis_done":
                    result = payload
                    self.analysis_running = False
                    self.last_analysis = result
                    self._show_image(
                        self.original_image_label,
                        result.original_bgr,
                        (720, 445),
                        "original_photo",
                    )
                    self._show_image(
                        self.annotated_image_label,
                        result.annotated_bgr,
                        (720, 445),
                        "annotated_photo",
                    )
                    self.analyze_button.configure(state="normal")
                    if result.person_results:
                        readings = "; ".join(
                            f"P{i}: {item.observation.number or 'NON LU'} "
                            f"({item.observation.confidence:.0%}, {item.ocr_ms:.0f} ms)"
                            for i, item in enumerate(result.person_results, start=1)
                        )
                    else:
                        readings = "Aucune personne détectée : aucun appel OCR effectué."
                    self.details_label.configure(
                        text=(
                            f"Frame analysée #{result.sequence_id} | personnes : {result.person_count} | "
                            f"YOLO : {result.yolo_ms:.1f} ms | OCR total : {result.ocr_total_ms:.1f} ms | "
                            f"Analyse totale : {result.analysis_ms:.1f} ms\n{readings}"
                        )
                    )
                    print(
                        f"Frame #{result.sequence_id}: {result.person_count} personne(s), "
                        f"YOLO={result.yolo_ms:.1f} ms, OCR={result.ocr_total_ms:.1f} ms, "
                        f"total={result.analysis_ms:.1f} ms"
                    )
                    for index, item in enumerate(result.person_results, start=1):
                        print(
                            f"  Personne {index}: dossard={item.observation.number or 'NON LU'}, "
                            f"confiance={item.observation.confidence:.3f}, OCR={item.ocr_ms:.1f} ms"
                        )
                elif event == "analysis_error":
                    self.analysis_running = False
                    self.analyze_button.configure(state="normal")
                    self.details_label.configure(text=f"Erreur d'analyse : {payload}")
                    print(f"ERREUR pendant l'analyse : {payload}")
        except queue.Empty:
            pass
        self.root.after(50, self._poll_results)

    def _show_image(
        self,
        label: ttk.Label,
        image_bgr: np.ndarray,
        target_size: tuple[int, int],
        photo_attribute: str,
    ) -> None:
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(image_rgb)
        pil_image.thumbnail(target_size, Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(pil_image)
        label.configure(image=photo)
        setattr(self, photo_attribute, photo)

    def analyze_latest_frame(self) -> None:
        if self.analysis_running:
            return
        if not self.models_ready or self.model is None or self.reader is None:
            self.details_label.configure(text="Les modèles ne sont pas encore prêts.")
            return
        if self.latest_frame is None or self.latest_sequence < 0:
            self.details_label.configure(text="Aucune frame reçue. Lance le flux caméra du S24.")
            return

        captured_frame = self.latest_frame.copy()
        captured_sequence = self.latest_sequence
        self.analysis_running = True
        self.analyze_button.configure(state="disabled")
        self._show_image(
            self.original_image_label,
            captured_frame,
            (720, 445),
            "original_photo",
        )
        self._show_image(
            self.annotated_image_label,
            captured_frame,
            (720, 445),
            "annotated_photo",
        )
        self.details_label.configure(
            text=f"Analyse de la frame #{captured_sequence} en cours… Le flux caméra continue en arrière-plan."
        )

        threading.Thread(
            target=self._analysis_worker,
            args=(captured_frame, captured_sequence),
            name=f"easyocr-frame-{captured_sequence}",
            daemon=True,
        ).start()

    def _analysis_worker(self, frame: np.ndarray, sequence_id: int) -> None:
        try:
            result = analyze_camera_frame_once(
                frame=frame,
                sequence_id=sequence_id,
                model=self.model,
                reader=self.reader,
                confidence=self.args.confidence,
                image_size=self.args.imgsz,
                device=self.args.device,
            )
            self.result_queue.put(("analysis_done", result))
        except Exception as exc:
            self.result_queue.put(("analysis_error", f"{type(exc).__name__}: {exc}"))

    def close(self) -> None:
        self.stop_event.set()
        self.receiver.stop()
        try:
            self.root.destroy()
        except tk.TclError:
            pass

    def run(self) -> None:
        self.root.mainloop()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Test EasyOCR sur une frame choisie dans le flux live Camera2 du S24."
    )
    parser.add_argument("--model", type=Path, default=resolve_model_path(), help="Chemin du modèle YOLO personne")
    parser.add_argument("--device", default=YOLO_DEVICE, help="Périphérique YOLO configuré")
    parser.add_argument("--confidence", type=float, default=YOLO_CONFIDENCE, help="Seuil de confiance YOLO")
    parser.add_argument("--imgsz", type=int, default=YOLO_IMAGE_SIZE, help="Taille d'entrée YOLO")
    parser.add_argument("--host", default=CAMERA_HOST, help="Adresse d'écoute WebSocket")
    parser.add_argument("--port", type=int, default=CAMERA_PORT, help="Port d'écoute WebSocket (par défaut 8765)")
    parser.add_argument("--gpu", action="store_true", help="Demande EasyOCR sur GPU CUDA compatible")
    parser.add_argument("--cpu", action="store_true", help="Force EasyOCR sur CPU")
    args = parser.parse_args()
    if args.gpu and args.cpu:
        parser.error("--gpu et --cpu sont incompatibles")
    if args.confidence < 0 or args.confidence > 1:
        parser.error("--confidence doit être entre 0 et 1")
    if args.imgsz < 1:
        parser.error("--imgsz doit être strictement positif")
    return args


def main() -> int:
    args = parse_args()
    app = LiveEasyOCRWindow(args)
    app.run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
