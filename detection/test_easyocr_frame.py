"""Test ponctuel YOLO-personne + EasyOCR sur une seule image.

Ce script ne démarre ni le serveur caméra ni le suivi temps réel. Il utilise
les fonctions d'extraction et de lecture OCR de traitement_images.py afin de
tester exactement le même traitement sur une seule frame enregistrée.

Exemples :
    python test_easyocr_frame.py --image "C:\\temp\\frame.jpg"
    python test_easyocr_frame.py --image frame.jpg --save resultat.jpg
    python test_easyocr_frame.py --image frame.jpg --bbox 400 150 900 1000
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np
from PIL import Image, ImageTk

from config_detection import (
    BIB_OCR_GPU,
    YOLO_CONFIDENCE,
    YOLO_DEVICE,
    YOLO_IMAGE_SIZE,
    YOLO_PERSON_CLASS,
    resolve_model_path,
)
from traitement_images import BibObservation, extract_bib_roi, read_bib_number


@dataclass(frozen=True)
class SinglePersonResult:
    bbox: tuple[int, int, int, int]
    confidence: float
    observation: BibObservation
    ocr_ms: float


def read_image(image_path: Path) -> np.ndarray:
    """Lit aussi les chemins Windows contenant des caractères non ASCII."""
    try:
        raw = np.fromfile(str(image_path), dtype=np.uint8)
    except OSError as exc:
        raise RuntimeError(f"Impossible de lire l'image : {image_path}\n{exc}") from exc
    frame = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if frame is None:
        raise RuntimeError(f"Le fichier n'est pas une image lisible : {image_path}")
    return frame


def choose_image_with_dialog() -> Optional[Path]:
    """Ouvre un sélecteur Windows si --image n'a pas été fourni."""
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    try:
        selected = filedialog.askopenfilename(
            title="Choisir une frame ChronoLive",
            filetypes=[
                ("Images", "*.jpg *.jpeg *.png *.bmp *.webp"),
                ("Tous les fichiers", "*.*"),
            ],
        )
    finally:
        root.destroy()
    return Path(selected) if selected else None


def bbox_for_torso(
    frame: np.ndarray,
    bbox: Sequence[float],
) -> Optional[tuple[int, int, int, int]]:
    """Retourne les coordonnées image de la ROI exacte utilisée pour l'OCR."""
    height, width = frame.shape[:2]
    x1, y1, x2, y2 = (float(value) for value in bbox)
    box_width = x2 - x1
    box_height = y2 - y1
    if box_width <= 10 or box_height <= 20:
        return None

    left = max(0, min(width - 1, int(x1 + box_width * 0.10)))
    right = max(0, min(width, int(x2 - box_width * 0.10)))
    top = max(0, min(height - 1, int(y1 + box_height * 0.20)))
    bottom = max(0, min(height, int(y1 + box_height * 0.75)))
    if right <= left or bottom <= top:
        return None
    return left, top, right, bottom


def detect_person_boxes(
    frame: np.ndarray,
    model: object,
    confidence: float,
    image_size: int,
    device: str,
) -> tuple[list[tuple[tuple[float, float, float, float], float]], float]:
    """Détecte les personnes dans une frame unique ; n'effectue aucun tracking."""
    started = time.perf_counter()
    results = model.predict(
        source=frame,
        classes=[YOLO_PERSON_CLASS],
        conf=confidence,
        imgsz=image_size,
        device=device,
        verbose=False,
    )
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    persons: list[tuple[tuple[float, float, float, float], float]] = []
    if not results:
        return persons, elapsed_ms

    boxes = getattr(results[0], "boxes", None)
    if boxes is None or len(boxes) == 0:
        return persons, elapsed_ms

    coordinates = boxes.xyxy.cpu().numpy()
    confidences = boxes.conf.cpu().numpy()
    for coordinates_item, box_confidence in zip(coordinates, confidences):
        bbox = tuple(float(value) for value in coordinates_item.tolist())
        persons.append((bbox, float(box_confidence)))
    return persons, elapsed_ms


def analyze_single_frame(
    frame: np.ndarray,
    reader: object,
    persons: Sequence[tuple[Sequence[float], float]],
) -> tuple[np.ndarray, list[SinglePersonResult], float]:
    """Lit les dossards une seule fois par personne et annote la même frame."""
    annotated = frame.copy()
    results: list[SinglePersonResult] = []
    total_ocr_ms = 0.0

    for index, (bbox_values, person_confidence) in enumerate(persons, start=1):
        bbox = tuple(int(round(value)) for value in bbox_values)
        observation = BibObservation(None, 0.0, "")
        ocr_ms = 0.0
        roi_box = bbox_for_torso(frame, bbox_values)

        started = time.perf_counter()
        try:
            observation = read_bib_number(frame, bbox_values, reader)
        except Exception as exc:
            observation = BibObservation(None, 0.0, f"ERREUR {type(exc).__name__}: {exc}")
        finally:
            ocr_ms = (time.perf_counter() - started) * 1000.0
            total_ocr_ms += ocr_ms

        result = SinglePersonResult(
            bbox=bbox,
            confidence=float(person_confidence),
            observation=observation,
            ocr_ms=ocr_ms,
        )
        results.append(result)

        x1, y1, x2, y2 = bbox
        has_number = bool(observation.number)
        color = (70, 220, 90) if has_number else (0, 180, 255)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 3)

        if observation.number:
            label = (
                f"Personne {index} | Dossard {observation.number} "
                f"({observation.confidence:.0%}) | OCR {ocr_ms:.0f} ms"
            )
        else:
            label = f"Personne {index} | DOSSARD NON LU | OCR {ocr_ms:.0f} ms"

        text_y = max(25, y1 - 10)
        cv2.putText(
            annotated,
            label,
            (max(4, x1), text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            color,
            2,
            cv2.LINE_AA,
        )
        if roi_box is not None:
            rx1, ry1, rx2, ry2 = roi_box
            cv2.rectangle(annotated, (rx1, ry1), (rx2, ry2), (0, 220, 255), 2)

    return annotated, results, total_ocr_ms


def annotate_no_person(frame: np.ndarray, message: str) -> np.ndarray:
    annotated = frame.copy()
    cv2.rectangle(annotated, (10, 10), (min(frame.shape[1] - 10, 850), 65), (30, 30, 30), -1)
    cv2.putText(
        annotated,
        message,
        (22, 47),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 190, 255),
        2,
        cv2.LINE_AA,
    )
    return annotated


def show_comparison(
    original: np.ndarray,
    annotated: np.ndarray,
    title: str,
    stats_text: str,
) -> None:
    """Affiche avec Tkinter/Pillow ; n'utilise pas cv2.imshow."""
    import tkinter as tk
    from tkinter import ttk

    root = tk.Tk()
    root.title(title)
    root.geometry("1450x900")
    root.minsize(900, 600)

    header = ttk.Label(root, text=title, font=("Segoe UI", 15, "bold"))
    header.pack(padx=12, pady=(10, 5), anchor="w")

    image_row = ttk.Frame(root)
    image_row.pack(fill="both", expand=True, padx=10, pady=5)
    image_row.columnconfigure(0, weight=1)
    image_row.columnconfigure(1, weight=1)
    image_row.rowconfigure(1, weight=1)

    ttk.Label(image_row, text="Frame initiale", font=("Segoe UI", 11, "bold")).grid(
        row=0, column=0, sticky="w", padx=5, pady=4
    )
    ttk.Label(image_row, text="Détection + lecture OCR", font=("Segoe UI", 11, "bold")).grid(
        row=0, column=1, sticky="w", padx=5, pady=4
    )

    left_label = ttk.Label(image_row, anchor="center")
    right_label = ttk.Label(image_row, anchor="center")
    left_label.grid(row=1, column=0, sticky="nsew", padx=4, pady=4)
    right_label.grid(row=1, column=1, sticky="nsew", padx=4, pady=4)

    stats = ttk.Label(
        root,
        text=stats_text,
        font=("Consolas", 10),
        justify="left",
        wraplength=1400,
    )
    stats.pack(fill="x", padx=14, pady=(5, 12), anchor="w")

    def set_preview(label: object, image_bgr: np.ndarray) -> object:
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(image_rgb)
        pil_image.thumbnail((690, 650), Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(pil_image)
        label.configure(image=photo)
        label.image = photo
        return photo

    # Conserver les références pour éviter que Tkinter détruise les images.
    left_label.photo = set_preview(left_label, original)
    right_label.photo = set_preview(right_label, annotated)
    root.mainloop()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Test EasyOCR des dossards sur une seule frame, hors flux temps réel."
    )
    parser.add_argument("--image", type=Path, help="Chemin de la frame à tester")
    parser.add_argument(
        "--model",
        type=Path,
        default=resolve_model_path(),
        help="Chemin du modèle YOLO personne (ignoré si --bbox est utilisé)",
    )
    parser.add_argument("--device", default=YOLO_DEVICE, help="Périphérique YOLO, défaut: config_detection.py")
    parser.add_argument("--confidence", type=float, default=YOLO_CONFIDENCE, help="Seuil YOLO personne")
    parser.add_argument("--imgsz", type=int, default=YOLO_IMAGE_SIZE, help="Taille d'inférence YOLO")
    parser.add_argument(
        "--bbox",
        nargs=4,
        type=float,
        metavar=("X1", "Y1", "X2", "Y2"),
        help="Boîte d'une personne connue ; saute YOLO pour isoler le test OCR",
    )
    parser.add_argument("--gpu", action="store_true", help="Demande EasyOCR sur GPU CUDA compatible")
    parser.add_argument("--cpu", action="store_true", help="Force EasyOCR sur CPU")
    parser.add_argument("--save", type=Path, help="Enregistre la frame annotée dans ce fichier")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    image_path = args.image or choose_image_with_dialog()
    if image_path is None:
        print("Aucune image sélectionnée ; arrêt sans traitement.")
        return 0
    image_path = image_path.expanduser().resolve()
    if not image_path.is_file():
        print(f"ERREUR : image introuvable : {image_path}", file=sys.stderr)
        return 2

    try:
        frame = read_image(image_path)
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    print(f"Frame : {image_path}")
    print(f"Résolution : {frame.shape[1]} × {frame.shape[0]}")

    yolo_load_ms = 0.0
    yolo_ms = 0.0
    persons: list[tuple[Sequence[float], float]] = []

    if args.bbox:
        persons = [(tuple(args.bbox), 1.0)]
        print("Mode : OCR seul sur une boîte fournie manuellement (YOLO ignoré).")
    else:
        if not args.model.exists():
            print(
                "ERREUR : modèle YOLO introuvable : "
                f"{args.model}\n"
                "Place le modèle dans le dossier attendu, utilise --model, ou passe "
                "--bbox X1 Y1 X2 Y2 pour isoler l'OCR sans charger YOLO.",
                file=sys.stderr,
            )
            return 2
        try:
            from ultralytics import YOLO
        except ImportError:
            print("ERREUR : ultralytics n'est pas installé dans cet environnement Python.", file=sys.stderr)
            return 2

        started = time.perf_counter()
        try:
            model = YOLO(str(args.model))
        except Exception as exc:
            print(f"ERREUR au chargement du modèle YOLO : {type(exc).__name__}: {exc}", file=sys.stderr)
            return 2
        yolo_load_ms = (time.perf_counter() - started) * 1000.0
        try:
            persons, yolo_ms = detect_person_boxes(
                frame,
                model,
                confidence=args.confidence,
                image_size=args.imgsz,
                device=args.device,
            )
        except Exception as exc:
            print(f"ERREUR pendant la détection YOLO : {type(exc).__name__}: {exc}", file=sys.stderr)
            return 2
        print(f"YOLO : {len(persons)} personne(s) ; chargement {yolo_load_ms:.0f} ms ; inférence {yolo_ms:.1f} ms")

    try:
        import easyocr
    except ImportError:
        print('ERREUR : EasyOCR absent. Installe-le avec : python -m pip install "easyocr>=1.7.2"', file=sys.stderr)
        return 2

    use_gpu = bool(args.gpu or (BIB_OCR_GPU and not args.cpu))
    if args.cpu:
        use_gpu = False
    print(f"Initialisation EasyOCR (gpu={use_gpu})…")
    reader_started = time.perf_counter()
    try:
        reader = easyocr.Reader(["en"], gpu=use_gpu, verbose=False)
    except Exception as exc:
        print(
            f"ERREUR à l'initialisation EasyOCR : {type(exc).__name__}: {exc}\n"
            "Réessaie avec --cpu si le mode GPU n'est pas pris en charge.",
            file=sys.stderr,
        )
        return 2
    ocr_init_ms = (time.perf_counter() - reader_started) * 1000.0

    if persons:
        annotated, results, ocr_total_ms = analyze_single_frame(frame, reader, persons)
    else:
        annotated = annotate_no_person(frame, "AUCUNE PERSONNE DETECTEE PAR YOLO")
        results = []
        ocr_total_ms = 0.0

    print("\nRésultats OCR (appel ponctuel, sans vote de stabilisation) :")
    if not results:
        print("  Aucun crop de personne envoyé à EasyOCR.")
    for index, result in enumerate(results, start=1):
        obs = result.observation
        number_text = obs.number if obs.number else "NON LU"
        print(
            f"  Personne {index}: dossard={number_text}, "
            f"confiance={obs.confidence:.3f}, OCR={result.ocr_ms:.1f} ms, "
            f"bbox={result.bbox}"
        )
        if obs.raw_text.startswith("ERREUR "):
            print(f"    {obs.raw_text}")

    total_text = (
        f"YOLO : chargement {yolo_load_ms:.0f} ms | inference {yolo_ms:.1f} ms    "
        f"EasyOCR : initialisation {ocr_init_ms:.0f} ms | appels {ocr_total_ms:.1f} ms\n"
        f"Personnes : {len(persons)} | GPU OCR : {use_gpu} | Image : {image_path.name}\n"
        "Les numéros affichés sont des lectures ponctuelles : aucune stabilisation multi-frame."
    )
    print(f"\n{total_text}")

    if args.save:
        save_path = args.save.expanduser().resolve()
        save_path.parent.mkdir(parents=True, exist_ok=True)
        success, encoded = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if not success:
            print("ERREUR : impossible d'encoder l'image annotée.", file=sys.stderr)
            return 2
        try:
            encoded.tofile(str(save_path))
        except OSError as exc:
            print(f"ERREUR lors de l'enregistrement : {exc}", file=sys.stderr)
            return 2
        print(f"Image annotée enregistrée : {save_path}")

    show_comparison(
        frame,
        annotated,
        title="ChronoLive — test EasyOCR sur une frame",
        stats_text=total_text,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
