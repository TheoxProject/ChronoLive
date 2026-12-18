"""Orchestrateur du prototype de détection ChronoLive.

Lancement autonome : python detection_coureur.py
Ce processus n'importe pas Flask et ne modifie pas le chronométrage existant.
"""

from __future__ import annotations

import queue
import threading
import time
import traceback
from collections import Counter, deque
from typing import Optional

import cv2

from apercu_pc import ApercuPC, DisplayFrame, LatestDisplaySlot
from buffer_frames import FrameBuffer, FramePacket
from camera_receiver import CameraReceiver
from config_detection import (
    BIB_OCR_GPU,
    BIB_OCR_INTERVAL_FRAMES,
    BIB_OCR_MIN_CONFIDENCE,
    BIB_OCR_STABLE_CONFIDENCE,
    BIB_STABILITY_MIN_VOTES,
    BIB_STABILITY_WINDOW,
    BURST_GRACE_SECONDS,
    IDLE_DETECTION_FPS,
    RECONNECT_TIMEOUT_SECONDS,
    YOLO_CONFIDENCE,
    YOLO_DEVICE,
    YOLO_IMAGE_SIZE,
    YOLO_PERSON_CLASS,
    resolve_model_path,
)
from traitement_images import (
    BibObservation,
    decode_frame,
    draw_detections,
    read_bib_number,
)


class RuntimeStats:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._analysis_times = deque()
        self._processing_errors = 0
        self._decode_errors = 0
        self._frames_analyzed = 0
        self._frames_idle_analyzed = 0
        self._frames_burst_analyzed = 0
        self._frames_skipped_idle = 0
        self._last_yolo_ms = 0.0
        self._last_ocr_ms = 0.0
        self._frames_with_ocr = 0
        self._ocr_errors = 0
        self._last_total_processing_ms = 0.0
        self._last_processing_latency_ms = 0.0
        self._last_error = ""
        self._last_mode = "SURVEILLANCE"
        self._last_detection_count = 0
        self._last_tracks = []
        self._last_analysis_sequence = None
        self._last_resolution = (0, 0)

    def record_result(
        self,
        packet: FramePacket,
        mode: str,
        yolo_ms: float,
        ocr_ms: float,
        total_processing_ms: float,
        latency_ms: float,
        detections: list[dict[str, object]],
        resolution: tuple[int, int],
    ) -> None:
        now = time.monotonic()
        with self._lock:
            self._analysis_times.append(now)
            while self._analysis_times and now - self._analysis_times[0] > 2.0:
                self._analysis_times.popleft()
            self._frames_analyzed += 1
            if mode == "BURST":
                self._frames_burst_analyzed += 1
            else:
                self._frames_idle_analyzed += 1
            self._last_yolo_ms = yolo_ms
            # Garder la dernière vraie mesure OCR pendant les frames où l'OCR
            # n'est volontairement pas lancé (cadence configurée par Track ID).
            if ocr_ms > 0.0:
                self._last_ocr_ms = ocr_ms
                self._frames_with_ocr += 1
            self._last_total_processing_ms = total_processing_ms
            self._last_processing_latency_ms = latency_ms
            self._last_mode = mode
            self._last_detection_count = len(detections)
            self._last_tracks = [
                {
                    "track_id": detection.get("track_id"),
                    "bib_number": detection.get("bib_number"),
                    "bib_stable": detection.get("bib_stable", False),
                    "bib_confidence": detection.get("bib_confidence", 0.0),
                }
                for detection in detections
            ]
            self._last_analysis_sequence = packet.sequence_id
            self._last_resolution = resolution

    def record_skipped_idle(self, count: int) -> None:
        with self._lock:
            self._frames_skipped_idle += max(0, int(count))

    def record_decode_error(self, message: str) -> None:
        with self._lock:
            self._decode_errors += 1
            self._last_error = message

    def record_processing_error(self, message: str) -> None:
        with self._lock:
            self._processing_errors += 1
            self._last_error = message

    def record_ocr_error(self, message: str) -> None:
        with self._lock:
            self._ocr_errors += 1
            self._last_error = message

    def clear_error(self) -> None:
        with self._lock:
            self._last_error = ""

    def snapshot(self) -> dict[str, object]:
        now = time.monotonic()
        with self._lock:
            recent = [stamp for stamp in self._analysis_times if now - stamp <= 1.0]
            return {
                "analysis_fps": float(len(recent)),
                "frames_analyzed": self._frames_analyzed,
                "frames_idle_analyzed": self._frames_idle_analyzed,
                "frames_burst_analyzed": self._frames_burst_analyzed,
                "frames_skipped_idle": self._frames_skipped_idle,
                "decode_errors": self._decode_errors,
                "processing_errors": self._processing_errors,
                "last_yolo_ms": self._last_yolo_ms,
                "last_ocr_ms": self._last_ocr_ms,
                "frames_with_ocr": self._frames_with_ocr,
                "ocr_errors": self._ocr_errors,
                "last_total_processing_ms": self._last_total_processing_ms,
                "last_processing_latency_ms": self._last_processing_latency_ms,
                "processing_error": self._last_error,
                "last_analysis_mode": self._last_mode,
                "last_detection_count": self._last_detection_count,
                "last_tracks": list(self._last_tracks),
                "last_analysis_sequence": self._last_analysis_sequence,
                "resolution": (
                    f"{self._last_resolution[0]} × {self._last_resolution[1]}"
                    if self._last_resolution[0] > 0 and self._last_resolution[1] > 0
                    else "—"
                ),
            }


class BibTrackHistory:
    """Stabilise un numéro à partir des lectures OCR d'un Track ID.

    Les frames sans appel OCR ne créent pas de vote. Une confirmation reste
    disponible entre deux lectures, et une seule mauvaise lecture ne la retire pas.
    """

    def __init__(self, max_observations: int = BIB_STABILITY_WINDOW) -> None:
        self.observations = deque(maxlen=max_observations)
        self.last_seen_ns = 0
        self.stable_number: Optional[str] = None
        self.stable_confidence = 0.0

    def add(
        self,
        number: Optional[str],
        confidence: float,
        timestamp_ns: int,
    ) -> tuple[Optional[str], bool, float]:
        self.last_seen_ns = timestamp_ns
        if number and confidence >= BIB_OCR_MIN_CONFIDENCE:
            self.observations.append((str(number), float(confidence)))

        if not self.observations:
            return self.stable_number, self.stable_number is not None, self.stable_confidence

        vote_counts = Counter(value for value, _ in self.observations)
        winner, vote_count = max(
            vote_counts.items(),
            key=lambda item: (
                item[1],
                sum(score for value, score in self.observations if value == item[0]),
            ),
        )
        winner_confidences = [
            score for value, score in self.observations if value == winner
        ]
        average_confidence = sum(winner_confidences) / len(winner_confidences)
        stable = (
            vote_count >= BIB_STABILITY_MIN_VOTES
            and average_confidence >= BIB_OCR_STABLE_CONFIDENCE
        )

        if stable:
            self.stable_number = winner
            self.stable_confidence = average_confidence
            return winner, True, average_confidence

        if self.stable_number is not None:
            return self.stable_number, True, self.stable_confidence
        return winner, False, average_confidence


class DetectionApplication:
    def __init__(self, display_slot: LatestDisplaySlot) -> None:
        self.display_slot = display_slot
        self.frame_buffer = FrameBuffer()
        self.receiver = CameraReceiver(self.frame_buffer)
        self.runtime = RuntimeStats()
        self._stop_event = threading.Event()
        self._worker = None
        self._model = None
        self._ocr_reader = None
        self._bib_history: dict[int, BibTrackHistory] = {}
        self._last_ocr_frame_by_track: dict[int, int] = {}
        self._processed_frame_count = 0
        self._last_person_seen_capture_ns: Optional[int] = None
        self._burst_disconnect_deadline_ns: Optional[int] = None
        self._last_idle_sequence = -1
        self._last_status_change = "Initialisation"
        self._model_path = resolve_model_path()
        self._last_logged_processing_signature = ""

    def load_model(self) -> None:
        """Charge YOLO avant d'ouvrir le serveur caméra pour échouer clairement."""

        if not self._model_path.exists():
            raise FileNotFoundError(
                "Modèle YOLO introuvable : "
                f"{self._model_path}. Définis CHRONOLIVE_YOLO_MODEL avec son chemin."
            )
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError(
                "Le paquet ultralytics n'est pas installé dans cet environnement Python."
            ) from exc

        print(f"Chargement du modèle : {self._model_path}")
        self._model = YOLO(str(self._model_path))
        print(f"Modèle chargé ; périphérique demandé : {YOLO_DEVICE}")

    def load_ocr_reader(self) -> None:
        """Charge EasyOCR. Ses poids de reconnaissance sont récupérés au premier lancement."""

        try:
            import easyocr
        except ImportError as exc:
            raise RuntimeError(
                "EasyOCR n'est pas installé. Installe-le dans l'environnement ChronoLive "
                "avec : python -m pip install easyocr"
            ) from exc

        print(f"Chargement EasyOCR ; GPU OCR activé : {BIB_OCR_GPU}")
        self._ocr_reader = easyocr.Reader(["en"], gpu=BIB_OCR_GPU, verbose=False)
        print("Lecteur OCR des dossards prêt.")

    def start(self) -> None:
        if self._model is None:
            raise RuntimeError("load_model() doit être appelé avant start()")
        self._stop_event.clear()
        self.receiver.start()
        self._worker = threading.Thread(
            target=self._processing_loop,
            name="chronolive-yolo-processing",
            daemon=True,
        )
        self._worker.start()
        self._last_status_change = "Démarré — en attente du S24"

    def stop(self) -> None:
        self._stop_event.set()
        self.frame_buffer.wake_all()
        self.receiver.stop()
        worker = self._worker
        if worker is not None and worker.is_alive():
            worker.join(timeout=3.0)

    def snapshot(self) -> dict[str, object]:
        result = {}
        result.update(self.receiver.metrics.snapshot())
        result.update(self.frame_buffer.snapshot())
        result.update(self.runtime.snapshot())
        result.update(self.display_slot.snapshot())
        result["model_path"] = str(self._model_path)
        result["requested_device"] = YOLO_DEVICE
        result["processing_status"] = self._last_status_change
        return result

    def _processing_loop(self) -> None:
        interval = 1.0 / max(1, IDLE_DETECTION_FPS)
        next_idle_deadline = time.monotonic()

        while not self._stop_event.is_set():
            self._process_connection_events()
            if self.frame_buffer.has_burst:
                packet = self.frame_buffer.get_next_burst_frame(timeout=0.10)
                if packet is None:
                    if (
                        self._burst_disconnect_deadline_ns is not None
                        and time.monotonic_ns() >= self._burst_disconnect_deadline_ns
                    ):
                        self.frame_buffer.stop_burst_accepting(
                            "Délai de reconnexion expiré pendant le burst"
                        )
                        self._burst_disconnect_deadline_ns = None
                        self._last_status_change = (
                            "Délai de reconnexion expiré — finalisation du burst incomplet"
                        )
                    if self.frame_buffer.burst_needs_forced_finish():
                        snapshot = self.frame_buffer.snapshot()
                        last_sequence = int(snapshot.get("burst_last_sequence", -1))
                        summary = self.frame_buffer.finish_burst(
                            last_sequence,
                            forced_incomplete=True,
                        )
                        if summary is not None:
                            self._last_idle_sequence = summary.last_sequence
                            self._last_person_seen_capture_ns = None
                            self._burst_disconnect_deadline_ns = None
                            self._last_status_change = (
                                f"Événement {summary.event_id} incomplet — "
                                f"{summary.frame_count} images traitées"
                            )
                    continue

                processed = self._analyze_packet(packet, mode="BURST")
                if processed is None:
                    continue
                original, annotated, detections = processed

                should_end_burst = False
                if detections:
                    self._last_person_seen_capture_ns = packet.received_monotonic_ns
                elif self._last_person_seen_capture_ns is not None:
                    absence_ns = (
                        packet.received_monotonic_ns
                        - self._last_person_seen_capture_ns
                    )
                    should_end_burst = absence_ns >= int(BURST_GRACE_SECONDS * 1_000_000_000)

                if should_end_burst:
                    summary = self.frame_buffer.finish_burst(packet.sequence_id)
                    if summary is not None:
                        self._last_idle_sequence = summary.last_sequence
                        self._last_person_seen_capture_ns = None
                        self._burst_disconnect_deadline_ns = None
                        self._last_status_change = (
                            f"Événement {summary.event_id} "
                            f"{'terminé' if summary.complete else 'incomplet'} — "
                            f"{summary.frame_count} images"
                        )

                self._publish_display(packet, original, annotated)
                continue

            # En surveillance, on vise au maximum 30 analyses/s ; le prébuffer
            # garde en parallèle chaque image reçue pendant les deux secondes.
            now = time.monotonic()
            wait_time = next_idle_deadline - now
            if wait_time > 0:
                self._stop_event.wait(wait_time)
                if self._stop_event.is_set():
                    break

            packet = self.frame_buffer.get_idle_candidate(
                after_sequence=self._last_idle_sequence,
                timeout=0.05,
            )
            next_idle_deadline = max(
                next_idle_deadline + interval,
                time.monotonic(),
            )
            if packet is None:
                continue

            skipped = max(0, packet.sequence_id - self._last_idle_sequence - 1)
            self.runtime.record_skipped_idle(skipped)
            processed = self._analyze_packet(packet, mode="SURVEILLANCE")
            if processed is None:
                self.frame_buffer.acknowledge_idle(packet.sequence_id)
                self._last_idle_sequence = packet.sequence_id
                continue
            original, annotated, detections = processed

            if detections:
                start_result = self.frame_buffer.start_burst(packet)
                self._last_person_seen_capture_ns = packet.received_monotonic_ns
                self._burst_disconnect_deadline_ns = None
                self.receiver.notify_burst_started()
                if not self.receiver.metrics.snapshot()["camera_connected"]:
                    disconnect_ns = self.receiver.last_disconnect_ns
                    if disconnect_ns is not None:
                        self._burst_disconnect_deadline_ns = (
                            disconnect_ns
                            + int(RECONNECT_TIMEOUT_SECONDS * 1_000_000_000)
                        )
                if self._burst_disconnect_deadline_ns is not None:
                    self._last_status_change = (
                        f"Burst {start_result['event_id']} déclenché à la frame "
                        f"{packet.sequence_id} — attente reconnexion"
                    )
                else:
                    self._last_status_change = (
                        f"Burst {start_result['event_id']} déclenché à la frame "
                        f"{packet.sequence_id}"
                    )
                self._last_idle_sequence = packet.sequence_id
            else:
                self.frame_buffer.acknowledge_idle(packet.sequence_id)
                self._last_idle_sequence = packet.sequence_id

            self._publish_display(packet, original, annotated)

    def _analyze_packet(
        self,
        packet: FramePacket,
        mode: str,
    ) -> Optional[tuple[object, object, list[dict[str, object]]]]:
        started = time.perf_counter()
        frame = decode_frame(packet)
        if frame is None:
            message = f"JPEG invalide à la séquence {packet.sequence_id}"
            self.runtime.record_decode_error(message)
            if self.frame_buffer.has_burst:
                self.frame_buffer.mark_burst_incomplete(message)
            return None

        # Compteur des frames réellement soumises à YOLO ; sert à cadencer l'OCR.
        self._processed_frame_count += 1
        detections: list[dict[str, object]] = []
        yolo_ms = 0.0
        ocr_ms = 0.0
        yolo_started = time.perf_counter()
        try:
            results = self._model.track(
                frame,
                persist=True,
                classes=[YOLO_PERSON_CLASS],
                conf=YOLO_CONFIDENCE,
                imgsz=YOLO_IMAGE_SIZE,
                device=YOLO_DEVICE,
                verbose=False,
            )
            yolo_ms = (time.perf_counter() - yolo_started) * 1000.0
            result = results[0]
            boxes = result.boxes
            if boxes is not None and len(boxes) > 0:
                coordinates = boxes.xyxy.cpu().numpy()
                confidences = boxes.conf.cpu().numpy()
                ids = None
                if boxes.id is not None:
                    ids = boxes.id.cpu().numpy()

                timestamp_ns = packet.received_monotonic_ns
                for index, coordinates_item in enumerate(coordinates):
                    track_id = None
                    if ids is not None:
                        track_id = int(ids[index])
                    person_confidence = float(confidences[index])
                    bbox = [float(value) for value in coordinates_item.tolist()]

                    observation = BibObservation(None, 0.0, "")
                    should_read_ocr = self._should_read_bib(track_id)
                    if self._ocr_reader is not None and should_read_ocr:
                        ocr_started = time.perf_counter()
                        try:
                            observation = read_bib_number(
                                frame,
                                bbox,
                                self._ocr_reader,
                            )
                        except Exception as exc:
                            self.runtime.record_ocr_error(
                                f"OCR dossard séquence {packet.sequence_id} : "
                                f"{type(exc).__name__}: {exc}"
                            )
                        finally:
                            ocr_ms += (time.perf_counter() - ocr_started) * 1000.0

                    if track_id is not None:
                        history = self._bib_history.get(track_id)
                        if history is None:
                            history = BibTrackHistory()
                            self._bib_history[track_id] = history
                        # Une frame sans OCR rafraîchit la présence du track sans
                        # ajouter artificiellement un vote dans l'historique.
                        bib_number, bib_stable, bib_confidence = history.add(
                            observation.number,
                            observation.confidence,
                            timestamp_ns,
                        )
                    else:
                        bib_number = observation.number
                        bib_stable = False
                        bib_confidence = observation.confidence

                    detections.append({
                        "bbox": bbox,
                        "track_id": track_id,
                        "confidence": person_confidence,
                        "bib_number": bib_number,
                        "bib_stable": bib_stable,
                        "bib_confidence": bib_confidence,
                        "raw_bib_number": observation.number,
                        "raw_bib_confidence": observation.confidence,
                    })

            self._prune_bib_history(packet.received_monotonic_ns)
            annotated = draw_detections(frame, detections)
            self.runtime.clear_error()
            self._last_logged_processing_signature = ""
        except Exception as exc:
            yolo_ms = (time.perf_counter() - yolo_started) * 1000.0
            signature = f"{type(exc).__name__}: {exc}"
            message = (
                f"Échec du traitement à la séquence {packet.sequence_id} : "
                f"{signature}"
            )
            self.runtime.record_processing_error(message)
            if self.frame_buffer.has_burst:
                self.frame_buffer.mark_burst_incomplete(message)
            if signature != self._last_logged_processing_signature:
                traceback.print_exc()
                self._last_logged_processing_signature = signature
            annotated = draw_detections(frame, detections) if detections else frame.copy()

        total_ms = (time.perf_counter() - started) * 1000.0
        latency_ms = max(
            0.0,
            (time.monotonic_ns() - packet.received_monotonic_ns) / 1_000_000.0,
        )
        self.runtime.record_result(
            packet=packet,
            mode=mode,
            yolo_ms=yolo_ms,
            ocr_ms=ocr_ms,
            total_processing_ms=total_ms,
            latency_ms=latency_ms,
            detections=detections,
            resolution=(int(frame.shape[1]), int(frame.shape[0])),
        )
        return frame, annotated, detections

    def _should_read_bib(self, track_id: Optional[int]) -> bool:
        """Cadence l'OCR à une lecture par personne toutes les N frames traitées."""

        frame_index = self._processed_frame_count
        if track_id is None:
            # Sans Track ID, impossible de stabiliser par personne : on limite
            # néanmoins la dépense OCR à la cadence globale configurée.
            return (frame_index - 1) % BIB_OCR_INTERVAL_FRAMES == 0

        last_frame = self._last_ocr_frame_by_track.get(track_id)
        if last_frame is None or frame_index - last_frame >= BIB_OCR_INTERVAL_FRAMES:
            self._last_ocr_frame_by_track[track_id] = frame_index
            return True
        return False

    def _prune_bib_history(self, now_ns: int) -> None:
        expiry_ns = 30_000_000_000
        stale_ids = [
            track_id
            for track_id, history in self._bib_history.items()
            if history.last_seen_ns and now_ns - history.last_seen_ns > expiry_ns
        ]
        for track_id in stale_ids:
            self._bib_history.pop(track_id, None)
            self._last_ocr_frame_by_track.pop(track_id, None)

    def _process_connection_events(self) -> None:
        """Surveille les déconnexions pendant un burst et son délai de reprise."""

        while True:
            try:
                connected, event_time_ns = self.receiver.connection_events.get_nowait()
            except queue.Empty:
                break

            if connected:
                deadline_ns = self._burst_disconnect_deadline_ns
                if deadline_ns is None:
                    continue
                if event_time_ns <= deadline_ns:
                    self._burst_disconnect_deadline_ns = None
                    self._last_status_change = (
                        "Caméra reconnectée — reprise du burst ; la coupure peut "
                        "avoir laissé des images manquantes"
                    )
                else:
                    self.frame_buffer.stop_burst_accepting(
                        "Délai de reconnexion expiré pendant le burst"
                    )
                    self._burst_disconnect_deadline_ns = None
                    self._last_status_change = (
                        "Burst interrompu : reconnexion arrivée après le délai maximal"
                    )
                continue

            if not self.frame_buffer.has_burst:
                continue
            self._burst_disconnect_deadline_ns = (
                event_time_ns + int(RECONNECT_TIMEOUT_SECONDS * 1_000_000_000)
            )
            self._last_status_change = (
                f"Caméra déconnectée pendant le burst — attente de reconnexion "
                f"({RECONNECT_TIMEOUT_SECONDS:.0f} s maximum)"
            )

    def _publish_display(
        self,
        packet: FramePacket,
        original: object,
        annotated: object,
    ) -> None:
        self.display_slot.publish(DisplayFrame(
            sequence_id=packet.sequence_id,
            received_wall_time_ns=packet.received_wall_time_ns,
            original_bgr=original,
            annotated_bgr=annotated,
        ))


def main() -> int:
    display_slot = LatestDisplaySlot()
    application = DetectionApplication(display_slot)
    try:
        application.load_model()
        application.load_ocr_reader()
    except Exception as exc:
        print(f"Impossible de démarrer ChronoLive Détection : {exc}")
        return 2

    application.start()
    print("Détection active. Fermer la fenêtre pour arrêter le module.")
    try:
        window = ApercuPC(
            display_slot=display_slot,
            status_provider=application.snapshot,
            on_close=application.stop,
        )
        window.run()
    finally:
        application.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
