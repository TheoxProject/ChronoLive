"""Non-blocking asynchronous Stage 2 OCR worker with per-track best-crop coalescing."""

from __future__ import annotations

import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

from config_detection import (
    BIB_MAX_DIGITS,
    BIB_MIN_DIGITS,
    BIB_OCR_MIN_CONFIDENCE,
    BIB_OCR_WORKERS,
)
from traitement_images import BibObservation, read_bib_from_crop


@dataclass(frozen=True, slots=True)
class BibOCRJob:
    """Single OCR evaluation request for a tracked rider's back-bib ROI crop."""

    track_id: int
    sequence_id: int
    timestamp_ns: int
    crop_bgr: np.ndarray
    sharpness: float
    bbox_area: float
    quality_score: float
    needs_confirmation: bool = True


ResultCallback = Callable[[BibOCRJob, BibObservation, float], None]


class AsyncBibOCRWorker:
    """Background OCR worker that coalesces pending jobs per Track ID.

    Stage 1 (YOLO + ByteTrack) submits crops without ever blocking on OCR.
    If a track produces a sharper or fresher crop before its previous pending
    job has been picked up, the stale pending job is replaced in place.
    """

    def __init__(
        self,
        ocr_reader: Optional[object],
        on_result: ResultCallback,
        *,
        engine_name: str = "unknown",
        min_confidence: float = BIB_OCR_MIN_CONFIDENCE,
        min_digits: int = BIB_MIN_DIGITS,
        max_digits: int = BIB_MAX_DIGITS,
        num_workers: int = BIB_OCR_WORKERS,
        reader_factory: Optional[Callable[[], object]] = None,
    ) -> None:
        self._ocr_reader = ocr_reader
        self._reader_factory = reader_factory
        self._on_result = on_result
        self.engine_name = engine_name
        self.min_confidence = float(min_confidence)
        self.min_digits = int(min_digits)
        self.max_digits = int(max_digits)
        self.num_workers = max(1, min(4, int(num_workers)))

        self._condition = threading.Condition()
        self._pending: OrderedDict[int, BibOCRJob] = OrderedDict()
        self._stop_requested = False
        self._threads: list[threading.Thread] = []
        self._thread: Optional[threading.Thread] = None

        self._jobs_submitted = 0
        self._jobs_completed = 0
        self._jobs_replaced = 0
        self._rec_only_hits = 0
        self._ocr_errors = 0
        self._last_ocr_ms = 0.0
        self._total_ocr_ms = 0.0
        self._last_error = ""

    @property
    def is_running(self) -> bool:
        return (
            not self._stop_requested
            and any(thread.is_alive() for thread in self._threads)
        )

    def set_reader(self, ocr_reader: Optional[object], engine_name: str) -> None:
        """Swap the active OCR engine safely when idle or restarting."""
        with self._condition:
            self._ocr_reader = ocr_reader
            self.engine_name = engine_name

    def start(self) -> None:
        """Start the background OCR thread pool if an OCR reader is configured."""
        if self._ocr_reader is None:
            return
        with self._condition:
            if any(thread.is_alive() for thread in self._threads):
                return
            self._stop_requested = False
            self._threads = []
            # When multiple workers are configured, create dedicated engine instances
            # for secondary threads so OpenVINO/ONNX requests never contend on one session.
            worker_readers: list[object] = [self._ocr_reader]
            if self.num_workers > 1 and self._reader_factory is not None:
                for _ in range(self.num_workers - 1):
                    try:
                        worker_readers.append(self._reader_factory())
                    except Exception:
                        break
            for index, reader in enumerate(worker_readers):
                thread = threading.Thread(
                    target=self._worker_loop,
                    args=(reader, index == 0),
                    name=f"chronolive-async-bib-ocr-{index + 1}",
                    daemon=True,
                )
                self._threads.append(thread)
                thread.start()
            self._thread = self._threads[0] if self._threads else None

    def stop(self, timeout: float = 3.0) -> None:
        """Request shutdown and wait briefly for active OCR jobs to finish."""
        with self._condition:
            self._stop_requested = True
            self._pending.clear()
            self._condition.notify_all()
            threads = list(self._threads)
        for thread in threads:
            if thread.is_alive():
                thread.join(timeout=timeout)

    def submit(self, job: BibOCRJob) -> bool:
        """Queue or coalesce an OCR job for ``job.track_id`` without blocking."""
        if self._ocr_reader is None:
            return False
        with self._condition:
            if self._stop_requested:
                return False
            self._jobs_submitted += 1
            existing = self._pending.get(job.track_id)
            if existing is not None:
                self._jobs_replaced += 1
                # Keep whichever pending crop is sharper/higher quality (or newer on tie).
                if job.quality_score >= existing.quality_score * 0.90:
                    self._pending[job.track_id] = job
            else:
                self._pending[job.track_id] = job
            self._condition.notify()
            return True

    def _worker_loop(
        self,
        worker_reader: Optional[object] = None,
        is_primary: bool = True,
    ) -> None:
        while True:
            with self._condition:
                while not self._pending and not self._stop_requested:
                    self._condition.wait(timeout=0.25)
                if self._stop_requested:
                    return
                if not self._pending:
                    continue
                # Prioritize unread/unconfirmed tracks first, then highest crop quality.
                best_track_id = max(
                    self._pending,
                    key=lambda tid: (
                        1 if self._pending[tid].needs_confirmation else 0,
                        self._pending[tid].quality_score,
                    ),
                )
                job = self._pending.pop(best_track_id)
                reader = self._ocr_reader if is_primary else worker_reader

            if reader is None:
                continue

            started = time.perf_counter()
            observation = BibObservation(None, 0.0, "")
            try:
                observation = read_bib_from_crop(
                    job.crop_bgr,
                    reader,
                    min_confidence=self.min_confidence,
                    min_digits=self.min_digits,
                    max_digits=self.max_digits,
                )
                duration_ms = (time.perf_counter() - started) * 1000.0
                with self._condition:
                    self._jobs_completed += 1
                    if observation.fast_path and observation.number is not None:
                        self._rec_only_hits += 1
                    self._last_ocr_ms = duration_ms
                    self._total_ocr_ms += duration_ms
                    self._last_error = ""
                self._on_result(job, observation, duration_ms)
            except Exception as exc:
                duration_ms = (time.perf_counter() - started) * 1000.0
                with self._condition:
                    self._ocr_errors += 1
                    self._last_ocr_ms = duration_ms
                    self._last_error = (
                        f"OCR dossard séquence {job.sequence_id} : "
                        f"{type(exc).__name__}: {exc}"
                    )

    def snapshot(self) -> dict[str, object]:
        """Return thread-safe OCR worker telemetry."""
        with self._condition:
            avg_ms = (
                self._total_ocr_ms / self._jobs_completed
                if self._jobs_completed > 0
                else 0.0
            )
            active_workers = len([t for t in self._threads if t.is_alive()])
            return {
                "ocr_engine": self.engine_name,
                "ocr_async_active": self.is_running,
                "ocr_workers": active_workers if active_workers > 0 else self.num_workers,
                "ocr_queue_depth": len(self._pending),
                "ocr_jobs_submitted": self._jobs_submitted,
                "ocr_jobs_completed": self._jobs_completed,
                "ocr_jobs_replaced": self._jobs_replaced,
                "ocr_rec_only_hits": self._rec_only_hits,
                "last_ocr_ms": self._last_ocr_ms,
                "avg_ocr_ms": avg_ms,
                "ocr_errors": self._ocr_errors,
                "ocr_last_error": self._last_error,
            }
