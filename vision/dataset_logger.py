"""Opt-in local active-learning dataset logger for confirmed/corrected bib validations.

Zero heavy ML/CV imports at module load time. Writes verified crop JPEGs, optional
full-frame ring snapshots, and append-only JSONL labels under gitignored
``courses/vision_dataset/<race_stem>/`` for future custom ``yolo26-bib`` / OCR fine-tuning.
"""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import threading
from typing import Any, Optional
import uuid

from config import COURSES_DIR


def _safe_token(value: str) -> str:
    cleaned = "".join(ch for ch in str(value or "") if ch.isalnum() or ch in ("_", "-"))
    return cleaned or "race"


class ActiveLearningDatasetLogger:
    """Thread-safe local exporter turning commissaire validations into labeled training data."""

    def __init__(self, dataset_root: Optional[Path] = None) -> None:
        self._root = Path(dataset_root) if dataset_root is not None else (COURSES_DIR / "vision_dataset")
        self._lock = threading.Lock()

    @property
    def dataset_root(self) -> Path:
        return self._root

    def set_dataset_root(self, dataset_root: Path) -> None:
        with self._lock:
            self._root = Path(dataset_root)

    def log_validated_sample(
        self,
        *,
        race_stem: str,
        session_id: str,
        track_id: int,
        raw_bib: Optional[str],
        final_bib: str,
        decision: str,
        confidence: float,
        votes_count: int,
        crossing_frame: Optional[int],
        locked_timestamp: datetime,
        crop_jpegs: list[bytes],
        frame_jpeg: Optional[bytes] = None,
    ) -> Optional[dict[str, Any]]:
        """Persist crop/frame JPEGs and append a structured JSONL label entry."""
        if not final_bib:
            return None

        safe_race = _safe_token(race_stem)
        safe_sess = _safe_token(session_id)
        sample_id = f"{safe_sess}_t{int(track_id)}_{uuid.uuid4().hex[:8]}"

        with self._lock:
            race_dir = self._root / safe_race
            crops_dir = race_dir / "crops"
            frames_dir = race_dir / "frames"
            crops_dir.mkdir(parents=True, exist_ok=True)

            saved_crops: list[str] = []
            for idx, jpg in enumerate(crop_jpegs[:5]):
                if not jpg:
                    continue
                rel = f"crops/{sample_id}_{idx}.jpg"
                (race_dir / rel).write_bytes(bytes(jpg))
                saved_crops.append(rel)

            saved_frame: Optional[str] = None
            if frame_jpeg:
                frames_dir.mkdir(parents=True, exist_ok=True)
                rel_frame = f"frames/{sample_id}.jpg"
                (race_dir / rel_frame).write_bytes(bytes(frame_jpeg))
                saved_frame = rel_frame

            record: dict[str, Any] = {
                "sample_id": sample_id,
                "logged_at": datetime.now().isoformat(),
                "race": safe_race,
                "session_id": session_id,
                "track_id": int(track_id),
                "raw_bib": raw_bib,
                "final_bib": str(final_bib),
                "decision": str(decision),
                "was_corrected": bool(raw_bib is not None and str(raw_bib) != str(final_bib)),
                "confidence": round(float(confidence), 4),
                "votes_count": int(votes_count),
                "crossing_frame": int(crossing_frame) if crossing_frame is not None else None,
                "locked_timestamp": locked_timestamp.isoformat(),
                "crop_files": saved_crops,
                "frame_file": saved_frame,
            }
            manifest_path = race_dir / "manifest.jsonl"
            with manifest_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            return record
