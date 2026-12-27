"""Commissaire Review Engine: idempotent track upserts, auto-accept gate, audit trail & undo.

Zero heavy ML/CV imports (no cv2, numpy, scipy, torch, ultralytics, openvino,
onnxruntime, rapidocr). Uses Pillow lazily only for encoding top-5 bib crop
thumbnails into JPEG files.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import io
import json
from pathlib import Path
import threading
from typing import Any, Callable, Optional

from config import COURSES_DIR, STATUT_ARRIVE, STATUT_PRET
import database as db_module
from models import Arrivee, Coureur, VisionDetection, VisionSettings
from vision.availability import get_default_backends, get_default_device
from vision.dataset_logger import ActiveLearningDatasetLogger
from vision.types import BibReadEvent, VALID_CROSSING_DIRECTIONS, normalize_compute_device

CONFIRMATION_MODES: tuple[str, ...] = ("manual_only", "hybrid_auto", "auto_all")
VALID_BIB_SIDES: tuple[str, ...] = ("auto", "left", "center", "right")
HUMAN_DECISIONS = frozenset({"confirmed", "corrected", "dismissed"})

REASON_BADGE_LABELS_FR: dict[str, str] = {
    "UNLISTED_BIB": "Hors liste",
    "LOW_CONFIDENCE": "Confiance faible",
    "LOW_AGREEMENT": "Accord faible",
    "FEW_VOTES": "Peu de votes",
    "DUPLICATE_COOLDOWN": "Doublon (cooldown)",
    "UNRESOLVED_BIB": "Dossard illisible",
    "NO_LINE_CROSSING": "Hors ligne d'arrivée",
    "ALREADY_FINISHED": "Déjà arrivé",
    "RIDER_NOT_READY": "Coureur non prêt",
    "MANUAL_MODE": "Mode manuel",
}


def levenshtein_distance(a: str, b: str) -> int:
    """Compute exact Levenshtein edit distance between two short strings."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if abs(len(a) - len(b)) > 2 and len(a) + len(b) > 8:
        return abs(len(a) - len(b))

    prev = list(range(len(b) + 1))
    for i, ch_a in enumerate(a, start=1):
        curr = [i]
        for j, ch_b in enumerate(b, start=1):
            cost = 0 if ch_a == ch_b else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def build_candidate_chips(
    raw_bib: Optional[str],
    top_candidates: list[tuple[str, float]],
    roster: dict[str, dict[str, Any]],
    *,
    max_chips: int = 6,
) -> list[dict[str, Any]]:
    """Combine OCR ``top_candidates`` and start-list edit-distance-1 matches into chips."""
    chips: list[dict[str, Any]] = []
    seen: set[str] = set()

    def _make_chip(bib: str, source: str, score: float) -> dict[str, Any]:
        rider = roster.get(bib)
        return {
            "bib": bib,
            "source": source,
            "score": round(float(score), 3),
            "in_start_list": rider is not None,
            "rider_name": f"{rider['prenom']} {rider['nom']}".strip() if rider else None,
            "rider_category": rider["categorie"] if rider else None,
            "rider_status": rider["statut"] if rider else None,
            "eligible": bool(
                rider is not None
                and rider["statut"] == STATUT_PRET
                and rider["has_start_time"]
                and not rider["has_arrival"]
            ),
        }

    for bib_val, score in top_candidates:
        bib = str(bib_val or "").strip()
        if not bib or bib in seen:
            continue
        seen.add(bib)
        chips.append(_make_chip(bib, "ocr", float(score)))
        if len(chips) >= max_chips:
            return chips

    if raw_bib and roster:
        ed1_matches: list[tuple[int, str]] = []
        for bib in sorted(roster.keys(), key=lambda x: (len(x), x)):
            if bib in seen:
                continue
            if abs(len(bib) - len(raw_bib)) > 1:
                continue
            if levenshtein_distance(raw_bib, bib) == 1:
                rider = roster[bib]
                priority = 0 if (rider["statut"] == STATUT_PRET and not rider["has_arrival"]) else 1
                ed1_matches.append((priority, bib))

        ed1_matches.sort(key=lambda item: (item[0], len(item[1]), item[1]))
        for _prio, bib in ed1_matches:
            seen.add(bib)
            chips.append(_make_chip(bib, "start_list_ed1", 0.0))
            if len(chips) >= max_chips:
                break

    return chips


def _encode_crop_to_jpeg(crop_bgr: Any, max_width: int = 260, quality: int = 85) -> Optional[bytes]:
    """Encode a BGR ndarray crop into compact JPEG bytes using Pillow (no cv2 required)."""
    if crop_bgr is None:
        return None
    try:
        from PIL import Image  # noqa: PLC0415

        if getattr(crop_bgr, "size", 0) == 0:
            return None
        if crop_bgr.ndim == 2:
            pil_img = Image.fromarray(crop_bgr)
        elif crop_bgr.shape[2] == 4:
            rgb = crop_bgr[:, :, :3][:, :, ::-1]
            pil_img = Image.fromarray(rgb)
        else:
            rgb = crop_bgr[:, :, ::-1]
            pil_img = Image.fromarray(rgb)

        w, h = pil_img.size
        if w > max_width and w > 0:
            new_h = max(16, int(round(h * (max_width / float(w)))))
            pil_img = pil_img.resize((max_width, new_h), Image.Resampling.BILINEAR)

        buf = io.BytesIO()
        pil_img.save(buf, format="JPEG", quality=quality, optimize=False)
        return buf.getvalue()
    except Exception:
        return None


def _safe_session_token(session_id: str) -> str:
    cleaned = "".join(ch for ch in str(session_id) if ch.isalnum() or ch in ("_", "-"))
    return cleaned or "session"


@dataclass
class _MemoryDetection:
    """In-memory detection record used when no race SQLite DB is loaded yet."""

    id: int
    session_id: str
    track_id: int
    raw_detected_bib: Optional[str] = None
    final_bib: Optional[str] = None
    track_status: str = "unresolved"
    decision: str = "pending_review"
    reason_badges: list[str] = field(default_factory=list)
    top_candidates: list[list[Any]] = field(default_factory=list)
    votes_count: int = 0
    confidence: float = 0.0
    agreement_ratio: float = 0.0
    weighted_agreement: float = 0.0
    in_start_list: Optional[bool] = None
    first_seen_frame: int = 0
    last_seen_frame: int = 0
    first_seen_ts_s: float = 0.0
    last_seen_ts_s: float = 0.0
    crossing_frame: Optional[int] = None
    crossing_ts_s: Optional[float] = None
    best_frame_idx: int = 0
    best_sharpness: float = 0.0
    locked_timestamp: datetime = field(default_factory=datetime.now)
    timestamp_locked_by_crossing: bool = False
    is_finalized: bool = False
    arrivee_id: Optional[int] = None
    crop_paths: list[str] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    reviewed_at: Optional[datetime] = None


class CommissaireReviewEngine:
    """Manages per-race settings, auto-accept gating, review queue, audit trail & undo."""

    def __init__(
        self,
        *,
        on_change: Optional[Callable[[], None]] = None,
        crops_root: Optional[Path] = None,
        dataset_root: Optional[Path] = None,
        frame_lookup: Optional[Callable[[int], Optional[bytes]]] = None,
    ) -> None:
        self._lock = threading.RLock()
        self._on_change = on_change
        self._crops_root = Path(crops_root) if crops_root is not None else (COURSES_DIR / "vision_crops")
        self.dataset_logger = ActiveLearningDatasetLogger(dataset_root=dataset_root)
        self._frame_lookup = frame_lookup
        self._revision = 0

        default_det, default_ocr = get_default_backends()
        self._mem_settings: dict[str, Any] = {
            "detector_backend": default_det,
            "ocr_backend": default_ocr,
            "device": get_default_device(),
            "detector_device": get_default_device(),
            "ocr_device": get_default_device(),
            "bib_side": "auto",
            "finish_line_y": None,
            "finish_line": None,
            "crossing_direction": "any",
            "confirmation_mode": "hybrid_auto",
            "auto_min_votes": 3,
            "auto_min_confidence": 0.80,
            "auto_min_agreement": 0.80,
            "require_start_list_for_auto": True,
            "duplicate_bib_cooldown_s": 30.0,
            "enable_text_det_fallback": True,
            "enable_dataset_logging": False,
            "roi_zone": None,
        }
        self._mem_detections: dict[tuple[str, int], _MemoryDetection] = {}
        self._mem_by_id: dict[int, _MemoryDetection] = {}
        self._mem_next_id = 1
        self._mem_crops: dict[tuple[str, int, int], bytes] = {}
        self._undo_stack: deque[int] = deque(maxlen=200)
        # Tracks recent accepted bib timestamps: bib -> list[(detection_id, locked_timestamp)]
        self._recent_accepted_bibs: dict[str, list[tuple[int, datetime]]] = {}

    @property
    def revision(self) -> int:
        with self._lock:
            return self._revision

    def _bump(self) -> None:
        with self._lock:
            self._revision += 1
        if self._on_change is not None:
            try:
                self._on_change()
            except Exception:
                pass

    def _active_race_stem(self) -> str:
        eng = db_module.engine
        if eng is not None:
            raw = getattr(eng.url, "database", None)
            if raw and raw != ":memory:":
                return _safe_session_token(Path(raw).stem)
        return "active_race"

    def _ensure_tables(self) -> bool:
        if not db_module.base_est_initialisee() or db_module.engine is None:
            return False
        VisionSettings.__table__.create(bind=db_module.engine, checkfirst=True)
        VisionDetection.__table__.create(bind=db_module.engine, checkfirst=True)
        # Auto-migrate older race DBs lacking newer VisionSettings columns.
        try:
            with db_module.engine.begin() as conn:
                cols = {
                    str(row[1])
                    for row in conn.exec_driver_sql("PRAGMA table_info(vision_settings)").fetchall()
                }
                if "enable_text_det_fallback" not in cols:
                    conn.exec_driver_sql(
                        "ALTER TABLE vision_settings "
                        "ADD COLUMN enable_text_det_fallback BOOLEAN NOT NULL DEFAULT 1"
                    )
                if "device" not in cols:
                    conn.exec_driver_sql(
                        "ALTER TABLE vision_settings "
                        "ADD COLUMN device VARCHAR NOT NULL DEFAULT 'auto'"
                    )
                if "detector_device" not in cols:
                    conn.exec_driver_sql(
                        "ALTER TABLE vision_settings "
                        "ADD COLUMN detector_device VARCHAR NOT NULL DEFAULT 'auto'"
                    )
                    conn.exec_driver_sql(
                        "UPDATE vision_settings SET detector_device = device "
                        "WHERE device IS NOT NULL AND device != 'auto'"
                    )
                if "ocr_device" not in cols:
                    conn.exec_driver_sql(
                        "ALTER TABLE vision_settings "
                        "ADD COLUMN ocr_device VARCHAR NOT NULL DEFAULT 'auto'"
                    )
                    conn.exec_driver_sql(
                        "UPDATE vision_settings SET ocr_device = device "
                        "WHERE device IS NOT NULL AND device != 'auto'"
                    )
                if "finish_line_json" not in cols:
                    conn.exec_driver_sql(
                        "ALTER TABLE vision_settings ADD COLUMN finish_line_json TEXT"
                    )
                if "crossing_direction" not in cols:
                    conn.exec_driver_sql(
                        "ALTER TABLE vision_settings "
                        "ADD COLUMN crossing_direction VARCHAR NOT NULL DEFAULT 'any'"
                    )
                if "enable_dataset_logging" not in cols:
                    conn.exec_driver_sql(
                        "ALTER TABLE vision_settings "
                        "ADD COLUMN enable_dataset_logging BOOLEAN NOT NULL DEFAULT 0"
                    )
        except Exception:
            pass
        return True

    def _settings_to_dict(self, row: VisionSettings) -> dict[str, Any]:
        roi_zone = None
        if row.roi_zone_json:
            try:
                parsed = json.loads(row.roi_zone_json)
                if isinstance(parsed, list) and len(parsed) == 4:
                    roi_zone = [float(v) for v in parsed]
            except (ValueError, TypeError):
                roi_zone = None
        base_dev = normalize_compute_device(getattr(row, "device", "auto"))
        det_dev = normalize_compute_device(getattr(row, "detector_device", None) or base_dev)
        ocr_dev = normalize_compute_device(getattr(row, "ocr_device", None) or base_dev)
        finish_line = None
        raw_fl = getattr(row, "finish_line_json", None)
        if raw_fl:
            try:
                parsed_fl = json.loads(raw_fl)
                if (
                    isinstance(parsed_fl, list)
                    and len(parsed_fl) == 2
                    and all(isinstance(pt, list) and len(pt) == 2 for pt in parsed_fl)
                ):
                    finish_line = [
                        [float(parsed_fl[0][0]), float(parsed_fl[0][1])],
                        [float(parsed_fl[1][0]), float(parsed_fl[1][1])],
                    ]
            except (ValueError, TypeError):
                finish_line = None
        crossing_dir = str(getattr(row, "crossing_direction", "any") or "any").strip().lower()
        if crossing_dir not in VALID_CROSSING_DIRECTIONS:
            crossing_dir = "any"
        return {
            "detector_backend": row.detector_backend,
            "ocr_backend": row.ocr_backend,
            "device": det_dev,
            "detector_device": det_dev,
            "ocr_device": ocr_dev,
            "bib_side": row.bib_side,
            "finish_line_y": float(row.finish_line_y) if row.finish_line_y is not None else None,
            "finish_line": finish_line,
            "crossing_direction": crossing_dir,
            "confirmation_mode": row.confirmation_mode,
            "auto_min_votes": int(row.auto_min_votes),
            "auto_min_confidence": float(row.auto_min_confidence),
            "auto_min_agreement": float(row.auto_min_agreement),
            "require_start_list_for_auto": bool(row.require_start_list_for_auto),
            "duplicate_bib_cooldown_s": float(row.duplicate_bib_cooldown_s),
            "enable_text_det_fallback": bool(getattr(row, "enable_text_det_fallback", True)),
            "enable_dataset_logging": bool(getattr(row, "enable_dataset_logging", False)),
            "roi_zone": roi_zone,
        }

    def get_settings(self) -> dict[str, Any]:
        """Return persisted per-race vision settings (or in-memory defaults pre-race)."""
        with self._lock:
            if not self._ensure_tables():
                return dict(self._mem_settings)
            session = db_module.Session()
            try:
                row = session.query(VisionSettings).filter_by(id=1).first()
                if row is None:
                    default_det, default_ocr = get_default_backends()
                    default_dev = get_default_device()
                    row = VisionSettings(
                        id=1,
                        detector_backend=default_det,
                        ocr_backend=default_ocr,
                        device=default_dev,
                        detector_device=default_dev,
                        ocr_device=default_dev,
                        bib_side="auto",
                        finish_line_y=None,
                        confirmation_mode="hybrid_auto",
                        auto_min_votes=3,
                        auto_min_confidence=0.80,
                        auto_min_agreement=0.80,
                        require_start_list_for_auto=True,
                        duplicate_bib_cooldown_s=30.0,
                        enable_text_det_fallback=True,
                        roi_zone_json=None,
                        updated_at=datetime.now(),
                    )
                    session.add(row)
                    session.commit()
                return self._settings_to_dict(row)
            finally:
                session.close()

    def update_settings(self, updates: dict[str, Any]) -> dict[str, Any]:
        """Validate and persist updated vision / confirmation settings."""
        if not isinstance(updates, dict):
            raise ValueError("Paramètres JSON invalides.")

        validated: dict[str, Any] = {}
        if "detector_backend" in updates and updates["detector_backend"]:
            validated["detector_backend"] = str(updates["detector_backend"]).strip()
        if "ocr_backend" in updates and updates["ocr_backend"]:
            validated["ocr_backend"] = str(updates["ocr_backend"]).strip()
        if "device" in updates and updates["device"] is not None:
            dev = normalize_compute_device(str(updates["device"]))
            validated["device"] = dev
            if "detector_device" not in updates:
                validated["detector_device"] = dev
            if "ocr_device" not in updates:
                validated["ocr_device"] = dev
        if "detector_device" in updates and updates["detector_device"] is not None:
            det_dev = normalize_compute_device(str(updates["detector_device"]))
            validated["detector_device"] = det_dev
            validated["device"] = det_dev
        if "ocr_device" in updates and updates["ocr_device"] is not None:
            validated["ocr_device"] = normalize_compute_device(str(updates["ocr_device"]))
        if "bib_side" in updates and updates["bib_side"] is not None:
            side = str(updates["bib_side"]).strip().lower()
            if side not in VALID_BIB_SIDES:
                raise ValueError(f"Côté de dossard invalide ({side}).")
            validated["bib_side"] = side
        if "confirmation_mode" in updates and updates["confirmation_mode"] is not None:
            mode = str(updates["confirmation_mode"]).strip().lower()
            if mode not in CONFIRMATION_MODES:
                raise ValueError(f"Mode de confirmation invalide ({mode}).")
            validated["confirmation_mode"] = mode
        if "finish_line_y" in updates:
            val = updates["finish_line_y"]
            if val is None or val == "":
                validated["finish_line_y"] = None
            else:
                fval = float(val)
                if fval <= 0.0:
                    validated["finish_line_y"] = None
                else:
                    validated["finish_line_y"] = fval
                    if "finish_line" not in updates:
                        validated["finish_line"] = None
        if "finish_line" in updates:
            raw_fl = updates["finish_line"]
            if raw_fl is None:
                validated["finish_line"] = None
            else:
                if (
                    not isinstance(raw_fl, (list, tuple))
                    or len(raw_fl) != 2
                    or not all(isinstance(pt, (list, tuple)) and len(pt) == 2 for pt in raw_fl)
                ):
                    raise ValueError("finish_line doit contenir 2 points [[x1, y1], [x2, y2]].")
                x1 = max(0.0, min(1.0, float(raw_fl[0][0])))
                y1 = max(0.0, min(1.0, float(raw_fl[0][1])))
                x2 = max(0.0, min(1.0, float(raw_fl[1][0])))
                y2 = max(0.0, min(1.0, float(raw_fl[1][1])))
                if ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5 < 0.03:
                    raise ValueError("La ligne d'arrivée 2D est trop courte.")
                validated["finish_line"] = [[x1, y1], [x2, y2]]
                if "finish_line_y" not in updates:
                    validated["finish_line_y"] = None
        if "crossing_direction" in updates and updates["crossing_direction"] is not None:
            cdir = str(updates["crossing_direction"]).strip().lower()
            if cdir not in VALID_CROSSING_DIRECTIONS:
                raise ValueError(f"Direction de franchissement invalide ({cdir}).")
            validated["crossing_direction"] = cdir
        if "auto_min_votes" in updates and updates["auto_min_votes"] is not None:
            votes = int(updates["auto_min_votes"])
            if votes < 1 or votes > 50:
                raise ValueError("auto_min_votes doit être entre 1 et 50.")
            validated["auto_min_votes"] = votes
        if "auto_min_confidence" in updates and updates["auto_min_confidence"] is not None:
            conf = float(updates["auto_min_confidence"])
            if not 0.0 <= conf <= 1.0:
                raise ValueError("auto_min_confidence doit être entre 0 et 1.")
            validated["auto_min_confidence"] = conf
        if "auto_min_agreement" in updates and updates["auto_min_agreement"] is not None:
            agr = float(updates["auto_min_agreement"])
            if not 0.0 <= agr <= 1.0:
                raise ValueError("auto_min_agreement doit être entre 0 et 1.")
            validated["auto_min_agreement"] = agr
        if "require_start_list_for_auto" in updates:
            validated["require_start_list_for_auto"] = bool(updates["require_start_list_for_auto"])
        if "enable_text_det_fallback" in updates:
            validated["enable_text_det_fallback"] = bool(updates["enable_text_det_fallback"])
        if "enable_dataset_logging" in updates:
            validated["enable_dataset_logging"] = bool(updates["enable_dataset_logging"])
        if "duplicate_bib_cooldown_s" in updates and updates["duplicate_bib_cooldown_s"] is not None:
            cooldown = float(updates["duplicate_bib_cooldown_s"])
            if cooldown < 0.0:
                raise ValueError("duplicate_bib_cooldown_s doit être >= 0.")
            validated["duplicate_bib_cooldown_s"] = cooldown
        if "roi_zone" in updates:
            raw_roi = updates["roi_zone"]
            if raw_roi is None:
                validated["roi_zone"] = None
            else:
                if not isinstance(raw_roi, (list, tuple)) or len(raw_roi) != 4:
                    raise ValueError("roi_zone doit contenir 4 valeurs [x1, y1, x2, y2].")
                x1, y1, x2, y2 = (max(0.0, min(1.0, float(v))) for v in raw_roi)
                nx1, nx2 = min(x1, x2), max(x1, x2)
                ny1, ny2 = min(y1, y2), max(y1, y2)
                if (nx2 - nx1) < 0.04 or (ny2 - ny1) < 0.04:
                    raise ValueError("La zone ROI est trop petite.")
                validated["roi_zone"] = [nx1, ny1, nx2, ny2]

        with self._lock:
            if not self._ensure_tables():
                self._mem_settings.update(validated)
                result = dict(self._mem_settings)
            else:
                session = db_module.Session()
                try:
                    row = session.query(VisionSettings).filter_by(id=1).first()
                    if row is None:
                        default_det, default_ocr = get_default_backends()
                        row = VisionSettings(
                            id=1,
                            detector_backend=default_det,
                            ocr_backend=default_ocr,
                        )
                        session.add(row)
                    for key, value in validated.items():
                        if key == "roi_zone":
                            row.roi_zone_json = json.dumps(value) if value is not None else None
                        elif key == "finish_line":
                            row.finish_line_json = json.dumps(value) if value is not None else None
                        else:
                            setattr(row, key, value)
                    row.updated_at = datetime.now()
                    session.commit()
                    result = self._settings_to_dict(row)
                except Exception:
                    session.rollback()
                    raise
                finally:
                    session.close()

        self._bump()
        return result

    def load_race_roster(self) -> dict[str, dict[str, Any]]:
        """Read active race start-list bibs and rider metadata from SQLite."""
        if not db_module.base_est_initialisee():
            return {}
        session = db_module.Session()
        try:
            riders = (
                session.query(Coureur)
                .filter(Coureur.dossard.isnot(None))
                .all()
            )
            arrived_bibs = {
                int(row[0])
                for row in session.query(Arrivee.dossard_coureur)
                .filter(Arrivee.dossard_coureur.isnot(None))
                .all()
            }
            roster: dict[str, dict[str, Any]] = {}
            for rider in riders:
                bib_str = str(rider.dossard).strip()
                if not bib_str:
                    continue
                roster[bib_str] = {
                    "dossard": int(rider.dossard),
                    "nom": rider.nom,
                    "prenom": rider.prenom,
                    "categorie": rider.categorie or "",
                    "statut": rider.statut,
                    "has_start_time": rider.heure_depart is not None,
                    "has_arrival": int(rider.dossard) in arrived_bibs,
                }
            return roster
        except Exception:
            return {}
        finally:
            session.close()

    def save_top_crops(
        self,
        session_id: str,
        track_id: int,
        top_crops: list[dict[str, Any]],
    ) -> list[str]:
        """Persist up to 5 sharpest crop JPEG thumbnails (disk in race mode, RAM pre-race)."""
        if not top_crops:
            return []
        safe_sess = _safe_session_token(session_id)
        use_disk = db_module.base_est_initialisee()
        saved_refs: list[str] = []

        if use_disk:
            target_dir = self._crops_root / self._active_race_stem() / safe_sess
            target_dir.mkdir(parents=True, exist_ok=True)
        else:
            target_dir = None

        for idx, entry in enumerate(top_crops[:5]):
            jpeg = _encode_crop_to_jpeg(entry.get("crop_bgr"))
            if jpeg is None:
                continue
            if use_disk and target_dir is not None:
                fname = f"track_{int(track_id)}_{idx}.jpg"
                (target_dir / fname).write_bytes(jpeg)
                saved_refs.append(fname)
            else:
                with self._lock:
                    self._mem_crops[(safe_sess, int(track_id), idx)] = jpeg
                saved_refs.append(f"mem:{idx}")

        return saved_refs

    def get_crop_jpeg(self, session_id: str, track_id: int, index: int) -> Optional[bytes]:
        """Retrieve a saved crop thumbnail JPEG by ``(session_id, track_id, index)``."""
        safe_sess = _safe_session_token(session_id)
        if index < 0 or index >= 5:
            return None

        if db_module.base_est_initialisee():
            candidate = (
                self._crops_root
                / self._active_race_stem()
                / safe_sess
                / f"track_{int(track_id)}_{int(index)}.jpg"
            )
            if candidate.is_file():
                try:
                    return candidate.read_bytes()
                except OSError:
                    return None

        with self._lock:
            return self._mem_crops.get((safe_sess, int(track_id), int(index)))

    def _is_in_duplicate_cooldown(
        self,
        bib: str,
        locked_ts: datetime,
        cooldown_s: float,
        exclude_detection_id: Optional[int] = None,
    ) -> bool:
        if cooldown_s <= 0.0 or not bib:
            return False

        # Check in-memory cache first.
        with self._lock:
            entries = self._recent_accepted_bibs.get(bib, [])
            for det_id, acc_ts in entries:
                if exclude_detection_id is not None and det_id == exclude_detection_id:
                    continue
                if abs((locked_ts - acc_ts).total_seconds()) <= cooldown_s:
                    return True

        # Check persisted DB rows so cooldown also holds across restarts.
        if db_module.base_est_initialisee() and self._ensure_tables():
            session = db_module.Session()
            try:
                rows = (
                    session.query(VisionDetection.id, VisionDetection.locked_timestamp)
                    .filter(
                        VisionDetection.final_bib == bib,
                        VisionDetection.decision.in_(("auto_accepted", "confirmed", "corrected")),
                    )
                    .all()
                )
                for row_id, row_ts in rows:
                    if exclude_detection_id is not None and row_id == exclude_detection_id:
                        continue
                    if row_ts is not None and abs((locked_ts - row_ts).total_seconds()) <= cooldown_s:
                        return True
            finally:
                session.close()
        return False

    def _record_accepted_bib(self, bib: Optional[str], detection_id: int, locked_ts: datetime) -> None:
        if not bib:
            return
        with self._lock:
            bucket = self._recent_accepted_bibs.setdefault(bib, [])
            bucket = [(did, ts) for did, ts in bucket if did != detection_id]
            bucket.append((detection_id, locked_ts))
            self._recent_accepted_bibs[bib] = bucket[-20:]

    def _clear_accepted_bib(self, detection_id: int) -> None:
        with self._lock:
            for bib in list(self._recent_accepted_bibs.keys()):
                filtered = [
                    (did, ts) for did, ts in self._recent_accepted_bibs[bib] if did != detection_id
                ]
                if filtered:
                    self._recent_accepted_bibs[bib] = filtered
                else:
                    self._recent_accepted_bibs.pop(bib, None)

    def _evaluate_gate(
        self,
        event: BibReadEvent,
        settings: dict[str, Any],
        roster: dict[str, dict[str, Any]],
        locked_ts: datetime,
        *,
        detection_id: Optional[int] = None,
    ) -> tuple[bool, list[str]]:
        """Evaluate the confirmation mode gate and return ``(auto_accept, reason_badges)``."""
        badges: list[str] = []
        mode = settings["confirmation_mode"]
        bib = (event.bib_number or "").strip()

        if not bib or event.status == "unresolved":
            badges.append("UNRESOLVED_BIB")
        if event.votes_count < int(settings["auto_min_votes"]):
            badges.append("FEW_VOTES")
        if event.confidence < float(settings["auto_min_confidence"]):
            badges.append("LOW_CONFIDENCE")
        if event.weighted_agreement < float(settings["auto_min_agreement"]):
            badges.append("LOW_AGREEMENT")

        has_start_list = len(roster) > 0
        if has_start_list and bib and bib not in roster:
            badges.append("UNLISTED_BIB")
        has_finish_line = (
            settings.get("finish_line") is not None
            or settings.get("finish_line_y") is not None
        )
        if has_finish_line and event.crossing_ts_s is None:
            badges.append("NO_LINE_CROSSING")
        if bib and self._is_in_duplicate_cooldown(
            bib,
            locked_ts,
            float(settings["duplicate_bib_cooldown_s"]),
            exclude_detection_id=detection_id,
        ):
            badges.append("DUPLICATE_COOLDOWN")

        if bib and bib in roster:
            rider = roster[bib]
            if rider["has_arrival"] or rider["statut"] == STATUT_ARRIVE:
                badges.append("ALREADY_FINISHED")
            elif rider["statut"] != STATUT_PRET or not rider["has_start_time"]:
                badges.append("RIDER_NOT_READY")

        # Cannot auto-classify without an active race database.
        if not db_module.base_est_initialisee():
            return False, badges

        if mode == "manual_only":
            if "MANUAL_MODE" not in badges:
                badges.append("MANUAL_MODE")
            return False, badges

        if mode == "hybrid_auto":
            blocking = set(badges)
            if not (has_start_list and bool(settings["require_start_list_for_auto"])):
                # Note: DB classification still requires the rider to exist and be ready.
                blocking.discard("UNLISTED_BIB")
            can_auto = (
                event.status == "confirmed"
                and bool(bib)
                and not blocking
                and (bib in roster)
            )
            return can_auto, badges

        if mode == "auto_all":
            hard_blockers = {
                "UNRESOLVED_BIB",
                "UNLISTED_BIB",
                "NO_LINE_CROSSING",
                "DUPLICATE_COOLDOWN",
                "ALREADY_FINISHED",
                "RIDER_NOT_READY",
            }
            can_auto = (
                event.status == "confirmed"
                and bool(bib)
                and not (set(badges) & hard_blockers)
                and (bib in roster)
            )
            return can_auto, badges

        return False, badges

    def _compute_locked_ts(
        self,
        event: BibReadEvent,
        anchor_wall_dt: datetime,
        existing_ts: Optional[datetime],
        existing_locked_by_crossing: bool,
    ) -> tuple[datetime, bool]:
        if existing_locked_by_crossing and existing_ts is not None:
            return existing_ts, True
        if event.crossing_ts_s is not None:
            return anchor_wall_dt + timedelta(seconds=float(event.crossing_ts_s)), True
        if existing_ts is not None:
            return existing_ts, False
        fallback_s = (
            event.best_frame_ts_s
            if event.best_frame_ts_s is not None
            else event.last_seen_ts_s
        )
        return anchor_wall_dt + timedelta(seconds=float(fallback_s)), False

    def handle_track_event(
        self,
        session_id: str,
        event: BibReadEvent,
        top_crops: list[dict[str, Any]],
        *,
        is_final: bool = False,
        anchor_wall_dt: Optional[datetime] = None,
    ) -> dict[str, Any]:
        """Idempotently upsert ``(session_id, track_id)``, preserving human decisions & locked times."""
        from modules.chronometrage import enregistrer_arrivee_auto  # noqa: PLC0415

        anchor = anchor_wall_dt or datetime.now()
        settings = self.get_settings()
        roster = self.load_race_roster()
        crop_refs = self.save_top_crops(session_id, event.track_id, top_crops)
        raw_cands = [[str(b), float(w)] for b, w in event.top_candidates]
        now = datetime.now()

        with self._lock:
            if not self._ensure_tables():
                return self._handle_memory_event(
                    session_id,
                    event,
                    crop_refs,
                    raw_cands,
                    settings,
                    roster,
                    is_final=is_final,
                    anchor=anchor,
                    now=now,
                )

            session = db_module.Session()
            try:
                row = (
                    session.query(VisionDetection)
                    .filter_by(session_id=session_id, track_id=int(event.track_id))
                    .first()
                )

                if row is not None and row.decision in HUMAN_DECISIONS:
                    # Strict human precedence: never overwrite operator decisions or locked timestamp.
                    if is_final and not row.is_finalized:
                        row.is_finalized = True
                        row.updated_at = now
                        session.commit()
                    return self._serialize_db_row(row, roster)

                if row is None:
                    locked_ts, locked_by_cross = self._compute_locked_ts(
                        event, anchor, None, False
                    )
                    row = VisionDetection(
                        session_id=session_id,
                        track_id=int(event.track_id),
                        created_at=now,
                        updated_at=now,
                        locked_timestamp=locked_ts,
                        timestamp_locked_by_crossing=locked_by_cross,
                        decision="pending_review",
                    )
                    session.add(row)
                    session.flush()
                else:
                    locked_ts, locked_by_cross = self._compute_locked_ts(
                        event,
                        anchor,
                        row.locked_timestamp,
                        bool(row.timestamp_locked_by_crossing),
                    )
                    row.locked_timestamp = locked_ts
                    row.timestamp_locked_by_crossing = locked_by_cross

                # Update telemetry fields.
                row.track_status = event.status
                row.votes_count = int(event.votes_count)
                row.confidence = float(event.confidence)
                row.agreement_ratio = float(event.agreement_ratio)
                row.weighted_agreement = float(event.weighted_agreement)
                row.in_start_list = event.in_start_list
                row.first_seen_frame = int(event.first_seen_frame)
                row.last_seen_frame = int(event.last_seen_frame)
                row.first_seen_ts_s = float(event.first_seen_ts_s)
                row.last_seen_ts_s = float(event.last_seen_ts_s)
                row.crossing_frame = event.crossing_frame
                row.crossing_ts_s = event.crossing_ts_s
                row.best_frame_idx = int(event.best_frame_idx)
                row.best_sharpness = float(event.best_sharpness)
                row.top_candidates_json = json.dumps(raw_cands)
                if crop_refs:
                    row.crop_paths_json = json.dumps(crop_refs)
                if is_final:
                    row.is_finalized = True
                row.updated_at = now

                if row.decision == "auto_accepted":
                    # Already classified automatically; never create duplicate Arrivee.
                    session.commit()
                    result = self._serialize_db_row(row, roster)
                    self._bump()
                    return result

                row.raw_detected_bib = event.bib_number
                auto_accept, badges = self._evaluate_gate(
                    event,
                    settings,
                    roster,
                    row.locked_timestamp,
                    detection_id=row.id,
                )
                row.reason_badges_json = json.dumps(badges)

                if auto_accept and event.bib_number:
                    row_id = row.id
                    locked_ts_val = row.locked_timestamp
                    session.commit()
                    try:
                        arrivee = enregistrer_arrivee_auto(
                            int(event.bib_number),
                            locked_ts_val,
                        )
                        row = session.query(VisionDetection).filter_by(id=row_id).first()
                        row.decision = "auto_accepted"
                        row.final_bib = str(event.bib_number)
                        row.arrivee_id = arrivee.id
                        row.reviewed_at = now
                        self._record_accepted_bib(row.final_bib, row.id, locked_ts_val)
                        self._undo_stack.append(row.id)
                    except ValueError:
                        row = session.query(VisionDetection).filter_by(id=row_id).first()
                        badges = list(badges)
                        if "RIDER_NOT_READY" not in badges and "ALREADY_FINISHED" not in badges:
                            badges.append("RIDER_NOT_READY")
                        row.reason_badges_json = json.dumps(badges)
                        row.decision = "pending_review"
                else:
                    row.decision = "pending_review"

                session.commit()
                result = self._serialize_db_row(row, roster)
            except Exception:
                session.rollback()
                raise
            finally:
                session.close()

        self._bump()
        return result

    def _handle_memory_event(
        self,
        session_id: str,
        event: BibReadEvent,
        crop_refs: list[str],
        raw_cands: list[list[Any]],
        settings: dict[str, Any],
        roster: dict[str, dict[str, Any]],
        *,
        is_final: bool,
        anchor: datetime,
        now: datetime,
    ) -> dict[str, Any]:
        key = (session_id, int(event.track_id))
        rec = self._mem_detections.get(key)
        if rec is not None and rec.decision in HUMAN_DECISIONS:
            if is_final:
                rec.is_finalized = True
            return self._serialize_mem_row(rec, roster)

        if rec is None:
            locked_ts, locked_by_cross = self._compute_locked_ts(event, anchor, None, False)
            rec = _MemoryDetection(
                id=self._mem_next_id,
                session_id=session_id,
                track_id=int(event.track_id),
                locked_timestamp=locked_ts,
                timestamp_locked_by_crossing=locked_by_cross,
                created_at=now,
                updated_at=now,
            )
            self._mem_next_id += 1
            self._mem_detections[key] = rec
            self._mem_by_id[rec.id] = rec
        else:
            locked_ts, locked_by_cross = self._compute_locked_ts(
                event, anchor, rec.locked_timestamp, rec.timestamp_locked_by_crossing
            )
            rec.locked_timestamp = locked_ts
            rec.timestamp_locked_by_crossing = locked_by_cross

        rec.raw_detected_bib = event.bib_number
        rec.track_status = event.status
        rec.votes_count = int(event.votes_count)
        rec.confidence = float(event.confidence)
        rec.agreement_ratio = float(event.agreement_ratio)
        rec.weighted_agreement = float(event.weighted_agreement)
        rec.in_start_list = event.in_start_list
        rec.first_seen_frame = int(event.first_seen_frame)
        rec.last_seen_frame = int(event.last_seen_frame)
        rec.first_seen_ts_s = float(event.first_seen_ts_s)
        rec.last_seen_ts_s = float(event.last_seen_ts_s)
        rec.crossing_frame = event.crossing_frame
        rec.crossing_ts_s = event.crossing_ts_s
        rec.best_frame_idx = int(event.best_frame_idx)
        rec.best_sharpness = float(event.best_sharpness)
        rec.top_candidates = raw_cands
        if crop_refs:
            rec.crop_paths = crop_refs
        if is_final:
            rec.is_finalized = True
        rec.updated_at = now
        _auto, badges = self._evaluate_gate(event, settings, roster, rec.locked_timestamp, detection_id=rec.id)
        rec.reason_badges = badges
        rec.decision = "pending_review"
        result = self._serialize_mem_row(rec, roster)
        self._bump()
        return result

    def _serialize_common(
        self,
        *,
        det_id: int,
        session_id: str,
        track_id: int,
        raw_bib: Optional[str],
        final_bib: Optional[str],
        track_status: str,
        decision: str,
        reason_badges: list[str],
        top_candidates: list[list[Any]],
        votes_count: int,
        confidence: float,
        agreement_ratio: float,
        weighted_agreement: float,
        in_start_list: Optional[bool],
        first_seen_frame: int,
        last_seen_frame: int,
        crossing_frame: Optional[int],
        crossing_ts_s: Optional[float],
        best_frame_idx: int,
        best_sharpness: float,
        locked_timestamp: datetime,
        timestamp_locked_by_crossing: bool,
        is_finalized: bool,
        arrivee_id: Optional[int],
        crop_refs: list[str],
        reviewed_at: Optional[datetime],
        roster: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        display_bib = final_bib or raw_bib
        rider = roster.get(display_bib) if display_bib else None
        cand_tuples = [(str(c[0]), float(c[1])) for c in top_candidates if len(c) >= 2]
        chips = build_candidate_chips(raw_bib, cand_tuples, roster)
        crop_urls = [
            f"/detection/crops/{_safe_session_token(session_id)}/{int(track_id)}/{idx}.jpg"
            for idx in range(len(crop_refs))
        ]

        return {
            "id": det_id,
            "session_id": session_id,
            "track_id": track_id,
            "raw_detected_bib": raw_bib,
            "final_bib": final_bib,
            "display_bib": display_bib,
            "track_status": track_status,
            "decision": decision,
            "reason_badges": list(reason_badges),
            "reason_labels": [
                {"code": b, "label": REASON_BADGE_LABELS_FR.get(b, b)}
                for b in reason_badges
            ],
            "top_candidates": [[str(b), round(float(w), 3)] for b, w in cand_tuples],
            "candidate_chips": chips,
            "votes_count": int(votes_count),
            "confidence": round(float(confidence), 3),
            "agreement_ratio": round(float(agreement_ratio), 3),
            "weighted_agreement": round(float(weighted_agreement), 3),
            "in_start_list": in_start_list,
            "rider_name": f"{rider['prenom']} {rider['nom']}".strip() if rider else None,
            "rider_category": rider["categorie"] if rider else None,
            "rider_status": rider["statut"] if rider else None,
            "rider_eligible": bool(
                rider is not None
                and rider["statut"] == STATUT_PRET
                and rider["has_start_time"]
                and not rider["has_arrival"]
            ),
            "first_seen_frame": first_seen_frame,
            "last_seen_frame": last_seen_frame,
            "crossing_frame": crossing_frame,
            "crossing_ts_s": round(float(crossing_ts_s), 3) if crossing_ts_s is not None else None,
            "best_frame_idx": best_frame_idx,
            "best_sharpness": round(float(best_sharpness), 1),
            "locked_timestamp_iso": locked_timestamp.isoformat(),
            "locked_time_display": locked_timestamp.strftime("%H:%M:%S.%f")[:-4],
            "timestamp_locked_by_crossing": bool(timestamp_locked_by_crossing),
            "is_finalized": bool(is_finalized),
            "arrivee_id": arrivee_id,
            "crop_urls": crop_urls,
            "crops_count": len(crop_urls),
            "reviewed_at": reviewed_at.strftime("%H:%M:%S") if reviewed_at else None,
        }

    def _serialize_db_row(
        self,
        row: VisionDetection,
        roster: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        try:
            badges = json.loads(row.reason_badges_json or "[]")
        except (ValueError, TypeError):
            badges = []
        try:
            cands = json.loads(row.top_candidates_json or "[]")
        except (ValueError, TypeError):
            cands = []
        try:
            crops = json.loads(row.crop_paths_json or "[]")
        except (ValueError, TypeError):
            crops = []

        return self._serialize_common(
            det_id=row.id,
            session_id=row.session_id,
            track_id=row.track_id,
            raw_bib=row.raw_detected_bib,
            final_bib=row.final_bib,
            track_status=row.track_status,
            decision=row.decision,
            reason_badges=badges,
            top_candidates=cands,
            votes_count=row.votes_count,
            confidence=row.confidence,
            agreement_ratio=row.agreement_ratio,
            weighted_agreement=row.weighted_agreement,
            in_start_list=row.in_start_list,
            first_seen_frame=row.first_seen_frame,
            last_seen_frame=row.last_seen_frame,
            crossing_frame=row.crossing_frame,
            crossing_ts_s=row.crossing_ts_s,
            best_frame_idx=row.best_frame_idx,
            best_sharpness=row.best_sharpness,
            locked_timestamp=row.locked_timestamp,
            timestamp_locked_by_crossing=row.timestamp_locked_by_crossing,
            is_finalized=row.is_finalized,
            arrivee_id=row.arrivee_id,
            crop_refs=crops,
            reviewed_at=row.reviewed_at,
            roster=roster,
        )

    def _serialize_mem_row(
        self,
        rec: _MemoryDetection,
        roster: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        return self._serialize_common(
            det_id=rec.id,
            session_id=rec.session_id,
            track_id=rec.track_id,
            raw_bib=rec.raw_detected_bib,
            final_bib=rec.final_bib,
            track_status=rec.track_status,
            decision=rec.decision,
            reason_badges=rec.reason_badges,
            top_candidates=rec.top_candidates,
            votes_count=rec.votes_count,
            confidence=rec.confidence,
            agreement_ratio=rec.agreement_ratio,
            weighted_agreement=rec.weighted_agreement,
            in_start_list=rec.in_start_list,
            first_seen_frame=rec.first_seen_frame,
            last_seen_frame=rec.last_seen_frame,
            crossing_frame=rec.crossing_frame,
            crossing_ts_s=rec.crossing_ts_s,
            best_frame_idx=rec.best_frame_idx,
            best_sharpness=rec.best_sharpness,
            locked_timestamp=rec.locked_timestamp,
            timestamp_locked_by_crossing=rec.timestamp_locked_by_crossing,
            is_finalized=rec.is_finalized,
            arrivee_id=rec.arrivee_id,
            crop_refs=rec.crop_paths,
            reviewed_at=rec.reviewed_at,
            roster=roster,
        )

    def _classify_detection(self, detection_id: int, bib: str, *, force_corrected: bool = False) -> dict[str, Any]:
        from modules.chronometrage import enregistrer_arrivee_auto  # noqa: PLC0415

        bib_str = str(bib or "").strip()
        if not bib_str.isdigit():
            raise ValueError("Numéro de dossard invalide.")

        with self._lock:
            if not self._ensure_tables():
                rec = self._mem_by_id.get(int(detection_id))
                if rec is None:
                    raise KeyError(detection_id)
                raise ValueError("Aucune course chargée : impossible d'enregistrer une arrivée officielle.")

            roster = self.load_race_roster()
            session = db_module.Session()
            try:
                row = session.query(VisionDetection).filter_by(id=int(detection_id)).first()
                if row is None:
                    raise KeyError(detection_id)
                if row.arrivee_id is not None:
                    raise ValueError("Cette détection est déjà associée à une arrivée officielle.")

                row_id = row.id
                locked_ts_val = row.locked_timestamp
                raw_bib_val = row.raw_detected_bib
                session.close()
                arrivee = enregistrer_arrivee_auto(
                    int(bib_str),
                    locked_ts_val,
                )
                session = db_module.Session()
                row = session.query(VisionDetection).filter_by(id=row_id).first()
                now = datetime.now()
                is_diff = force_corrected or (raw_bib_val is not None and bib_str != str(raw_bib_val))
                row.decision = "corrected" if is_diff else "confirmed"
                row.final_bib = bib_str
                row.arrivee_id = arrivee.id
                row.reviewed_at = now
                row.updated_at = now
                session.commit()
                self._record_accepted_bib(bib_str, row.id, row.locked_timestamp)
                self._undo_stack.append(row.id)
                log_meta = {
                    "session_id": row.session_id,
                    "track_id": row.track_id,
                    "raw_bib": row.raw_detected_bib,
                    "final_bib": bib_str,
                    "decision": row.decision,
                    "confidence": float(row.confidence or 0.0),
                    "votes_count": int(row.votes_count or 0),
                    "crossing_frame": row.crossing_frame,
                    "best_frame_idx": row.best_frame_idx,
                    "locked_timestamp": row.locked_timestamp,
                }
                roster = self.load_race_roster()
                result = self._serialize_db_row(row, roster)
            except Exception:
                session.rollback()
                raise
            finally:
                session.close()

        # Opt-in active-learning dataset capture (best-effort; never interrupts race timing).
        try:
            if self.get_settings().get("enable_dataset_logging"):
                crop_jpegs: list[bytes] = []
                for idx in range(5):
                    jpg = self.get_crop_jpeg(log_meta["session_id"], int(log_meta["track_id"]), idx)
                    if jpg:
                        crop_jpegs.append(jpg)
                frame_jpg: Optional[bytes] = None
                target_fidx = (
                    log_meta["crossing_frame"]
                    if log_meta["crossing_frame"] is not None
                    else log_meta["best_frame_idx"]
                )
                if self._frame_lookup is not None and target_fidx is not None:
                    frame_jpg = self._frame_lookup(int(target_fidx))
                self.dataset_logger.log_validated_sample(
                    race_stem=self._active_race_stem(),
                    session_id=str(log_meta["session_id"]),
                    track_id=int(log_meta["track_id"]),
                    raw_bib=log_meta["raw_bib"],
                    final_bib=str(log_meta["final_bib"]),
                    decision=str(log_meta["decision"]),
                    confidence=float(log_meta["confidence"]),
                    votes_count=int(log_meta["votes_count"]),
                    crossing_frame=log_meta["crossing_frame"],
                    locked_timestamp=log_meta["locked_timestamp"],
                    crop_jpegs=crop_jpegs,
                    frame_jpeg=frame_jpg,
                )
        except Exception:
            pass

        self._bump()
        return result

    def accept_detection(self, detection_id: int, bib_override: Optional[str] = None) -> dict[str, Any]:
        """Confirm a pending detection (optionally selecting a candidate chip)."""
        if bib_override is not None and str(bib_override).strip():
            return self._classify_detection(detection_id, str(bib_override).strip())

        with self._lock:
            if not self._ensure_tables():
                raise ValueError("Aucune course chargée : impossible d'enregistrer une arrivée officielle.")
            session = db_module.Session()
            try:
                row = session.query(VisionDetection).filter_by(id=int(detection_id)).first()
                if row is None:
                    raise KeyError(detection_id)
                target_bib = row.raw_detected_bib or ""
            finally:
                session.close()

        if not target_bib:
            raise ValueError("Aucun dossard détecté : saisissez un numéro ou utilisez 'Heure en attente'.")
        return self._classify_detection(detection_id, target_bib)

    def override_detection(self, detection_id: int, new_bib: str) -> dict[str, Any]:
        """Override the detected bib with operator input and record the official passage."""
        return self._classify_detection(detection_id, new_bib, force_corrected=False)

    def save_pending_arrival(self, detection_id: int) -> dict[str, Any]:
        """Fallback for unlisted/unready riders: save an unassociated ``Arrivee`` at locked time."""
        from modules.chronometrage import enregistrer_arrivee_horodatee_en_attente  # noqa: PLC0415

        with self._lock:
            if not self._ensure_tables():
                raise ValueError("Aucune course chargée : impossible d'enregistrer une heure en attente.")
            session = db_module.Session()
            try:
                row = session.query(VisionDetection).filter_by(id=int(detection_id)).first()
                if row is None:
                    raise KeyError(detection_id)
                if row.arrivee_id is not None:
                    raise ValueError("Cette détection possède déjà une arrivée.")
                row_id = row.id
                locked_ts_val = row.locked_timestamp
                session.close()
                arrivee = enregistrer_arrivee_horodatee_en_attente(locked_ts_val)
                session = db_module.Session()
                row = session.query(VisionDetection).filter_by(id=row_id).first()
                now = datetime.now()
                row.decision = "confirmed"
                row.final_bib = None
                row.arrivee_id = arrivee.id
                row.reviewed_at = now
                row.updated_at = now
                session.commit()
                self._undo_stack.append(row.id)
                roster = self.load_race_roster()
                result = self._serialize_db_row(row, roster)
            except Exception:
                session.rollback()
                raise
            finally:
                session.close()

        self._bump()
        return result

    def dismiss_detection(self, detection_id: int) -> dict[str, Any]:
        """Dismiss a false positive / irrelevant track (keeping it in audit log)."""
        now = datetime.now()
        with self._lock:
            roster = self.load_race_roster()
            if not self._ensure_tables():
                rec = self._mem_by_id.get(int(detection_id))
                if rec is None:
                    raise KeyError(detection_id)
                rec.decision = "dismissed"
                rec.reviewed_at = now
                rec.updated_at = now
                self._undo_stack.append(rec.id)
                result = self._serialize_mem_row(rec, roster)
            else:
                session = db_module.Session()
                try:
                    row = session.query(VisionDetection).filter_by(id=int(detection_id)).first()
                    if row is None:
                        raise KeyError(detection_id)
                    if row.arrivee_id is not None:
                        raise ValueError("Annulez d'abord l'arrivée officielle associée.")
                    row.decision = "dismissed"
                    row.reviewed_at = now
                    row.updated_at = now
                    session.commit()
                    self._undo_stack.append(row.id)
                    result = self._serialize_db_row(row, roster)
                except Exception:
                    session.rollback()
                    raise
                finally:
                    session.close()

        self._bump()
        return result

    def revert_detection(self, detection_id: int) -> dict[str, Any]:
        """Revert any decided detection (including ``auto_accepted``) back to ``pending_review``."""
        from modules.chronometrage import annuler_arrivee_auto  # noqa: PLC0415

        now = datetime.now()
        with self._lock:
            roster = self.load_race_roster()
            if not self._ensure_tables():
                rec = self._mem_by_id.get(int(detection_id))
                if rec is None:
                    raise KeyError(detection_id)
                rec.decision = "pending_review"
                rec.final_bib = None
                rec.arrivee_id = None
                rec.reviewed_at = None
                rec.updated_at = now
                self._clear_accepted_bib(rec.id)
                result = self._serialize_mem_row(rec, roster)
            else:
                session = db_module.Session()
                try:
                    row = session.query(VisionDetection).filter_by(id=int(detection_id)).first()
                    if row is None:
                        raise KeyError(detection_id)
                    row_id = row.id
                    arrivee_id_val = row.arrivee_id
                    if arrivee_id_val is not None:
                        session.close()
                        annuler_arrivee_auto(arrivee_id_val)
                        session = db_module.Session()
                        row = session.query(VisionDetection).filter_by(id=row_id).first()
                    row.decision = "pending_review"
                    row.final_bib = None
                    row.arrivee_id = None
                    row.reviewed_at = None
                    row.updated_at = now
                    session.commit()
                    self._clear_accepted_bib(row.id)
                    roster = self.load_race_roster()
                    result = self._serialize_db_row(row, roster)
                except Exception:
                    session.rollback()
                    raise
                finally:
                    session.close()

        self._bump()
        return result

    def undo_last(self) -> Optional[dict[str, Any]]:
        """Undo the most recent decision (including ``auto_accepted`` passages)."""
        target_id: Optional[int] = None
        with self._lock:
            while self._undo_stack:
                candidate = self._undo_stack.pop()
                if self._ensure_tables():
                    session = db_module.Session()
                    try:
                        row = session.query(VisionDetection).filter_by(id=candidate).first()
                        if row is not None and row.decision != "pending_review":
                            target_id = candidate
                            break
                    finally:
                        session.close()
                else:
                    rec = self._mem_by_id.get(candidate)
                    if rec is not None and rec.decision != "pending_review":
                        target_id = candidate
                        break

            # Fallback after app reload: find the latest decided row in SQLite.
            if target_id is None and self._ensure_tables():
                session = db_module.Session()
                try:
                    row = (
                        session.query(VisionDetection)
                        .filter(VisionDetection.decision != "pending_review")
                        .order_by(VisionDetection.reviewed_at.desc(), VisionDetection.id.desc())
                        .first()
                    )
                    if row is not None:
                        target_id = row.id
                finally:
                    session.close()

        if target_id is None:
            return None
        return self.revert_detection(target_id)

    def get_review_queue(self) -> list[dict[str, Any]]:
        """Return all ``pending_review`` detections ordered chronologically."""
        roster = self.load_race_roster()
        with self._lock:
            if not self._ensure_tables():
                items = [
                    rec for rec in self._mem_by_id.values() if rec.decision == "pending_review"
                ]
                items.sort(key=lambda r: (r.locked_timestamp, r.id))
                return [self._serialize_mem_row(r, roster) for r in items]

            session = db_module.Session()
            try:
                rows = (
                    session.query(VisionDetection)
                    .filter(VisionDetection.decision == "pending_review")
                    .order_by(VisionDetection.locked_timestamp.asc(), VisionDetection.id.asc())
                    .all()
                )
                return [self._serialize_db_row(r, roster) for r in rows]
            finally:
                session.close()

    def get_audit_history(self, limit: int = 100) -> list[dict[str, Any]]:
        """Return recent detections (all decisions) newest-first for post-race audit."""
        roster = self.load_race_roster()
        with self._lock:
            if not self._ensure_tables():
                items = sorted(
                    self._mem_by_id.values(),
                    key=lambda r: (r.locked_timestamp, r.id),
                    reverse=True,
                )[:limit]
                return [self._serialize_mem_row(r, roster) for r in items]

            session = db_module.Session()
            try:
                rows = (
                    session.query(VisionDetection)
                    .order_by(VisionDetection.locked_timestamp.desc(), VisionDetection.id.desc())
                    .limit(int(limit))
                    .all()
                )
                return [self._serialize_db_row(r, roster) for r in rows]
            finally:
                session.close()

    def count_pending_review(self) -> int:
        with self._lock:
            if not self._ensure_tables():
                return sum(1 for r in self._mem_by_id.values() if r.decision == "pending_review")
            session = db_module.Session()
            try:
                return (
                    session.query(VisionDetection)
                    .filter(VisionDetection.decision == "pending_review")
                    .count()
                )
            finally:
                session.close()

    def clear_pending(self) -> int:
        """Clear pending/unclassified records (never deletes official passages)."""
        removed = 0
        with self._lock:
            if not self._ensure_tables():
                to_del = [
                    k for k, v in self._mem_detections.items() if v.arrivee_id is None
                ]
                for k in to_del:
                    rec = self._mem_detections.pop(k)
                    self._mem_by_id.pop(rec.id, None)
                    removed += 1
            else:
                session = db_module.Session()
                try:
                    removed = (
                        session.query(VisionDetection)
                        .filter(
                            VisionDetection.arrivee_id.is_(None),
                            VisionDetection.decision == "pending_review",
                        )
                        .delete(synchronize_session=False)
                    )
                    session.commit()
                finally:
                    session.close()
        self._bump()
        return int(removed)

    def relock_timestamp(
        self,
        detection_id: int,
        new_timestamp: datetime | str,
        *,
        frame_idx: Optional[int] = None,
    ) -> dict[str, Any]:
        """Atomically re-lock a detection's crossing timestamp (and linked Arrivee/Coureur if classified)."""
        from core import get_event_bus  # noqa: PLC0415
        from utils.temps import calculer_temps_centisecondes  # noqa: PLC0415

        if isinstance(new_timestamp, str):
            raw_ts = new_timestamp.strip()
            if not raw_ts:
                raise ValueError("Horodatage cible vide.")
            try:
                parsed_ts = datetime.fromisoformat(raw_ts)
            except ValueError as exc:
                raise ValueError(f"Format d'horodatage ISO invalide : {raw_ts}") from exc
        elif isinstance(new_timestamp, datetime):
            parsed_ts = new_timestamp
        else:
            raise ValueError("Type d'horodatage invalide.")

        now = datetime.now()
        updated_arrivee = False
        roster = self.load_race_roster()

        with self._lock:
            if not self._ensure_tables():
                rec = self._mem_by_id.get(int(detection_id))
                if rec is None:
                    raise KeyError(detection_id)
                rec.locked_timestamp = parsed_ts
                rec.timestamp_locked_by_crossing = True
                if frame_idx is not None:
                    rec.crossing_frame = int(frame_idx)
                rec.updated_at = now
                result = self._serialize_mem_row(rec, roster)
            else:
                session = db_module.Session()
                try:
                    row = session.query(VisionDetection).filter_by(id=int(detection_id)).first()
                    if row is None:
                        raise KeyError(detection_id)

                    row.locked_timestamp = parsed_ts
                    row.timestamp_locked_by_crossing = True
                    if frame_idx is not None:
                        row.crossing_frame = int(frame_idx)
                    row.updated_at = now

                    if row.arrivee_id is not None:
                        arrivee = session.query(Arrivee).filter_by(id=row.arrivee_id).first()
                        if arrivee is not None:
                            arrivee.timestamp = parsed_ts
                            updated_arrivee = True
                            if arrivee.dossard_coureur is not None:
                                coureur = (
                                    session.query(Coureur)
                                    .filter_by(dossard=arrivee.dossard_coureur)
                                    .first()
                                )
                                if coureur is not None and coureur.heure_depart is not None:
                                    coureur.heure_arrivee = parsed_ts.time()
                                    coureur.temps_centisecondes = calculer_temps_centisecondes(
                                        coureur.heure_depart,
                                        parsed_ts,
                                    )

                    session.commit()
                    if row.final_bib and row.decision in ("auto_accepted", "confirmed", "corrected"):
                        self._record_accepted_bib(row.final_bib, row.id, parsed_ts)
                    roster = self.load_race_roster()
                    result = self._serialize_db_row(row, roster)
                except Exception:
                    session.rollback()
                    raise
                finally:
                    session.close()

        if updated_arrivee:
            try:
                get_event_bus().emit("ranking_updated")
            except Exception:
                pass

        self._bump()
        return result
