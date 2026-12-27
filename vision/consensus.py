"""Multi-frame weighted voting, start-list priors, and finish-line crossing consensus."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any, Literal, Optional

from vision.types import BibReadEvent, OCRResult, TrackState, VoteSample

if TYPE_CHECKING:
    import numpy as np

_SPLIT_RE = re.compile(r"[,;\s]+")


def load_start_list(source: str | Path) -> set[str]:
    """Load valid bib numbers from a CSV/TXT file or a comma/whitespace-separated string.

    Strips whitespace and retains only non-empty pure ASCII digit entries (preserving
    verbatim leading zeros if present in the source).
    """
    raw_content: str
    path_candidate: Optional[Path] = None
    if isinstance(source, Path):
        path_candidate = source
    elif isinstance(source, str):
        p = Path(source)
        try:
            if p.exists() and p.is_file():
                path_candidate = p
        except OSError:
            path_candidate = None

    if path_candidate is not None:
        raw_content = path_candidate.read_text(encoding="utf-8-sig")
    else:
        raw_content = str(source)

    entries: set[str] = set()
    for token in _SPLIT_RE.split(raw_content):
        cleaned = token.strip().strip('"').strip("'")
        if cleaned and cleaned.isascii() and cleaned.isdigit():
            entries.add(cleaned)
    return entries


@dataclass
class _TrackRecord:
    track_id: int
    first_seen_frame: int
    last_seen_frame: int
    first_seen_ts_s: float
    last_seen_ts_s: float
    last_bottom_y: Optional[float] = None
    last_sighting_frame: Optional[int] = None
    last_sighting_ts_s: Optional[float] = None
    crossing_frame: Optional[int] = None
    crossing_ts_s: Optional[float] = None
    votes: list[VoteSample] = field(default_factory=list)
    top_crops: list[dict[str, Any]] = field(default_factory=list)
    fallback_crop: Optional[dict[str, Any]] = None


class TrackConsensus:
    """Per-track multi-frame bib vote aggregator with sharpness weighting and start-list boost."""

    def __init__(
        self,
        start_list: Optional[set[str]] = None,
        start_list_boost: float = 1.35,
        min_votes: int = 2,
        min_agreement: float = 0.55,
        tentative_single_conf: float = 0.85,
        finish_line_y: Optional[float] = None,
        max_digits: int = 4,
        top_k_crops: int = 5,
    ) -> None:
        self.start_list: Optional[set[str]] = set(start_list) if start_list is not None else None
        self.start_list_boost = float(start_list_boost)
        self.min_votes = int(min_votes)
        self.min_agreement = float(min_agreement)
        self.tentative_single_conf = float(tentative_single_conf)
        self.finish_line_y = float(finish_line_y) if finish_line_y is not None else None
        self.max_digits = int(max_digits)
        self.top_k_crops = int(top_k_crops)
        self._records: dict[int, _TrackRecord] = {}
        self._aliases: dict[int, int] = {}

    def reset(self) -> None:
        """Clear all tracked sightings, votes, aliases, and saved crops."""
        self._records.clear()
        self._aliases.clear()

    def resolve_track_id(self, track_id: int) -> int:
        """Follow any tracklet-stitch alias chain to the canonical track ID."""
        tid = int(track_id)
        visited: set[int] = set()
        while tid in self._aliases and tid not in visited:
            visited.add(tid)
            tid = self._aliases[tid]
        return tid

    def merge_tracks(self, src_tid: int, dst_tid: int) -> int:
        """Merge ``src_tid`` into canonical ``dst_tid``, combining votes, crops, and crossings."""
        src = self.resolve_track_id(src_tid)
        dst = self.resolve_track_id(dst_tid)
        if src == dst:
            return dst

        src_rec = self._records.pop(src, None)
        dst_rec = self._records.get(dst)

        if src_rec is not None and dst_rec is not None:
            if src_rec.first_seen_frame < dst_rec.first_seen_frame:
                dst_rec.first_seen_frame = src_rec.first_seen_frame
                dst_rec.first_seen_ts_s = min(dst_rec.first_seen_ts_s, src_rec.first_seen_ts_s)
            if src_rec.last_seen_frame > dst_rec.last_seen_frame:
                dst_rec.last_seen_frame = src_rec.last_seen_frame
                dst_rec.last_seen_ts_s = max(dst_rec.last_seen_ts_s, src_rec.last_seen_ts_s)
            if src_rec.last_sighting_frame is not None and (
                dst_rec.last_sighting_frame is None
                or src_rec.last_sighting_frame > dst_rec.last_sighting_frame
            ):
                dst_rec.last_bottom_y = src_rec.last_bottom_y
                dst_rec.last_sighting_frame = src_rec.last_sighting_frame
                dst_rec.last_sighting_ts_s = src_rec.last_sighting_ts_s

            # Preserve earliest valid finish-line crossing across stitched segments.
            if src_rec.crossing_ts_s is not None:
                if dst_rec.crossing_ts_s is None or src_rec.crossing_ts_s < dst_rec.crossing_ts_s:
                    dst_rec.crossing_frame = src_rec.crossing_frame
                    dst_rec.crossing_ts_s = src_rec.crossing_ts_s

            if src_rec.votes:
                dst_rec.votes.extend(src_rec.votes)
                dst_rec.votes.sort(key=lambda v: (v.frame_idx, v.timestamp_s))

            if src_rec.top_crops:
                dst_rec.top_crops.extend(src_rec.top_crops)
                dst_rec.top_crops.sort(key=lambda item: float(item.get("sharpness", 0.0)), reverse=True)
                if len(dst_rec.top_crops) > self.top_k_crops:
                    dst_rec.top_crops = dst_rec.top_crops[: self.top_k_crops]

            if src_rec.fallback_crop is not None:
                if dst_rec.fallback_crop is None or float(
                    src_rec.fallback_crop.get("sharpness", -1.0)
                ) > float(dst_rec.fallback_crop.get("sharpness", -1.0)):
                    dst_rec.fallback_crop = src_rec.fallback_crop
        elif src_rec is not None and dst_rec is None:
            src_rec.track_id = dst
            self._records[dst] = src_rec

        self._aliases[src] = dst
        for k, v in list(self._aliases.items()):
            if v == src:
                self._aliases[k] = dst
        return dst

    def set_start_list(self, start_list: Optional[set[str]]) -> None:
        """Hot-update the active start list without resetting in-flight tracks."""
        self.start_list = set(start_list) if start_list is not None else None

    def set_finish_line_y(self, finish_line_y: Optional[float]) -> None:
        """Hot-update the finish line Y coordinate (normalized 0..1 or pixels)."""
        self.finish_line_y = float(finish_line_y) if finish_line_y is not None else None

    def has_track(self, track_id: int) -> bool:
        return self.resolve_track_id(track_id) in self._records

    def get_all_track_ids(self) -> list[int]:
        return list(self._records.keys())

    def _get_or_create_record(self, track: TrackState, timestamp_s: float) -> _TrackRecord:
        tid = self.resolve_track_id(track.track_id)
        rec = self._records.get(tid)
        if rec is None:
            rec = _TrackRecord(
                track_id=tid,
                first_seen_frame=track.frame_idx,
                last_seen_frame=track.frame_idx,
                first_seen_ts_s=float(timestamp_s),
                last_seen_ts_s=float(timestamp_s),
            )
            self._records[tid] = rec
        else:
            if track.frame_idx < rec.first_seen_frame:
                rec.first_seen_frame = track.frame_idx
                rec.first_seen_ts_s = float(timestamp_s)
            if track.frame_idx > rec.last_seen_frame:
                rec.last_seen_frame = track.frame_idx
                rec.last_seen_ts_s = float(timestamp_s)
        return rec

    def _resolve_line_y(self, frame_height: Optional[int]) -> Optional[float]:
        if self.finish_line_y is None:
            return None
        if 0.0 < self.finish_line_y <= 1.0:
            if frame_height is not None and frame_height > 1:
                return self.finish_line_y * float(frame_height)
            return None
        return self.finish_line_y

    @staticmethod
    def _interpolate_crossing(
        f0: int, t0: float, y0: float, f1: int, t1: float, y1: float, line_y: float
    ) -> Optional[tuple[int, float]]:
        d0 = y0 - line_y
        d1 = y1 - line_y
        if d0 == 0.0 and d1 == 0.0:
            return int(f0), float(t0)
        if d0 * d1 > 0.0:
            return None
        denom = y1 - y0
        if denom == 0.0:
            return int(f1), float(t1)
        alpha = max(0.0, min(1.0, (line_y - y0) / denom))
        cross_frame = int(round(f0 + alpha * (f1 - f0)))
        cross_ts = float(t0 + alpha * (t1 - t0))
        return cross_frame, cross_ts

    def update_track_sighting(
        self,
        track: TrackState,
        timestamp_s: float,
        frame_height: Optional[int] = None,
    ) -> None:
        """Update track first/last seen timestamps and interpolate finish-line crossing."""
        rec = self._get_or_create_record(track, timestamp_s)
        curr_y = float(track.rider_bbox.bottom_center[1])
        curr_frame = int(track.frame_idx)
        curr_ts = float(timestamp_s)

        line_y = self._resolve_line_y(frame_height)
        if rec.crossing_frame is None and line_y is not None:
            # First check consecutive bottom_history entries if present
            if len(track.bottom_history) >= 2:
                for (f0, t0, y0), (f1, t1, y1) in zip(
                    track.bottom_history[:-1], track.bottom_history[1:]
                ):
                    crossed = self._interpolate_crossing(
                        int(f0), float(t0), float(y0), int(f1), float(t1), float(y1), line_y
                    )
                    if crossed is not None:
                        rec.crossing_frame, rec.crossing_ts_s = crossed
                        break
            # Fall back to last sighting -> current sighting pair
            if (
                rec.crossing_frame is None
                and rec.last_bottom_y is not None
                and rec.last_sighting_frame is not None
                and rec.last_sighting_ts_s is not None
                and curr_frame != rec.last_sighting_frame
            ):
                crossed = self._interpolate_crossing(
                    rec.last_sighting_frame,
                    rec.last_sighting_ts_s,
                    rec.last_bottom_y,
                    curr_frame,
                    curr_ts,
                    curr_y,
                    line_y,
                )
                if crossed is not None:
                    rec.crossing_frame, rec.crossing_ts_s = crossed

        rec.last_bottom_y = curr_y
        rec.last_sighting_frame = curr_frame
        rec.last_sighting_ts_s = curr_ts

    def _normalize_digits(self, text: str) -> str:
        digits = "".join(ch for ch in (text or "") if "0" <= ch <= "9")
        if not digits or len(digits) > self.max_digits:
            return ""
        # Preserve leading zeros ONLY if verbatim in start_list
        if self.start_list is not None and digits in self.start_list:
            return digits
        return str(int(digits))

    def add_vote(
        self,
        track: TrackState,
        ocr_result: OCRResult,
        sharpness: float,
        timestamp_s: float,
        crop_bgr: Optional["np.ndarray"] = None,
        frame_height: Optional[int] = None,
    ) -> Optional[VoteSample]:
        """Record an OCR observation for ``track`` if it yields 1..``max_digits`` digits."""
        self.update_track_sighting(track, timestamp_s, frame_height=frame_height)
        rec = self._records[self.resolve_track_id(track.track_id)]

        cleaned = self._normalize_digits(ocr_result.text)
        if not cleaned:
            return None

        sharp = max(0.0, float(sharpness))
        det_conf = max(0.0, float(track.confidence))
        ocr_conf = max(0.0, float(ocr_result.confidence))
        sharpness_norm = sharp / (sharp + 80.0)
        loc_bonus = 1.15 if track.bib_localized else 1.0
        weight = sharpness_norm * det_conf * ocr_conf * loc_bonus

        crop_shape: tuple[int, int] = (
            (int(crop_bgr.shape[0]), int(crop_bgr.shape[1]))
            if crop_bgr is not None and crop_bgr.ndim >= 2
            else (0, 0)
        )

        sample = VoteSample(
            frame_idx=int(track.frame_idx),
            timestamp_s=float(timestamp_s),
            text=cleaned,
            ocr_confidence=ocr_conf,
            sharpness=sharp,
            det_confidence=det_conf,
            bib_localized=bool(track.bib_localized),
            weight=weight,
            crop_shape=crop_shape,
        )
        rec.votes.append(sample)

        # Retain top-K sharpest crops per track
        if crop_bgr is not None and crop_bgr.size > 0:
            crop_entry = {
                "sharpness": sharp,
                "frame_idx": int(track.frame_idx),
                "timestamp_s": float(timestamp_s),
                "crop_bgr": crop_bgr.copy(),
                "raw_text": ocr_result.raw_text,
                "text": cleaned,
                "confidence": ocr_conf,
                "det_confidence": det_conf,
                "weight": weight,
            }
            rec.top_crops.append(crop_entry)
            rec.top_crops.sort(key=lambda item: item["sharpness"], reverse=True)
            if len(rec.top_crops) > self.top_k_crops:
                rec.top_crops = rec.top_crops[: self.top_k_crops]

        return sample

    def record_fallback_crop(
        self,
        track: TrackState,
        crop_bgr: Optional["np.ndarray"],
        sharpness: float,
        timestamp_s: float,
    ) -> None:
        """Store at most one sharpest unlocalized torso fallback crop for review."""
        if crop_bgr is None or crop_bgr.size == 0:
            return
        self.update_track_sighting(track, timestamp_s)
        rec = self._records[self.resolve_track_id(track.track_id)]
        sharp = max(0.0, float(sharpness))
        if rec.fallback_crop is None or sharp > float(rec.fallback_crop.get("sharpness", -1.0)):
            rec.fallback_crop = {
                "sharpness": sharp,
                "frame_idx": int(track.frame_idx),
                "timestamp_s": float(timestamp_s),
                "crop_bgr": crop_bgr.copy(),
                "raw_text": "",
                "text": "",
                "confidence": 0.0,
                "det_confidence": float(track.confidence),
                "weight": 0.0,
                "is_fallback": True,
            }

    def get_top_crops(self, track_id: int, k: int = 5) -> list[dict[str, Any]]:
        """Return up to ``k`` sharpest localized crops, or 1 torso fallback if none exist."""
        rec = self._records.get(self.resolve_track_id(track_id))
        if rec is None or k <= 0:
            return []
        if rec.top_crops:
            return list(rec.top_crops[:k])
        if rec.fallback_crop is not None:
            return [rec.fallback_crop]
        return []

    def get_votes(self, track_id: int) -> list[VoteSample]:
        """Return all accepted vote samples recorded for ``track_id``."""
        rec = self._records.get(self.resolve_track_id(track_id))
        return list(rec.votes) if rec is not None else []

    def get_event(self, track_id: int) -> BibReadEvent:
        """Compute the consensus ``BibReadEvent`` for a tracked rider."""
        canonical_tid = self.resolve_track_id(track_id)
        rec = self._records.get(canonical_tid)
        if rec is None:
            return BibReadEvent(
                track_id=canonical_tid,
                bib_number=None,
                confidence=0.0,
                votes_count=0,
                agreement_ratio=0.0,
                weighted_agreement=0.0,
                in_start_list=None,
                first_seen_frame=0,
                last_seen_frame=0,
                first_seen_ts_s=0.0,
                last_seen_ts_s=0.0,
                best_frame_idx=0,
                best_sharpness=0.0,
                status="unresolved",
                best_frame_ts_s=0.0,
            )

        if not rec.votes:
            return BibReadEvent(
                track_id=rec.track_id,
                bib_number=None,
                confidence=0.0,
                votes_count=0,
                agreement_ratio=0.0,
                weighted_agreement=0.0,
                in_start_list=None,
                first_seen_frame=rec.first_seen_frame,
                last_seen_frame=rec.last_seen_frame,
                first_seen_ts_s=rec.first_seen_ts_s,
                last_seen_ts_s=rec.last_seen_ts_s,
                best_frame_idx=rec.first_seen_frame,
                best_sharpness=0.0,
                crossing_frame=rec.crossing_frame,
                crossing_ts_s=rec.crossing_ts_s,
                top_candidates=[],
                status="unresolved",
                best_frame_ts_s=rec.first_seen_ts_s,
            )

        raw_weights: dict[str, float] = {}
        counts: dict[str, int] = {}
        conf_weighted_sum: dict[str, float] = {}
        max_ocr_conf = 0.0
        best_vote = max(rec.votes, key=lambda v: v.sharpness)

        for v in rec.votes:
            raw_weights[v.text] = raw_weights.get(v.text, 0.0) + v.weight
            counts[v.text] = counts.get(v.text, 0) + 1
            conf_weighted_sum[v.text] = conf_weighted_sum.get(v.text, 0.0) + (
                v.ocr_confidence * max(v.weight, 1e-12)
            )
            if v.ocr_confidence > max_ocr_conf:
                max_ocr_conf = v.ocr_confidence

        # Apply soft start-list boost WITHOUT dropping unlisted candidates
        boosted_weights: dict[str, float] = {}
        for bib, w in raw_weights.items():
            if self.start_list is not None and bib in self.start_list:
                boosted_weights[bib] = w * self.start_list_boost
            else:
                boosted_weights[bib] = w

        ranked = sorted(
            boosted_weights.items(),
            key=lambda kv: (kv[1], counts[kv[0]], kv[0]),
            reverse=True,
        )
        winner_bib, winner_boosted = ranked[0]
        total_boosted = sum(boosted_weights.values())
        votes_count = len(rec.votes)

        agreement_ratio = counts[winner_bib] / votes_count
        weighted_agreement = (winner_boosted / total_boosted) if total_boosted > 0.0 else 0.0

        # Weighted mean OCR confidence of the winning bib combined with weighted agreement
        winner_raw_w = sum(max(v.weight, 1e-12) for v in rec.votes if v.text == winner_bib)
        winner_mean_ocr_conf = (
            conf_weighted_sum[winner_bib] / winner_raw_w if winner_raw_w > 0.0 else 0.0
        )
        confidence = float(max(0.0, min(1.0, weighted_agreement * winner_mean_ocr_conf)))

        if self.start_list is None:
            in_start_list: Optional[bool] = None
        else:
            in_start_list = winner_bib in self.start_list

        status: Literal["confirmed", "tentative", "unresolved"]
        if votes_count >= self.min_votes and weighted_agreement >= self.min_agreement:
            status = "confirmed"
        elif (votes_count == 1 and max_ocr_conf >= self.tentative_single_conf) or (
            votes_count >= 1 and weighted_agreement >= 0.40
        ):
            status = "tentative"
        else:
            status = "unresolved"

        return BibReadEvent(
            track_id=rec.track_id,
            bib_number=winner_bib,
            confidence=confidence,
            votes_count=votes_count,
            agreement_ratio=float(agreement_ratio),
            weighted_agreement=float(weighted_agreement),
            in_start_list=in_start_list,
            first_seen_frame=rec.first_seen_frame,
            last_seen_frame=rec.last_seen_frame,
            first_seen_ts_s=rec.first_seen_ts_s,
            last_seen_ts_s=rec.last_seen_ts_s,
            best_frame_idx=best_vote.frame_idx,
            best_sharpness=best_vote.sharpness,
            crossing_frame=rec.crossing_frame,
            crossing_ts_s=rec.crossing_ts_s,
            top_candidates=[(bib, float(w)) for bib, w in ranked],
            status=status,
            best_frame_ts_s=best_vote.timestamp_s,
        )

    def finalize_all(self) -> list[BibReadEvent]:
        """Return consensus events for all tracked riders sorted by (first_seen_frame, track_id)."""
        events = [self.get_event(tid) for tid in self._records]
        events.sort(key=lambda ev: (ev.first_seen_frame, ev.track_id))
        return events
