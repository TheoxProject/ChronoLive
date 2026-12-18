"""Buffer circulaire et conservation exhaustive des images de burst en RAM.

Aucune écriture disque n'est effectuée dans cette version.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from threading import Condition
from time import monotonic
from typing import Deque, Optional

from config_detection import (
    BURST_STOP_HEADROOM_BYTES,
    MAX_BUFFER_BYTES,
    PREBUFFER_FRAMES,
    PREBUFFER_SECONDS,
)


@dataclass(frozen=True, slots=True)
class FramePacket:
    """Image reçue et métadonnées locales du PC.

    Le protocole Android actuel ne transmet pas d'horodatage de capture.
    received_wall_time_ns est donc l'heure de réception, pas l'heure du capteur.
    """

    sequence_id: int
    received_monotonic_ns: int
    received_wall_time_ns: int
    rotation_degrees: int
    jpeg_bytes: bytes | memoryview

    @property
    def size_bytes(self) -> int:
        return len(self.jpeg_bytes)


@dataclass(frozen=True, slots=True)
class BurstSummary:
    event_id: int
    first_sequence: int
    last_sequence: int
    frame_count: int
    jpeg_bytes: int
    complete: bool
    reason: str


class FrameBuffer:
    """Stockage ordonné, borné à 512 MiB au total.

    En surveillance, seuls les deux dernières secondes sont conservées dans
    le prébuffer. Au déclenchement, toutes les images depuis la frame déclencheuse
    sont gardées jusqu'à la fin de l'événement, même après leur analyse.

    Si le burst atteint son seuil mémoire, l'événement est marqué incomplet et
    les nouvelles images ne sont plus stockées tant que le contenu déjà retenu
    n'a pas été traité. Les pertes sont comptabilisées.
    """

    def __init__(
        self,
        max_buffer_bytes: int = MAX_BUFFER_BYTES,
        prebuffer_frames: int = PREBUFFER_FRAMES,
        prebuffer_seconds: float = PREBUFFER_SECONDS,
        stop_headroom_bytes: int = BURST_STOP_HEADROOM_BYTES,
    ) -> None:
        if max_buffer_bytes <= 0:
            raise ValueError("max_buffer_bytes doit être positif")
        if prebuffer_frames < 1:
            raise ValueError("prebuffer_frames doit être au moins égal à 1")
        if prebuffer_seconds <= 0:
            raise ValueError("prebuffer_seconds doit être positif")
        if stop_headroom_bytes < 0 or stop_headroom_bytes >= max_buffer_bytes:
            raise ValueError("stop_headroom_bytes invalide")

        self.max_buffer_bytes = int(max_buffer_bytes)
        self.prebuffer_frames_limit = int(prebuffer_frames)
        self.prebuffer_window_ns = int(prebuffer_seconds * 1_000_000_000)
        self.stop_headroom_bytes = int(stop_headroom_bytes)
        self._condition = Condition()

        self._prebuffer: Deque[FramePacket] = deque()
        self._prebuffer_bytes = 0
        self._replay_frames: Deque[FramePacket] = deque()
        self._replay_bytes = 0

        self._burst_frames: Optional[list[FramePacket]] = None
        self._burst_cursor = 0
        self._burst_bytes = 0
        self._burst_accepting = False
        self._burst_truncated = False
        self._burst_reason = ""
        self._burst_event_id = 0
        self._burst_first_sequence: Optional[int] = None
        self._burst_start_incomplete = False

        self._latest_received_sequence = -1
        self._received_frames = 0
        self._frames_dropped = 0
        self._capacity_stops = 0
        self._events_started = 0
        self._events_completed = 0
        self._events_incomplete = 0
        self._last_summary: Optional[BurstSummary] = None
        self._last_drop_sequence: Optional[int] = None
        self._last_event_reason = ""
        self._last_event_state = "Aucun événement"

    @property
    def has_burst(self) -> bool:
        with self._condition:
            return self._burst_frames is not None

    @property
    def burst_accepting(self) -> bool:
        with self._condition:
            return self._burst_frames is not None and self._burst_accepting

    @property
    def latest_received_sequence(self) -> int:
        with self._condition:
            return self._latest_received_sequence

    def push(self, packet: FramePacket) -> bool:
        """Ajoute une image. Renvoie False si elle n'a pas pu être conservée."""

        with self._condition:
            self._latest_received_sequence = max(
                self._latest_received_sequence,
                packet.sequence_id,
            )
            self._received_frames += 1
            packet_size = packet.size_bytes

            if self._burst_frames is not None:
                if not self._burst_accepting:
                    self._record_drop_locked(packet.sequence_id)
                    self._condition.notify_all()
                    return False

                stop_at_bytes = self.max_buffer_bytes - self.stop_headroom_bytes
                if self._buffered_bytes_locked() + packet_size > stop_at_bytes:
                    self._burst_accepting = False
                    self._burst_truncated = True
                    self._burst_reason = "Limite mémoire atteinte pendant le burst"
                    self._capacity_stops += 1
                    self._record_drop_locked(packet.sequence_id)
                    self._condition.notify_all()
                    return False

                self._burst_frames.append(packet)
                self._burst_bytes += packet_size
                self._condition.notify_all()
                return True

            # En surveillance, le prébuffer reste circulaire. Les images plus
            # anciennes sont retirées avant de refuser une nouvelle image.
            while self._prebuffer and (
                len(self._prebuffer) >= self.prebuffer_frames_limit
                or packet.received_monotonic_ns
                - self._prebuffer[0].received_monotonic_ns
                > self.prebuffer_window_ns
            ):
                removed = self._prebuffer.popleft()
                self._prebuffer_bytes -= removed.size_bytes

            while (
                self._buffered_bytes_locked() + packet_size > self.max_buffer_bytes
                and self._prebuffer
            ):
                removed = self._prebuffer.popleft()
                self._prebuffer_bytes -= removed.size_bytes

            if self._buffered_bytes_locked() + packet_size > self.max_buffer_bytes:
                self._record_drop_locked(packet.sequence_id)
                self._condition.notify_all()
                return False

            self._prebuffer.append(packet)
            self._prebuffer_bytes += packet_size
            self._condition.notify_all()
            return True

    def get_idle_candidate(
        self,
        after_sequence: int,
        timeout: float = 0.1,
    ) -> Optional[FramePacket]:
        """Prend une candidate de détection sans la retirer du prébuffer.

        Les frames de rejeu post-événement sont traitées chronologiquement. En
        surveillance normale, la frame la plus récente est privilégiée afin de
        limiter la latence ; le prébuffer garde néanmoins toutes ses images.
        """

        deadline = monotonic() + max(0.0, timeout)
        with self._condition:
            while True:
                while self._replay_frames and (
                    self._replay_frames[0].sequence_id <= after_sequence
                ):
                    removed = self._replay_frames.popleft()
                    self._replay_bytes -= removed.size_bytes

                if self._replay_frames:
                    return self._replay_frames[0]

                candidates = [
                    frame
                    for frame in self._prebuffer
                    if frame.sequence_id > after_sequence
                ]
                if candidates:
                    return candidates[-1]

                remaining = deadline - monotonic()
                if remaining <= 0:
                    return None
                self._condition.wait(remaining)

    def acknowledge_idle(self, sequence_id: int) -> None:
        """Libère les frames de rejeu déjà examinées en surveillance."""

        with self._condition:
            # La seconde frame est volontairement sautée en surveillance pour
            # viser environ 30 analyses/s à partir d'un flux à 60 images/s.
            sequence_limit = sequence_id + 1
            while (
                self._replay_frames
                and self._replay_frames[0].sequence_id <= sequence_limit
            ):
                removed = self._replay_frames.popleft()
                self._replay_bytes -= removed.size_bytes
            self._condition.notify_all()

    def start_burst(self, trigger_packet: FramePacket) -> dict[str, object]:
        """Conserve trigger + toutes les images stockées qui la suivent.

        Le contrôleur a déjà exécuté YOLO sur trigger_packet. Le curseur est donc
        placé après cette image, ce qui évite de faire avancer deux fois le tracker.
        """

        with self._condition:
            if self._burst_frames is not None:
                raise RuntimeError("Un burst est déjà actif")

            packets_by_sequence = {
                frame.sequence_id: frame
                for frame in self._replay_frames
                if frame.sequence_id >= trigger_packet.sequence_id
            }
            packets_by_sequence.update({
                frame.sequence_id: frame
                for frame in self._prebuffer
                if frame.sequence_id >= trigger_packet.sequence_id
            })
            packets_by_sequence[trigger_packet.sequence_id] = trigger_packet
            ordered_packets = [
                packets_by_sequence[sequence]
                for sequence in sorted(packets_by_sequence)
            ]

            trigger_index = next(
                index
                for index, frame in enumerate(ordered_packets)
                if frame.sequence_id == trigger_packet.sequence_id
            )
            stored_sequences = [frame.sequence_id for frame in ordered_packets]
            expected_last = self._latest_received_sequence
            contiguous = bool(stored_sequences) and stored_sequences[0] == trigger_packet.sequence_id
            if contiguous:
                contiguous = all(
                    current == previous + 1
                    for previous, current in zip(stored_sequences, stored_sequences[1:])
                )
            if contiguous and stored_sequences[-1] != expected_last:
                contiguous = False

            self._prebuffer.clear()
            self._prebuffer_bytes = 0
            self._replay_frames.clear()
            self._replay_bytes = 0
            self._burst_frames = ordered_packets
            self._burst_cursor = trigger_index + 1
            self._burst_bytes = sum(frame.size_bytes for frame in ordered_packets)
            self._burst_event_id += 1
            self._events_started += 1
            self._burst_first_sequence = trigger_packet.sequence_id
            self._burst_start_incomplete = not contiguous
            self._burst_truncated = not contiguous
            self._burst_reason = (
                "Images manquantes avant le déclenchement du burst"
                if not contiguous
                else ""
            )
            self._burst_accepting = contiguous and (
                self._burst_bytes < self.max_buffer_bytes - self.stop_headroom_bytes
            )
            if not self._burst_accepting and not self._burst_truncated:
                self._burst_truncated = True
                self._burst_reason = "Le buffer était déjà proche de la limite mémoire"
                self._capacity_stops += 1

            # Ne pas réafficher la raison d'incomplétude d'un événement précédent.
            self._last_event_reason = ""
            self._last_event_state = (
                "Burst incomplet — images manquantes"
                if self._burst_truncated
                else "Burst en cours"
            )
            self._condition.notify_all()

            return {
                "event_id": self._burst_event_id,
                "first_sequence": trigger_packet.sequence_id,
                "stored_frames": len(ordered_packets),
                "incomplete_at_start": self._burst_truncated,
            }

    def get_next_burst_frame(
        self,
        timeout: float = 0.1,
    ) -> Optional[FramePacket]:
        """Retourne la prochaine image du burst, sans libérer sa mémoire."""

        deadline = monotonic() + max(0.0, timeout)
        with self._condition:
            while True:
                if self._burst_frames is None:
                    return None
                if self._burst_cursor < len(self._burst_frames):
                    packet = self._burst_frames[self._burst_cursor]
                    self._burst_cursor += 1
                    return packet
                if not self._burst_accepting:
                    return None
                remaining = deadline - monotonic()
                if remaining <= 0:
                    return None
                self._condition.wait(remaining)

    def burst_needs_forced_finish(self) -> bool:
        with self._condition:
            return (
                self._burst_frames is not None
                and not self._burst_accepting
                and self._burst_cursor >= len(self._burst_frames)
            )

    def finish_burst(
        self,
        end_sequence: int,
        forced_incomplete: bool = False,
    ) -> Optional[BurstSummary]:
        """Clôt l'événement et transfère les images postérieures vers le rejeu."""

        with self._condition:
            if self._burst_frames is None:
                return None

            frames = self._burst_frames
            first_sequence = self._burst_first_sequence
            if first_sequence is None:
                first_sequence = frames[0].sequence_id if frames else end_sequence

            event_frames = [
                frame for frame in frames if frame.sequence_id <= end_sequence
            ]
            tail_frames = [
                frame for frame in frames if frame.sequence_id > end_sequence
            ]
            complete = not (
                self._burst_truncated
                or forced_incomplete
                or self._burst_start_incomplete
            )
            reason = self._burst_reason
            if forced_incomplete and not reason:
                reason = "Burst arrêté avant la fin prévue"
            if complete and not reason:
                reason = "Fin normale après le délai de grâce"

            self._replay_frames = deque(tail_frames)
            self._replay_bytes = sum(frame.size_bytes for frame in tail_frames)
            summary = BurstSummary(
                event_id=self._burst_event_id,
                first_sequence=first_sequence,
                last_sequence=event_frames[-1].sequence_id if event_frames else end_sequence,
                frame_count=len(event_frames),
                jpeg_bytes=sum(frame.size_bytes for frame in event_frames),
                complete=complete,
                reason=reason,
            )
            self._last_summary = summary
            self._last_event_reason = reason
            self._last_event_state = (
                "Événement complet" if complete else "Événement incomplet"
            )
            if complete:
                self._events_completed += 1
            else:
                self._events_incomplete += 1

            self._burst_frames = None
            self._burst_cursor = 0
            self._burst_bytes = 0
            self._burst_accepting = False
            self._burst_truncated = False
            self._burst_reason = ""
            self._burst_first_sequence = None
            self._burst_start_incomplete = False
            self._condition.notify_all()
            return summary

    def mark_burst_incomplete(self, reason: str) -> None:
        """Signale une erreur sur une frame sans arrêter les autres analyses."""

        with self._condition:
            if self._burst_frames is not None:
                self._burst_truncated = True
                if not self._burst_reason:
                    self._burst_reason = reason
                self._condition.notify_all()

    def stop_burst_accepting(self, reason: str) -> None:
        """Arrête l’ajout au burst et le marque incomplet, sans vider les images retenues.

        Les images déjà stockées restent analysables dans l’ordre. Cette méthode
        sert notamment à clôturer un événement après expiration du délai de
        reconnexion de la caméra.
        """

        with self._condition:
            if self._burst_frames is None:
                return
            self._burst_accepting = False
            self._burst_truncated = True
            if not self._burst_reason:
                self._burst_reason = reason
            self._last_event_reason = self._burst_reason
            self._last_event_state = "Burst incomplet — arrêt de la réception"
            self._condition.notify_all()

    def wake_all(self) -> None:
        with self._condition:
            self._condition.notify_all()

    def _buffered_bytes_locked(self) -> int:
        return self._prebuffer_bytes + self._replay_bytes + self._burst_bytes

    def _record_drop_locked(self, sequence_id: int) -> None:
        self._frames_dropped += 1
        self._last_drop_sequence = sequence_id

    def snapshot(self) -> dict[str, object]:
        with self._condition:
            buffered_frames = (
                len(self._prebuffer)
                + len(self._replay_frames)
                + (len(self._burst_frames) if self._burst_frames is not None else 0)
            )
            state = "BURST" if self._burst_frames is not None else "SURVEILLANCE"
            if self._burst_frames is not None and not self._burst_accepting:
                if "reconnexion" in self._burst_reason.lower():
                    state = "BURST — RECONNEXION EXPIRÉE"
                else:
                    state = "BURST — ARRÊT MÉMOIRE"
            if self._replay_frames:
                state += " / REJEU"
            return {
                "mode_buffer": state,
                "buffered_bytes": self._buffered_bytes_locked(),
                "buffered_mib": self._buffered_bytes_locked() / (1024 * 1024),
                "buffer_limit_mib": self.max_buffer_bytes / (1024 * 1024),
                "buffered_frames": buffered_frames,
                "prebuffer_frames": len(self._prebuffer),
                "replay_frames": len(self._replay_frames),
                "burst_frames": len(self._burst_frames) if self._burst_frames is not None else 0,
                "burst_cursor": self._burst_cursor,
                "burst_last_sequence": (
                    self._burst_frames[-1].sequence_id
                    if self._burst_frames
                    else -1
                ),
                "burst_accepting": self._burst_accepting,
                "burst_truncated": self._burst_truncated,
                "frames_received_by_buffer": self._received_frames,
                "frames_dropped_by_buffer": self._frames_dropped,
                "last_dropped_sequence": self._last_drop_sequence,
                "capacity_stops": self._capacity_stops,
                "events_started": self._events_started,
                "events_completed": self._events_completed,
                "events_incomplete": self._events_incomplete,
                "last_event_state": self._last_event_state,
                "last_event_reason": self._last_event_reason,
                "last_event": self._last_summary,
                "latest_received_sequence": self._latest_received_sequence,
            }
