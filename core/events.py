"""Thread-safe event bus decoupling ChronoLive core from optional modules."""

from __future__ import annotations

import logging
import threading
from collections import defaultdict
from collections.abc import Callable
from typing import Any

logger = logging.getLogger(__name__)

EventListener = Callable[..., None]
OwnerFilter = Callable[[str], bool]


class EventBus:
    """Thread-safe publish/subscribe event bus for inter-module notifications."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._listeners: dict[str, list[tuple[EventListener, str | None]]] = defaultdict(list)
        self._owner_filter: OwnerFilter | None = None

    def set_owner_filter(self, predicate: OwnerFilter | None) -> None:
        """Register an optional predicate deciding whether an owner's listeners are active."""
        with self._lock:
            self._owner_filter = predicate

    def subscribe(
        self,
        event_name: str,
        callback: EventListener,
        *,
        owner: str | None = None,
    ) -> None:
        """Register a listener for ``event_name`` with an optional owning module name."""
        with self._lock:
            entry = (callback, owner)
            listeners = self._listeners[event_name]
            if entry not in listeners:
                listeners.append(entry)

    def unsubscribe(self, event_name: str, callback: EventListener) -> None:
        """Remove all listener entries matching ``callback`` from ``event_name``."""
        with self._lock:
            listeners = self._listeners.get(event_name)
            if listeners:
                self._listeners[event_name] = [
                    (cb, owner)
                    for cb, owner in listeners
                    if cb != callback
                ]

    def emit(self, event_name: str, **payload: Any) -> None:
        """Invoke active listeners subscribed to ``event_name`` without failing the caller."""
        with self._lock:
            listeners = list(self._listeners.get(event_name, ()))
            owner_filter = self._owner_filter

        for callback, owner in listeners:
            if owner is not None and owner_filter is not None:
                try:
                    if not owner_filter(owner):
                        continue
                except Exception:
                    logger.warning(
                        "Owner filter failed for event '%s' (%s)",
                        event_name,
                        owner,
                        exc_info=True,
                    )
                    continue

            try:
                callback(**payload)
            except Exception:
                logger.warning(
                    "Event listener failed for event '%s' (%r)",
                    event_name,
                    callback,
                    exc_info=True,
                )

    def clear(self) -> None:
        """Remove all registered event listeners."""
        with self._lock:
            self._listeners.clear()
