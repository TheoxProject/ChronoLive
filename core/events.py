"""Thread-safe event bus decoupling ChronoLive core from optional modules."""

from __future__ import annotations

import logging
import threading
from collections import defaultdict
from collections.abc import Callable
from typing import Any

logger = logging.getLogger(__name__)

EventListener = Callable[..., None]


class EventBus:
    """Thread-safe publish/subscribe event bus for inter-module notifications."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._listeners: dict[str, list[EventListener]] = defaultdict(list)

    def subscribe(self, event_name: str, callback: EventListener) -> None:
        """Register a listener for ``event_name`` if not already subscribed."""
        with self._lock:
            listeners = self._listeners[event_name]
            if callback not in listeners:
                listeners.append(callback)

    def unsubscribe(self, event_name: str, callback: EventListener) -> None:
        """Remove a listener from ``event_name`` if present."""
        with self._lock:
            listeners = self._listeners.get(event_name)
            if listeners and callback in listeners:
                listeners.remove(callback)

    def emit(self, event_name: str, **payload: Any) -> None:
        """Invoke all listeners subscribed to ``event_name`` without failing the caller."""
        with self._lock:
            listeners = list(self._listeners.get(event_name, ()))

        for callback in listeners:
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
