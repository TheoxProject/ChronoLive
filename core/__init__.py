"""Core infrastructure for ChronoLive modular architecture."""

from core.events import EventBus
from core.registry import (
    ModuleRegistry,
    ModuleSpec,
    bind_app_core,
    get_event_bus,
    get_registry,
)

__all__ = [
    "EventBus",
    "ModuleRegistry",
    "ModuleSpec",
    "bind_app_core",
    "get_event_bus",
    "get_registry",
]
