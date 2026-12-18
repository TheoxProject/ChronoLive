"""Module specification and fault-tolerant registry for ChronoLive core and optional modules."""

from __future__ import annotations

import importlib
import logging
import pkgutil
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from flask import Blueprint, Flask, current_app, has_app_context

from core.events import EventBus

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModuleSpec:
    """Declarative metadata describing a ChronoLive Flask module."""

    name: str
    blueprint: Blueprint
    required: bool = False
    nav_label: str | None = None
    nav_endpoint: str | None = None
    nav_order: int = 100
    public_endpoints: frozenset[str] = frozenset()
    capabilities: frozenset[str] = frozenset()
    on_register: Callable[[Flask, EventBus], None] | None = None
    get_status: Callable[[], dict[str, Any]] | None = None


class ModuleRegistry:
    """Discovers, validates, and registers core and optional ChronoLive modules."""

    CORE_MODULE_PATHS = (
        "modules.dashboard",
        "modules.inscription",
        "modules.chronometrage",
        "modules.resultats",
    )
    EXTRA_OPTIONAL_MODULE_PATHS = ("debug.database",)

    def __init__(self, event_bus: EventBus | None = None) -> None:
        self.event_bus = event_bus if event_bus is not None else EventBus()
        self._loaded: dict[str, ModuleSpec] = {}
        self._disabled: set[str] = set()
        self._failed: dict[str, str] = {}

    @classmethod
    def discover_optional_module_paths(cls) -> list[str]:
        """Discover non-core module import paths under ``modules/`` plus extra optional paths."""
        import modules

        core_set = set(cls.CORE_MODULE_PATHS)
        discovered: list[str] = []

        for module_info in pkgutil.iter_modules(modules.__path__):
            if module_info.name.startswith("_"):
                continue
            dotted_path = f"modules.{module_info.name}"
            if dotted_path not in core_set:
                discovered.append(dotted_path)

        discovered.sort()
        for extra_path in cls.EXTRA_OPTIONAL_MODULE_PATHS:
            if extra_path not in core_set and extra_path not in discovered:
                discovered.append(extra_path)

        return discovered

    def register_spec(
        self,
        app: Flask,
        spec: ModuleSpec,
        *,
        force_required: bool | None = None,
    ) -> bool:
        """Register a ``ModuleSpec`` on ``app`` and execute its ``on_register`` hook."""
        is_required = spec.required if force_required is None else force_required

        try:
            app.register_blueprint(spec.blueprint)
            self._loaded[spec.name] = spec
            if spec.on_register is not None:
                spec.on_register(app, self.event_bus)
            return True
        except Exception as exc:
            self._loaded.pop(spec.name, None)
            if is_required:
                raise
            logger.warning(
                "Optional module '%s' failed during registration: %s",
                spec.name,
                exc,
                exc_info=True,
            )
            self._failed[spec.name] = str(exc)
            return False

    def load_all(
        self,
        app: Flask,
        *,
        disabled_modules: Iterable[str] | None = None,
        extra_optional_paths: Iterable[str] = (),
    ) -> None:
        """Load all required core modules first, then discover and load optional modules."""
        disabled_set = {
            item.strip().lower()
            for item in (disabled_modules or ())
            if item.strip()
        }

        for path in self.CORE_MODULE_PATHS:
            self._load_core_module(app, path, disabled_set)

        optional_paths = self.discover_optional_module_paths()
        for extra_path in extra_optional_paths:
            if extra_path not in optional_paths and extra_path not in self.CORE_MODULE_PATHS:
                optional_paths.append(extra_path)

        for path in optional_paths:
            self._load_optional_module(app, path, disabled_set)

    def _load_core_module(
        self,
        app: Flask,
        path: str,
        disabled_set: set[str],
    ) -> None:
        leaf_name = path.rsplit(".", 1)[-1].lower()
        normalized_path = path.replace(".", "_").lower()

        if leaf_name in disabled_set or normalized_path in disabled_set:
            logger.warning(
                "Core module '%s' cannot be disabled; loading anyway.",
                leaf_name,
            )

        module = importlib.import_module(path)
        spec = getattr(module, "MODULE_SPEC", None)
        if not isinstance(spec, ModuleSpec):
            raise RuntimeError(
                f"Core module '{path}' must define a valid MODULE_SPEC."
            )
        if not spec.required:
            raise RuntimeError(
                f"Core module '{path}' ({spec.name}) must have required=True."
            )

        if spec.name.lower() in disabled_set:
            logger.warning(
                "Core module '%s' cannot be disabled; loading anyway.",
                spec.name,
            )

        self.register_spec(app, spec, force_required=True)

    def _load_optional_module(
        self,
        app: Flask,
        path: str,
        disabled_set: set[str],
    ) -> None:
        leaf_name = path.rsplit(".", 1)[-1].lower()
        normalized_path = path.replace(".", "_").lower()

        if leaf_name in disabled_set or normalized_path in disabled_set:
            disabled_key = normalized_path if normalized_path in disabled_set else leaf_name
            self._disabled.add(disabled_key)
            logger.info("Optional module '%s' disabled by configuration.", path)
            return

        try:
            module = importlib.import_module(path)
        except Exception as exc:
            logger.warning(
                "Optional module '%s' failed to import: %s",
                path,
                exc,
                exc_info=True,
            )
            self._failed[path] = str(exc)
            return

        if not hasattr(module, "MODULE_SPEC"):
            return

        spec = getattr(module, "MODULE_SPEC")
        if not isinstance(spec, ModuleSpec):
            logger.warning(
                "Optional module '%s' defines an invalid MODULE_SPEC (%r); skipping.",
                path,
                spec,
            )
            self._failed[path] = "Invalid MODULE_SPEC object"
            return

        if spec.name.lower() in disabled_set:
            self._disabled.add(spec.name)
            logger.info("Optional module '%s' disabled by configuration.", spec.name)
            return

        self.register_spec(app, spec, force_required=False)

    def is_enabled(self, name: str) -> bool:
        """Return ``True`` if a module named ``name`` is currently loaded."""
        return name in self._loaded

    def has_capability(self, capability: str) -> bool:
        """Return ``True`` if any loaded module declares ``capability``."""
        return any(capability in spec.capabilities for spec in self._loaded.values())

    def get_nav_items(self) -> list[ModuleSpec]:
        """Return loaded modules with navigation metadata sorted by ``(nav_order, name)``."""
        items = [
            spec
            for spec in self._loaded.values()
            if spec.nav_label and spec.nav_endpoint
        ]
        return sorted(items, key=lambda spec: (spec.nav_order, spec.name))

    def get_public_endpoints(self) -> set[str]:
        """Return the union of all ``public_endpoints`` declared by loaded modules."""
        endpoints: set[str] = set()
        for spec in self._loaded.values():
            endpoints.update(spec.public_endpoints)
        return endpoints

    def get_module_status(self, name: str) -> dict[str, Any] | None:
        """Query the optional ``get_status`` callback for a loaded module safely."""
        spec = self._loaded.get(name)
        if spec is None or spec.get_status is None:
            return None
        try:
            return spec.get_status()
        except Exception:
            logger.warning(
                "Status callback failed for module '%s'.",
                name,
                exc_info=True,
            )
            return None

    def get_summary(self) -> dict[str, Any]:
        """Return a summary of loaded core, loaded optional, disabled, and failed modules."""
        core_names = sorted(
            spec.name for spec in self._loaded.values() if spec.required
        )
        optional_names = sorted(
            spec.name for spec in self._loaded.values() if not spec.required
        )
        return {
            "core": core_names,
            "optional": optional_names,
            "disabled": sorted(self._disabled),
            "failed": dict(sorted(self._failed.items())),
        }


_default_event_bus = EventBus()
_default_registry = ModuleRegistry(_default_event_bus)


def bind_app_core(
    app: Flask,
    registry: ModuleRegistry,
    event_bus: EventBus,
) -> None:
    """Attach ``registry`` and ``event_bus`` to ``app.extensions`` and module fallbacks."""
    global _default_event_bus, _default_registry

    app.extensions["chronolive_registry"] = registry
    app.extensions["chronolive_events"] = event_bus
    _default_registry = registry
    _default_event_bus = event_bus


def get_registry() -> ModuleRegistry:
    """Return the active ``ModuleRegistry`` for the current Flask app or default fallback."""
    if has_app_context():
        registry = current_app.extensions.get("chronolive_registry")
        if isinstance(registry, ModuleRegistry):
            return registry
    return _default_registry


def get_event_bus() -> EventBus:
    """Return the active ``EventBus`` for the current Flask app or default fallback."""
    if has_app_context():
        event_bus = current_app.extensions.get("chronolive_events")
        if isinstance(event_bus, EventBus):
            return event_bus
    return _default_event_bus
