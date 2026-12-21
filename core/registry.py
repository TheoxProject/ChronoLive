"""Module specification and fault-tolerant registry for ChronoLive core and optional modules."""

from __future__ import annotations

import importlib
import json
import logging
import os
import pkgutil
import tempfile
import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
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
    on_disable: Callable[[], None] | None = None
    display_name: str | None = None
    description: str = ""
    icon: str = "module"
    allow_without_race: bool = False


class ModuleRegistry:
    """Discovers, validates, and manages core and optional ChronoLive modules."""

    CORE_MODULE_PATHS = (
        "modules.dashboard",
        "modules.inscription",
        "modules.chronometrage",
        "modules.resultats",
        "modules.controle",
    )
    EXTRA_OPTIONAL_MODULE_PATHS = ("debug.database",)

    def __init__(
        self,
        event_bus: EventBus | None = None,
        *,
        state_file: Path | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self.event_bus = event_bus if event_bus is not None else EventBus()
        self._state_file = Path(state_file) if state_file is not None else None
        self._loaded: dict[str, ModuleSpec] = {}
        self._module_paths: dict[str, str] = {}
        self._blueprint_owners: dict[str, str] = {}
        self._standby: set[str] = set()
        self._env_disabled: set[str] = set()
        self._failed: dict[str, str] = {}

        self.event_bus.set_owner_filter(self.is_enabled)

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

    def _load_persisted_disabled(self) -> set[str]:
        """Read persisted disabled optional module names from ``_state_file`` safely."""
        if self._state_file is None or not self._state_file.exists():
            return set()

        try:
            raw_text = self._state_file.read_text(encoding="utf-8")
            payload = json.loads(raw_text)
            raw_disabled = payload.get("disabled", [])
            if not isinstance(raw_disabled, list):
                raise ValueError("'disabled' field must be a list.")
            return {
                str(item).strip().lower()
                for item in raw_disabled
                if str(item).strip()
            }
        except (OSError, ValueError, TypeError) as exc:
            logger.warning(
                "Unable to load persisted module state from '%s': %s",
                self._state_file,
                exc,
            )
            return set()

    def _save_persisted_disabled(self) -> None:
        """Atomically persist current standby optional module names to ``_state_file``."""
        if self._state_file is None:
            return

        with self._lock:
            payload = {"disabled": sorted(self._standby)}

        self._state_file.parent.mkdir(parents=True, exist_ok=True)
        fd, temp_name = tempfile.mkstemp(
            dir=str(self._state_file.parent),
            prefix=".modules_state_",
            suffix=".tmp",
        )
        temp_path = Path(temp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, indent=2)
                handle.write("\n")
            os.replace(temp_path, self._state_file)
        except Exception:
            if temp_path.exists():
                temp_path.unlink(missing_ok=True)
            raise

    def register_spec(
        self,
        app: Flask,
        spec: ModuleSpec,
        *,
        force_required: bool | None = None,
        module_path: str | None = None,
    ) -> bool:
        """Register a ``ModuleSpec`` on ``app`` and execute its ``on_register`` hook."""
        is_required = spec.required if force_required is None else force_required

        try:
            app.register_blueprint(spec.blueprint)
            with self._lock:
                self._loaded[spec.name] = spec
                self._blueprint_owners[spec.blueprint.name] = spec.name
                self._module_paths[spec.name] = module_path or spec.blueprint.import_name
            if spec.on_register is not None:
                spec.on_register(app, self.event_bus)
            return True
        except Exception as exc:
            with self._lock:
                self._loaded.pop(spec.name, None)
                self._blueprint_owners.pop(spec.blueprint.name, None)
                self._module_paths.pop(spec.name, None)
            if is_required:
                raise
            logger.warning(
                "Optional module '%s' failed during registration: %s",
                spec.name,
                exc,
                exc_info=True,
            )
            with self._lock:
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
        persisted_disabled = self._load_persisted_disabled()

        for path in self.CORE_MODULE_PATHS:
            self._load_core_module(app, path, disabled_set)

        optional_paths = self.discover_optional_module_paths()
        for extra_path in extra_optional_paths:
            if extra_path not in optional_paths and extra_path not in self.CORE_MODULE_PATHS:
                optional_paths.append(extra_path)

        for path in optional_paths:
            self._load_optional_module(app, path, disabled_set, persisted_disabled)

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

        self.register_spec(app, spec, force_required=True, module_path=path)

    def _load_optional_module(
        self,
        app: Flask,
        path: str,
        disabled_set: set[str],
        persisted_disabled: set[str],
    ) -> None:
        leaf_name = path.rsplit(".", 1)[-1].lower()
        normalized_path = path.replace(".", "_").lower()

        if leaf_name in disabled_set or normalized_path in disabled_set:
            disabled_key = normalized_path if normalized_path in disabled_set else leaf_name
            with self._lock:
                self._env_disabled.add(disabled_key)
                self._module_paths[disabled_key] = path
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
            with self._lock:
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
            with self._lock:
                self._failed[path] = "Invalid MODULE_SPEC object"
            return

        if spec.name.lower() in disabled_set:
            with self._lock:
                self._env_disabled.add(spec.name)
                self._module_paths[spec.name] = path
            logger.info("Optional module '%s' disabled by configuration.", spec.name)
            return

        registered = self.register_spec(app, spec, force_required=False, module_path=path)
        if not registered:
            return

        if (
            spec.name.lower() in persisted_disabled
            or leaf_name in persisted_disabled
            or normalized_path in persisted_disabled
        ):
            with self._lock:
                self._standby.add(spec.name)
            logger.info("Optional module '%s' restored in standby state.", spec.name)

    def set_module_enabled(self, name: str, enabled: bool) -> dict[str, Any]:
        """Hot-enable or put an optional module in standby and persist the state."""
        with self._lock:
            normalized_name = name.lower()
            if name in self._env_disabled or normalized_name in self._env_disabled:
                raise ValueError(
                    f"Le module '{name}' est désactivé par la variable d'environnement CHRONOLIVE_DISABLED_MODULES."
                )

            if name in self._failed:
                raise ValueError(
                    f"Le module '{name}' est en erreur et ne peut pas être activé."
                )

            spec = self._loaded.get(name)
            if spec is None:
                raise KeyError(name)

            if spec.required:
                raise ValueError(
                    f"Le module cœur '{name}' est obligatoire et ne peut pas être désactivé."
                )

            if enabled:
                self._standby.discard(name)
                on_disable_cb = None
            else:
                self._standby.add(name)
                on_disable_cb = spec.on_disable

            self._save_persisted_disabled()
            current_enabled = self.is_enabled(name)

        if on_disable_cb is not None:
            try:
                on_disable_cb()
            except Exception:
                logger.warning(
                    "on_disable callback failed for module '%s'.",
                    name,
                    exc_info=True,
                )

        return {
            "name": name,
            "enabled": current_enabled,
            "state": "active" if current_enabled else "standby",
        }

    def is_enabled(self, name: str) -> bool:
        """Return ``True`` if a module named ``name`` is loaded and not in standby."""
        with self._lock:
            return name in self._loaded and name not in self._standby

    def has_capability(self, capability: str) -> bool:
        """Return ``True`` if any active loaded module declares ``capability``."""
        with self._lock:
            return any(
                capability in spec.capabilities
                for name, spec in self._loaded.items()
                if name not in self._standby
            )

    def get_nav_items(self) -> list[ModuleSpec]:
        """Return active loaded modules with navigation metadata sorted by ``(nav_order, name)``."""
        with self._lock:
            items = [
                spec
                for name, spec in self._loaded.items()
                if name not in self._standby and spec.nav_label and spec.nav_endpoint
            ]
        return sorted(items, key=lambda spec: (spec.nav_order, spec.name))

    def get_dashboard_nav_items(self) -> list[dict[str, Any]]:
        """Return loaded modules (active and standby) with navigation state for the dashboard."""
        with self._lock:
            items = [
                spec
                for spec in self._loaded.values()
                if spec.nav_label and spec.nav_endpoint
            ]
            standby_copy = set(self._standby)

        sorted_items = sorted(items, key=lambda spec: (spec.nav_order, spec.name))
        return [
            {
                "name": spec.name,
                "nav_label": spec.nav_label,
                "nav_endpoint": spec.nav_endpoint,
                "enabled": spec.name not in standby_copy,
            }
            for spec in sorted_items
        ]

    def get_public_endpoints(self) -> set[str]:
        """Return the union of all ``public_endpoints`` declared by active loaded modules."""
        endpoints: set[str] = set()
        with self._lock:
            for name, spec in self._loaded.items():
                if name not in self._standby:
                    endpoints.update(spec.public_endpoints)
        return endpoints

    def has_any_registered_public_endpoints(self) -> bool:
        """Return ``True`` if any registered module (active or standby) has public endpoints."""
        with self._lock:
            return any(bool(spec.public_endpoints) for spec in self._loaded.values())

    def is_endpoint_disabled(self, endpoint: str | None) -> bool:
        """Return ``True`` if ``endpoint`` belongs to a loaded module currently in standby."""
        return self.get_disabled_module_for_endpoint(endpoint) is not None

    def get_disabled_module_for_endpoint(self, endpoint: str | None) -> ModuleSpec | None:
        """Return the standby ``ModuleSpec`` owning ``endpoint``, or ``None``."""
        if not endpoint or "." not in endpoint:
            return None
        blueprint_name = endpoint.split(".", 1)[0]
        with self._lock:
            owner = self._blueprint_owners.get(blueprint_name)
            if owner is not None and owner in self._standby:
                return self._loaded.get(owner)
        return None

    def is_registered_public_endpoint(self, endpoint: str | None) -> bool:
        """Return ``True`` if ``endpoint`` is declared public by any loaded module."""
        if not endpoint:
            return False
        with self._lock:
            return any(
                endpoint in spec.public_endpoints
                for spec in self._loaded.values()
            )

    def is_endpoint_allowed_without_race(self, endpoint: str | None) -> bool:
        """Return ``True`` if ``endpoint`` belongs to an active module allowed pre-race."""
        if not endpoint or "." not in endpoint:
            return False
        blueprint_name = endpoint.split(".", 1)[0]
        with self._lock:
            owner = self._blueprint_owners.get(blueprint_name)
            if owner is None or owner in self._standby:
                return False
            spec = self._loaded.get(owner)
            return bool(spec and spec.allow_without_race)

    def get_module_status(self, name: str) -> dict[str, Any] | None:
        """Query the optional ``get_status`` callback for an active module safely."""
        with self._lock:
            if name in self._standby:
                return None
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
        """Return a summary of loaded core, active/standby optional, disabled, and failed modules."""
        with self._lock:
            core_names = sorted(
                spec.name for spec in self._loaded.values() if spec.required
            )
            optional_active = sorted(
                spec.name
                for name, spec in self._loaded.items()
                if not spec.required and name not in self._standby
            )
            optional_standby = sorted(
                spec.name
                for name, spec in self._loaded.items()
                if not spec.required and name in self._standby
            )
            disabled_all = sorted(self._env_disabled | self._standby)
            failed_copy = dict(sorted(self._failed.items()))

        return {
            "core": core_names,
            "optional": optional_active,
            "standby": optional_standby,
            "disabled": disabled_all,
            "failed": failed_copy,
        }

    def get_control_board_snapshot(self) -> dict[str, Any]:
        """Return rich module telemetry for the control board interface."""
        with self._lock:
            loaded_items = list(self._loaded.items())
            standby_copy = set(self._standby)
            env_disabled_copy = sorted(self._env_disabled)
            failed_copy = dict(sorted(self._failed.items()))
            paths_copy = dict(self._module_paths)

        core_modules: list[dict[str, Any]] = []
        optional_modules: list[dict[str, Any]] = []

        for name, spec in sorted(loaded_items, key=lambda item: (item[1].nav_order, item[0])):
            enabled = name not in standby_copy
            metrics: dict[str, Any] = {}
            if enabled and spec.get_status is not None:
                try:
                    metrics = spec.get_status() or {}
                except Exception:
                    logger.warning(
                        "Status callback failed during snapshot for module '%s'.",
                        name,
                        exc_info=True,
                    )

            entry = {
                "name": spec.name,
                "display_name": spec.display_name or spec.nav_label or spec.name,
                "description": spec.description,
                "icon": spec.icon,
                "module_path": paths_copy.get(spec.name, spec.blueprint.import_name),
                "required": spec.required,
                "toggleable": not spec.required,
                "enabled": enabled,
                "state": "core" if spec.required else ("active" if enabled else "standby"),
                "nav_label": spec.nav_label,
                "nav_endpoint": spec.nav_endpoint,
                "nav_order": spec.nav_order,
                "public_endpoints": sorted(spec.public_endpoints),
                "capabilities": sorted(spec.capabilities),
                "metrics": metrics,
                "error": None,
            }

            if spec.required:
                core_modules.append(entry)
            else:
                optional_modules.append(entry)

        for name in env_disabled_copy:
            optional_modules.append(
                {
                    "name": name,
                    "display_name": name.replace("_", " ").title(),
                    "description": "Module désactivé au démarrage via CHRONOLIVE_DISABLED_MODULES.",
                    "icon": "lock",
                    "module_path": paths_copy.get(name, f"modules.{name}"),
                    "required": False,
                    "toggleable": False,
                    "enabled": False,
                    "state": "env_disabled",
                    "nav_label": None,
                    "nav_endpoint": None,
                    "nav_order": 999,
                    "public_endpoints": [],
                    "capabilities": [],
                    "metrics": {},
                    "error": "Verrouillé par CHRONOLIVE_DISABLED_MODULES",
                }
            )

        for key, err in failed_copy.items():
            optional_modules.append(
                {
                    "name": key,
                    "display_name": key.rsplit(".", 1)[-1].replace("_", " ").title(),
                    "description": "Module optionnel isolé suite à une erreur de chargement.",
                    "icon": "alert",
                    "module_path": paths_copy.get(key, key),
                    "required": False,
                    "toggleable": False,
                    "enabled": False,
                    "state": "failed",
                    "nav_label": None,
                    "nav_endpoint": None,
                    "nav_order": 999,
                    "public_endpoints": [],
                    "capabilities": [],
                    "metrics": {},
                    "error": err,
                }
            )

        planned_slots: list[dict[str, Any]] = []
        if not self.has_capability("auto_timing"):
            planned_slots.append(
                {
                    "name": "chronometrage_auto",
                    "display_name": "Chronométrage Auto (Caméra / IA)",
                    "description": (
                        "Emplacement prêt pour le futur pont entre le module autonome de détection "
                        "(YOLO / OpenVINO + EasyOCR dans detection/) et l'écran de chronométrage."
                    ),
                    "icon": "camera",
                    "module_path": "detection/ -> enregistrer_arrivee_auto()",
                    "required": False,
                    "toggleable": False,
                    "enabled": False,
                    "state": "slot",
                    "required_capability": "auto_timing",
                    "capabilities": ["auto_timing"],
                    "public_endpoints": [],
                    "metrics": {},
                    "error": None,
                }
            )

        return {
            "core_modules": core_modules,
            "optional_modules": optional_modules,
            "planned_slots": planned_slots,
            "summary": self.get_summary(),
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
