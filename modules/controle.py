"""Core control board module for supervising and hot-toggling ChronoLive modules."""

from __future__ import annotations

from datetime import datetime
from time import monotonic

from flask import Blueprint, jsonify, render_template, request, url_for

from config import PORT_PRIVE, PORT_PUBLIC
from core import ModuleSpec, get_registry
from database import Session, base_est_initialisee
from models import Course

controle_bp = Blueprint(
    "controle",
    __name__,
)

CONTROL_START_TIME = monotonic()


def _format_uptime(seconds: float) -> str:
    """Format an elapsed duration in seconds as HH:MM:SS."""
    total_seconds = max(0, int(seconds))
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    secs = total_seconds % 60
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def _resolve_open_url(module_entry: dict) -> str | None:
    """Resolve an operator URL for a loaded module when clickable."""
    if not module_entry.get("enabled"):
        return None

    nav_endpoint = module_entry.get("nav_endpoint")
    if nav_endpoint:
        try:
            return url_for(nav_endpoint)
        except Exception:
            return None

    if module_entry.get("name") == "debug_database":
        try:
            return url_for("debug_database.database")
        except Exception:
            return None

    if module_entry.get("name") == "dashboard":
        try:
            return url_for("dashboard.dashboard")
        except Exception:
            return None

    return None


def _get_active_course_info() -> dict | None:
    """Return active race metadata if a database is currently initialized."""
    if not base_est_initialisee():
        return None

    session = Session()
    try:
        course = session.query(Course).first()
        if course is None:
            return None
        return {
            "nom": course.nom,
            "lieu": course.lieu,
            "date": course.date.strftime("%d/%m/%Y") if course.date else None,
            "type_course": course.type_course,
        }
    except Exception:
        return None
    finally:
        session.close()


def _build_control_board_payload() -> dict:
    """Assemble the complete JSON telemetry payload for ``/controle/data``."""
    registry = get_registry()
    snapshot = registry.get_control_board_snapshot()

    for group_key in ("core_modules", "optional_modules"):
        for mod in snapshot[group_key]:
            mod["open_url"] = _resolve_open_url(mod)

    race_loaded = base_est_initialisee()
    return {
        "race_loaded": race_loaded,
        "course": _get_active_course_info(),
        "uptime": _format_uptime(monotonic() - CONTROL_START_TIME),
        "ports": {
            "private": PORT_PRIVE,
            "public": PORT_PUBLIC,
        },
        "tailscale_command": f"tailscale funnel {PORT_PUBLIC}",
        "back_url": url_for("dashboard.dashboard") if race_loaded else url_for("accueil"),
        "back_label": "Retour au Dashboard" if race_loaded else "Retour aux courses",
        "snapshot": snapshot,
        "horodatage": datetime.now().strftime("%H:%M:%S"),
    }


@controle_bp.route("/controle")
def controle():
    """Render the modular control board interface."""
    race_loaded = base_est_initialisee()
    return render_template(
        "controle.html",
        race_loaded=race_loaded,
        back_url=url_for("dashboard.dashboard") if race_loaded else url_for("accueil"),
        back_label="← Retour au Dashboard" if race_loaded else "← Retour aux courses",
    )


@controle_bp.route("/controle/data")
def controle_data():
    """Return live module topology and telemetry as JSON."""
    return jsonify(_build_control_board_payload())


@controle_bp.route("/controle/toggle/<string:module_name>", methods=["POST"])
def toggle_module(module_name: str):
    """Hot-enable or put an optional module in standby and return updated telemetry."""
    registry = get_registry()
    body = request.get_json(silent=True)
    if isinstance(body, dict) and "enabled" in body:
        enabled = bool(body["enabled"])
    else:
        enabled = not registry.is_enabled(module_name)

    try:
        result = registry.set_module_enabled(module_name, enabled)
    except KeyError:
        return (
            jsonify(
                {
                    "ok": False,
                    "error": f"Module '{module_name}' introuvable.",
                }
            ),
            404,
        )
    except ValueError as exc:
        return (
            jsonify(
                {
                    "ok": False,
                    "error": str(exc),
                }
            ),
            400,
        )

    return jsonify(
        {
            "ok": True,
            "result": result,
            "data": _build_control_board_payload(),
        }
    )


MODULE_SPEC = ModuleSpec(
    name="controle",
    blueprint=controle_bp,
    required=True,
    nav_label=None,
    nav_endpoint=None,
    nav_order=50,
    display_name="Gestionnaire de modules",
    description="Supervision de l'architecture modulaire et activation des modules optionnels sans redémarrage.",
    icon="cpu",
)
