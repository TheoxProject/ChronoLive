"""Unit and integration tests for ChronoLive core and optional module architecture."""

from __future__ import annotations

import json
import logging
import re
import sys
import tempfile
import types
import unittest
from datetime import date, datetime, time
from pathlib import Path

from unittest.mock import patch

from flask import Blueprint

import app as chronolive_app
import database
from config import PORT_PRIVE, PORT_PUBLIC, STATUT_ARRIVE, STATUT_PRET, TYPE_CLM, TYPE_GRIMPEE
from core import ModuleSpec
from models import Arrivee, Base, Coureur, Course
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker


class ModularArchitectureTestCase(unittest.TestCase):
    """Verify core invariance, optional module discovery, fault tolerance, and UI state."""

    def setUp(self) -> None:
        self._prev_engine = database.engine
        self._prev_base_initialisee = database.base_initialisee
        self._prev_session_bind = database.Session.kw.get("bind")
        self._temp_dir: tempfile.TemporaryDirectory[str] | None = None

    def tearDown(self) -> None:
        if database.engine is not None and database.engine is not self._prev_engine:
            database.engine.dispose()

        database.engine = self._prev_engine
        database.base_initialisee = self._prev_base_initialisee
        database.Session.configure(bind=self._prev_session_bind)

        if self._temp_dir is not None:
            self._temp_dir.cleanup()

    def _init_temp_race_db(self, *, with_ready_rider: bool = True) -> Path:
        """Create and bind an isolated SQLite race database without touching courses/."""
        self._temp_dir = tempfile.TemporaryDirectory()
        db_path = Path(self._temp_dir.name) / "test_race.db"

        temp_engine = create_engine(
            database.construire_url_sqlite(db_path),
            connect_args={"check_same_thread": False},
        )
        try:
            Base.metadata.create_all(bind=temp_engine)
            TempSession = sessionmaker(bind=temp_engine)
            session = TempSession()
            try:
                course = Course(
                    nom="Test Modular Race",
                    date=date(2026, 9, 29),
                    lieu="Test City",
                    type_course=TYPE_CLM,
                    heure_depart=time(9, 0, 0),
                )
                session.add(course)

                if with_ready_rider:
                    rider = Coureur(
                        nom="DUPONT",
                        prenom="Jean",
                        sexe="M",
                        date_naissance=date(1995, 5, 10),
                        categorie="Open",
                        dossard=42,
                        heure_depart=time(9, 1, 0),
                        statut=STATUT_PRET,
                    )
                    session.add(rider)

                session.commit()
            finally:
                session.close()
        finally:
            temp_engine.dispose()

        database.initialiser_base(db_path)
        return db_path

    def test_default_app_loads_core_and_optional_modules(self) -> None:
        flask_app = chronolive_app.create_app(disabled_modules=(), state_file=None)
        registry = flask_app.extensions["chronolive_registry"]

        self.assertEqual(
            sorted(flask_app.blueprints.keys()),
            [
                "chronometrage",
                "classement_live",
                "controle",
                "dashboard",
                "debug_database",
                "detection_live",
                "inscription",
                "resultats",
            ],
        )
        self.assertEqual(
            registry.get_public_endpoints(),
            {
                "classement_live.classement_live",
                "classement_live.classement_live_stream",
            },
        )
        summary = registry.get_summary()
        self.assertEqual(
            summary["core"],
            ["chronometrage", "controle", "dashboard", "inscription", "resultats"],
        )
        self.assertEqual(
            summary["optional"],
            ["classement_live", "debug_database", "detection_live"],
        )
        self.assertEqual(summary["standby"], [])
        self.assertEqual(summary["disabled"], [])
        self.assertEqual(summary["failed"], {})

    def test_disable_classement_live_keeps_core_working(self) -> None:
        self._init_temp_race_db(with_ready_rider=True)
        flask_app = chronolive_app.create_app(
            disabled_modules={"classement_live"},
            state_file=None,
        )
        registry = flask_app.extensions["chronolive_registry"]

        self.assertFalse(registry.is_enabled("classement_live"))
        self.assertEqual(registry.get_public_endpoints(), set())
        self.assertNotIn("classement_live", flask_app.blueprints)

        client = flask_app.test_client()
        private_url = f"http://127.0.0.1:{PORT_PRIVE}"

        # Dashboard renders cleanly with only loaded navigation modules.
        dash_resp = client.get("/dashboard", base_url=private_url)
        self.assertEqual(dash_resp.status_code, 200)
        dash_html = dash_resp.get_data(as_text=True)
        nav_match = re.search(
            r'<nav class="navigation">(.*?)</nav>',
            dash_html,
            re.DOTALL,
        )
        self.assertIsNotNone(nav_match)
        nav_html = nav_match.group(1)
        self.assertIn("Inscriptions", nav_html)
        self.assertIn("Chronométrage", nav_html)
        self.assertIn("Résultats", nav_html)
        self.assertNotIn("Classement live", nav_html)

        # Dashboard JSON payload reflects active race DB and disabled public ranking.
        data_resp = client.get("/dashboard/data", base_url=private_url)
        self.assertEqual(data_resp.status_code, 200)
        payload = data_resp.get_json()
        self.assertTrue(payload["database"])
        self.assertEqual(payload["course"]["nom"], "Test Modular Race")
        self.assertEqual(payload["course_stats"]["total_coureurs"], 1)
        self.assertFalse(payload["systeme"]["public_server_enabled"])
        self.assertIsNone(payload["systeme"]["serveur_public"])
        self.assertFalse(payload["systeme"]["live_ranking_enabled"])
        self.assertIsNone(payload["systeme"]["sse_clients"])

        # Timing screen shows manual active and auto mode unavailable/disabled.
        chrono_resp = client.get("/chronometrage", base_url=private_url)
        self.assertEqual(chrono_resp.status_code, 200)
        chrono_html = chrono_resp.get_data(as_text=True)
        self.assertIn('data-auto-available="false"', chrono_html)
        self.assertIn('id="modeSwitch"', chrono_html)
        self.assertIn("mode auto non disponible", chrono_html)

        # Full manual arrival lifecycle works without classement_live loaded.
        record_resp = client.post(
            "/enregistrer_arrivee",
            base_url=private_url,
            follow_redirects=False,
        )
        self.assertEqual(record_resp.status_code, 302)

        assoc_resp = client.post(
            "/associer_arrivee/1",
            data={"dossard": "42"},
            base_url=private_url,
            follow_redirects=False,
        )
        self.assertEqual(assoc_resp.status_code, 302)

        verify_data = client.get("/dashboard/data", base_url=private_url).get_json()
        self.assertEqual(verify_data["course_stats"]["arrivees_classees"], 1)

        del_resp = client.post(
            "/supprimer_arrivee/1",
            base_url=private_url,
            follow_redirects=False,
        )
        self.assertEqual(del_resp.status_code, 302)

        after_del = client.get("/dashboard/data", base_url=private_url).get_json()
        self.assertEqual(after_del["course_stats"]["arrivees_classees"], 0)

    def test_core_modules_cannot_be_disabled(self) -> None:
        with self.assertLogs("core.registry", level=logging.WARNING):
            flask_app = chronolive_app.create_app(
                disabled_modules={
                    "chronometrage",
                    "controle",
                    "inscription",
                    "dashboard",
                    "resultats",
                },
                state_file=None,
            )

        registry = flask_app.extensions["chronolive_registry"]
        for core_name in ("chronometrage", "controle", "inscription", "dashboard", "resultats"):
            self.assertTrue(registry.is_enabled(core_name))

    def test_broken_optional_module_does_not_crash_app(self) -> None:
        broken_mod_name = "_test_broken_optional_module"
        broken_module = types.ModuleType(broken_mod_name)
        broken_module.MODULE_SPEC = "not-a-module-spec"
        sys.modules[broken_mod_name] = broken_module
        self.addCleanup(sys.modules.pop, broken_mod_name, None)

        with self.assertLogs("core.registry", level=logging.WARNING):
            flask_app = chronolive_app.create_app(
                disabled_modules=(),
                extra_optional_paths=(broken_mod_name, "nonexistent.optional.module"),
                state_file=None,
            )

        registry = flask_app.extensions["chronolive_registry"]
        summary = registry.get_summary()
        self.assertIn(broken_mod_name, summary["failed"])
        self.assertIn("nonexistent.optional.module", summary["failed"])
        self.assertTrue(registry.is_enabled("dashboard"))

    def test_custom_auto_timing_module_plugs_in_automatically(self) -> None:
        self._init_temp_race_db(with_ready_rider=False)

        auto_mod_name = "_test_auto_timing_module"
        auto_bp = Blueprint("chronometrage_auto", __name__)

        @auto_bp.route("/chrono_auto")
        def chrono_auto_page():
            return "Auto module OK", 200

        auto_module = types.ModuleType(auto_mod_name)
        auto_module.MODULE_SPEC = ModuleSpec(
            name="chronometrage_auto",
            blueprint=auto_bp,
            required=False,
            nav_label="Chrono Auto",
            nav_endpoint="chronometrage_auto.chrono_auto_page",
            nav_order=25,
            capabilities=frozenset({"auto_timing"}),
        )
        sys.modules[auto_mod_name] = auto_module
        self.addCleanup(sys.modules.pop, auto_mod_name, None)

        flask_app = chronolive_app.create_app(
            disabled_modules=(),
            extra_optional_paths=(auto_mod_name,),
            state_file=None,
        )
        registry = flask_app.extensions["chronolive_registry"]
        self.assertTrue(registry.has_capability("auto_timing"))

        client = flask_app.test_client()
        private_url = f"http://127.0.0.1:{PORT_PRIVE}"

        dash_html = client.get("/dashboard", base_url=private_url).get_data(as_text=True)
        self.assertIn("Chrono Auto", dash_html)
        self.assertIn("/chrono_auto", dash_html)

        auto_resp = client.get("/chrono_auto", base_url=private_url)
        self.assertEqual(auto_resp.status_code, 200)

        chrono_html = client.get("/chronometrage", base_url=private_url).get_data(as_text=True)
        self.assertIn('data-auto-available="true"', chrono_html)
        mode_switch_match = re.search(
            r'<input[^>]*id="modeSwitch"[^>]*>',
            chrono_html,
            re.DOTALL,
        )
        self.assertIsNotNone(mode_switch_match)
        self.assertNotIn("disabled", mode_switch_match.group(0))
        self.assertRegex(
            chrono_html,
            r'<div[^>]*id="modeStatus"[^>]*class="mode-status"[^>]*>\s*● Mode manuel actif\s*</div>',
        )

    def test_dual_port_isolation_preserved(self) -> None:
        self._init_temp_race_db(with_ready_rider=False)

        public_url = f"http://127.0.0.1:{PORT_PUBLIC}"
        private_url = f"http://127.0.0.1:{PORT_PRIVE}"

        # With live ranking enabled: public port serves only classement_live.
        app_with_live = chronolive_app.create_app(disabled_modules=(), state_file=None)
        client_live = app_with_live.test_client()
        self.assertEqual(
            client_live.get("/classement_live", base_url=public_url).status_code,
            200,
        )
        self.assertEqual(
            client_live.get("/dashboard", base_url=public_url).status_code,
            403,
        )
        self.assertEqual(
            client_live.get("/chronometrage", base_url=public_url).status_code,
            403,
        )
        self.assertEqual(
            client_live.get("/dashboard", base_url=private_url).status_code,
            200,
        )

        # With live ranking disabled: public port cannot access any page.
        app_without_live = chronolive_app.create_app(
            disabled_modules={"classement_live"},
            state_file=None,
        )
        client_no_live = app_without_live.test_client()
        self.assertEqual(
            client_no_live.get("/classement_live", base_url=public_url).status_code,
            403,
        )
        self.assertEqual(
            client_no_live.get("/dashboard", base_url=public_url).status_code,
            403,
        )

    def test_control_board_accessible_before_and_after_race_load_private_only(self) -> None:
        flask_app = chronolive_app.create_app(disabled_modules=(), state_file=None)
        client = flask_app.test_client()
        private_url = f"http://127.0.0.1:{PORT_PRIVE}"
        public_url = f"http://127.0.0.1:{PORT_PUBLIC}"

        # Before any race is loaded, /controle is still accessible on private port.
        self.assertFalse(database.base_est_initialisee())
        home_html = client.get("/", base_url=private_url).get_data(as_text=True)
        self.assertIn("Gestionnaire de modules", home_html)

        pre_resp = client.get("/controle", base_url=private_url)
        self.assertEqual(pre_resp.status_code, 200)
        pre_html = pre_resp.get_data(as_text=True)
        self.assertIn("GESTIONNAIRE DE MODULES", pre_html)
        self.assertIn("chronolive.css", pre_html)
        self.assertIn("cl-ctrl-workspace", pre_html)
        self.assertIn('id="topologyBoard"', pre_html)
        self.assertIn('id="pcbSvg"', pre_html)
        self.assertIn('id="node-core"', pre_html)
        self.assertIn('id="coreChipsGrid"', pre_html)
        self.assertIn('id="eventLog"', pre_html)
        self.assertIn('id="inspCommandSection"', pre_html)
        self.assertIn('id="inspCommandCode"', pre_html)
        self.assertIn('id="inspCopyCmdBtn"', pre_html)
        self.assertNotIn("à chaud", pre_html.lower())
        self.assertNotIn('mod.name === "chronometrage" ? "green"', pre_html)
        self.assertNotIn("https://", pre_html)

        pre_data = client.get("/controle/data", base_url=private_url).get_json()
        self.assertFalse(pre_data["race_loaded"])
        self.assertIsNone(pre_data["course"])
        self.assertEqual(pre_data["tailscale_command"], f"tailscale funnel {PORT_PUBLIC}")

        # Public port strictly blocks /controle and /controle/data.
        self.assertEqual(client.get("/controle", base_url=public_url).status_code, 403)
        self.assertEqual(client.get("/controle/data", base_url=public_url).status_code, 403)

        # After race load, /controle remains accessible and displays the active race.
        self._init_temp_race_db(with_ready_rider=False)
        post_data = client.get("/controle/data", base_url=private_url).get_json()
        self.assertTrue(post_data["race_loaded"])
        self.assertEqual(post_data["course"]["nom"], "Test Modular Race")
        self.assertEqual(
            client.get("/controle/data", base_url=public_url).status_code,
            403,
        )

    def test_hot_toggle_classement_live_updates_routes_events_and_persists(self) -> None:
        self._init_temp_race_db(with_ready_rider=False)
        assert self._temp_dir is not None
        state_file = Path(self._temp_dir.name) / "modules_state.json"

        flask_app = chronolive_app.create_app(
            disabled_modules=(),
            state_file=state_file,
        )
        client = flask_app.test_client()
        private_url = f"http://127.0.0.1:{PORT_PRIVE}"
        public_url = f"http://127.0.0.1:{PORT_PUBLIC}"

        # Initially active on public port and event bus.
        self.assertEqual(client.get("/classement_live", base_url=public_url).status_code, 200)

        ranking_calls = 0
        def fake_listener(**_kwargs: object) -> None:
            nonlocal ranking_calls
            ranking_calls += 1

        event_bus = flask_app.extensions["chronolive_events"]
        event_bus.subscribe("ranking_updated", fake_listener, owner="classement_live")
        event_bus.emit("ranking_updated")
        self.assertEqual(ranking_calls, 1)

        # Put classement_live into standby via hot toggle.
        off_resp = client.post(
            "/controle/toggle/classement_live",
            json={"enabled": False},
            base_url=private_url,
        )
        self.assertEqual(off_resp.status_code, 200)
        off_payload = off_resp.get_json()
        self.assertTrue(off_payload["ok"])
        self.assertFalse(off_payload["result"]["enabled"])
        self.assertEqual(off_payload["result"]["state"], "standby")

        # Public port shows dedicated 503 unavailable HTML page (never 403),
        # SSE returns 503 with Retry-After, and private port shows operator 503 page.
        pub_disabled_resp = client.get("/classement_live", base_url=public_url)
        self.assertEqual(pub_disabled_resp.status_code, 503)
        self.assertEqual(pub_disabled_resp.headers.get("Retry-After"), "10")
        pub_disabled_html = pub_disabled_resp.get_data(as_text=True)
        self.assertIn("Classement en direct momentanément indisponible", pub_disabled_html)
        self.assertIn("Vérification automatique", pub_disabled_html)
        self.assertIn("chronolive.css", pub_disabled_html)
        self.assertIn("cl-standby-card", pub_disabled_html)
        self.assertIn("Diffusion en pause", pub_disabled_html)
        self.assertNotIn("Accès interdit", pub_disabled_html)
        self.assertNotIn("/controle", pub_disabled_html)
        self.assertNotIn("/dashboard", pub_disabled_html)
        self.assertNotIn("https://", pub_disabled_html)

        stream_disabled_resp = client.get("/classement_live/stream", base_url=public_url)
        self.assertEqual(stream_disabled_resp.status_code, 503)
        self.assertEqual(stream_disabled_resp.headers.get("Retry-After"), "10")

        priv_disabled_resp = client.get("/classement_live", base_url=private_url)
        self.assertEqual(priv_disabled_resp.status_code, 503)
        priv_disabled_html = priv_disabled_resp.get_data(as_text=True)
        self.assertIn("Gestionnaire de modules", priv_disabled_html)
        self.assertIn("/controle", priv_disabled_html)
        self.assertIn("chronolive.css", priv_disabled_html)
        self.assertIn("cl-standby-card", priv_disabled_html)
        self.assertNotIn("https://", priv_disabled_html)

        # Private routes remain strictly 403 on public port even when live ranking is standby.
        self.assertEqual(client.get("/dashboard", base_url=public_url).status_code, 403)
        self.assertEqual(client.get("/controle", base_url=public_url).status_code, 403)

        # EventBus skips standby owner without restarting.
        event_bus.emit("ranking_updated")
        self.assertEqual(ranking_calls, 1)

        # Dashboard nav keeps Classement live visible but grayed out (disabled);
        # Gestionnaire de modules remains absent from nav and placed in Surveillance du système.
        dash_html = client.get("/dashboard", base_url=private_url).get_data(as_text=True)
        nav_match = re.search(r'<nav class="navigation">(.*?)</nav>', dash_html, re.DOTALL)
        self.assertIsNotNone(nav_match)
        nav_html = nav_match.group(1)
        self.assertIn("Classement live", nav_html)
        self.assertIn("navigation-button disabled", nav_html)
        self.assertIn('aria-disabled="true"', nav_html)
        self.assertNotRegex(nav_html, r'(?<![a-zA-Z-])href="/classement_live"')
        self.assertNotIn('data-module-name="controle"', nav_html)
        self.assertIn('class="system-module-button"', dash_html)
        self.assertIn("Gestionnaire de modules", dash_html)

        # State is persisted to JSON on disk.
        persisted = json.loads(state_file.read_text(encoding="utf-8"))
        self.assertEqual(persisted, {"disabled": ["classement_live"]})

        # New app instance restores standby state from state_file.
        restored_app = chronolive_app.create_app(
            disabled_modules=(),
            state_file=state_file,
        )
        restored_client = restored_app.test_client()
        self.assertEqual(
            restored_client.get("/classement_live", base_url=public_url).status_code,
            503,
        )
        self.assertTrue(
            restored_app.extensions["chronolive_registry"].has_any_registered_public_endpoints()
        )

        # Hot-enable restores public access immediately without restarting.
        on_resp = restored_client.post(
            "/controle/toggle/classement_live",
            json={"enabled": True},
            base_url=private_url,
        )
        self.assertEqual(on_resp.status_code, 200)
        self.assertEqual(
            restored_client.get("/classement_live", base_url=public_url).status_code,
            200,
        )
        dash_restored_html = restored_client.get("/dashboard", base_url=private_url).get_data(as_text=True)
        restored_nav_match = re.search(r'<nav class="navigation">(.*?)</nav>', dash_restored_html, re.DOTALL)
        self.assertIsNotNone(restored_nav_match)
        self.assertRegex(
            restored_nav_match.group(1),
            r'(?<![a-zA-Z-])href="/classement_live"',
        )
        persisted_after = json.loads(state_file.read_text(encoding="utf-8"))
        self.assertEqual(persisted_after, {"disabled": []})

    def test_hot_toggle_rejects_core_and_env_disabled_modules(self) -> None:
        flask_app = chronolive_app.create_app(
            disabled_modules={"classement_live"},
            state_file=None,
        )
        client = flask_app.test_client()
        private_url = f"http://127.0.0.1:{PORT_PRIVE}"

        for core_name in ("chronometrage", "controle"):
            resp = client.post(
                f"/controle/toggle/{core_name}",
                json={"enabled": False},
                base_url=private_url,
            )
            self.assertEqual(resp.status_code, 400)
            self.assertFalse(resp.get_json()["ok"])

        env_resp = client.post(
            "/controle/toggle/classement_live",
            json={"enabled": True},
            base_url=private_url,
        )
        self.assertEqual(env_resp.status_code, 400)
        self.assertIn("CHRONOLIVE_DISABLED_MODULES", env_resp.get_json()["error"])

    def test_control_board_planned_auto_slot_updates_when_auto_module_loaded(self) -> None:
        private_url = f"http://127.0.0.1:{PORT_PRIVE}"

        app_default = chronolive_app.create_app(disabled_modules=(), state_file=None)
        default_data = app_default.test_client().get("/controle/data", base_url=private_url).get_json()
        planned_names = [s["name"] for s in default_data["snapshot"]["planned_slots"]]
        self.assertIn("chronometrage_auto", planned_names)

        auto_mod_name = "_test_auto_slot_module"
        auto_bp = Blueprint("chronometrage_auto_slot", __name__)

        @auto_bp.route("/chrono_auto_slot")
        def auto_slot_view():
            return "OK", 200

        auto_module = types.ModuleType(auto_mod_name)
        auto_module.MODULE_SPEC = ModuleSpec(
            name="chronometrage_auto",
            blueprint=auto_bp,
            required=False,
            nav_label="Chrono Auto",
            nav_endpoint="chronometrage_auto_slot.auto_slot_view",
            capabilities=frozenset({"auto_timing"}),
        )
        sys.modules[auto_mod_name] = auto_module
        self.addCleanup(sys.modules.pop, auto_mod_name, None)

        app_with_auto = chronolive_app.create_app(
            disabled_modules=(),
            extra_optional_paths=(auto_mod_name,),
            state_file=None,
        )
        auto_data = app_with_auto.test_client().get("/controle/data", base_url=private_url).get_json()
        self.assertEqual(auto_data["snapshot"]["planned_slots"], [])
        optional_names = [m["name"] for m in auto_data["snapshot"]["optional_modules"]]
        self.assertIn("chronometrage_auto", optional_names)

    def test_standby_private_module_stays_403_on_public_port(self) -> None:
        self._init_temp_race_db(with_ready_rider=False)
        flask_app = chronolive_app.create_app(disabled_modules=(), state_file=None)
        client = flask_app.test_client()
        private_url = f"http://127.0.0.1:{PORT_PRIVE}"
        public_url = f"http://127.0.0.1:{PORT_PUBLIC}"

        toggle_resp = client.post(
            "/controle/toggle/debug_database",
            json={"enabled": False},
            base_url=private_url,
        )
        self.assertEqual(toggle_resp.status_code, 200)

        # Public port still rejects private standby modules with 403.
        self.assertEqual(
            client.get("/debug/database/", base_url=public_url).status_code,
            403,
        )

        # Private port shows friendly operator 503 page linking to Gestionnaire de modules.
        priv_resp = client.get("/debug/database/", base_url=private_url)
        self.assertEqual(priv_resp.status_code, 503)
        priv_html = priv_resp.get_data(as_text=True)
        self.assertIn("Debug Database est désactivé", priv_html)
        self.assertIn("Gestionnaire de modules", priv_html)
        self.assertIn("/controle", priv_html)
        self.assertIn("chronolive.css", priv_html)
        self.assertIn("cl-standby-card", priv_html)
        self.assertNotIn("https://", priv_html)

    def test_debug_database_renders_with_current_schema(self) -> None:
        self._init_temp_race_db(with_ready_rider=True)
        session = database.Session()
        try:
            session.add_all(
                [
                    Arrivee(
                        timestamp=datetime(2026, 9, 29, 9, 12, 34),
                        dossard_coureur=42,
                    ),
                    Arrivee(
                        timestamp=datetime(2026, 9, 29, 9, 13, 0),
                        dossard_coureur=None,
                    ),
                ]
            )
            session.commit()
        finally:
            session.close()

        flask_app = chronolive_app.create_app(disabled_modules=(), state_file=None)
        client = flask_app.test_client()
        private_url = f"http://127.0.0.1:{PORT_PRIVE}"
        public_url = f"http://127.0.0.1:{PORT_PUBLIC}"

        resp = client.get("/debug/database/", base_url=private_url)
        self.assertEqual(resp.status_code, 200)
        html = resp.get_data(as_text=True)
        self.assertIn("chronolive.css", html)
        self.assertIn("cl-db-panel", html)
        self.assertIn("cl-db-null", html)
        self.assertIn("NULL", html)
        self.assertIn('id="coureursSearch"', html)
        self.assertIn('id="coureursStatusFilter"', html)
        self.assertIn('data-arrivees-filter="unlinked"', html)
        self.assertIn('href="/dashboard"', html)
        self.assertIn('href="/controle"', html)
        self.assertIn("Test Modular Race", html)
        self.assertIn("DUPONT", html)
        self.assertIn("09:01:00", html)
        self.assertIn("2026-09-29 09:12:34", html)
        self.assertIn("2026-09-29 09:13:00", html)
        self.assertNotIn("1900-01-01", html)
        self.assertNotIn("https://", html)

        # Public port strictly rejects debug database access.
        self.assertEqual(
            client.get("/debug/database/", base_url=public_url).status_code,
            403,
        )

    def test_detection_live_private_only_and_accessible_before_and_during_race(self) -> None:
        flask_app = chronolive_app.create_app(disabled_modules=(), state_file=None)
        client = flask_app.test_client()
        private_url = f"http://127.0.0.1:{PORT_PRIVE}"
        public_url = f"http://127.0.0.1:{PORT_PUBLIC}"

        self.assertFalse(database.base_est_initialisee())
        home_html = client.get("/", base_url=private_url).get_data(as_text=True)
        self.assertNotIn("Suivi détection", home_html)
        self.assertNotIn('href="/detection"', home_html)

        pre_page = client.get("/detection", base_url=private_url)
        self.assertEqual(pre_page.status_code, 200)
        pre_html = pre_page.get_data(as_text=True)
        self.assertIn("Suivi Détection", pre_html)
        self.assertIn("Hors course", pre_html)
        self.assertIn("chronolive.css", pre_html)
        self.assertIn("cl-det-workspace", pre_html)
        self.assertIn('id="videoStage"', pre_html)
        self.assertIn('id="roiCanvas"', pre_html)
        self.assertIn('id="activeTracksList"', pre_html)
        self.assertIn('id="historyTableBody"', pre_html)
        self.assertIn('id="phoneGuide"', pre_html)
        self.assertNotIn("https://", pre_html)
        self.assertNotIn("innerHTML", pre_html)

        pre_data = client.get("/detection/data", base_url=private_url).get_json()
        self.assertFalse(pre_data["race_loaded"])
        self.assertIsNone(pre_data["course"])

        # Public port strictly rejects all /detection routes.
        for path in ("/detection", "/detection/data", "/detection/stream/annotated"):
            self.assertEqual(client.get(path, base_url=public_url).status_code, 403)
        self.assertEqual(
            client.post("/detection/config", json={}, base_url=public_url).status_code,
            403,
        )
        self.assertEqual(
            client.post("/detection/worker/start", json={}, base_url=public_url).status_code,
            403,
        )

        # After race load, /detection remains accessible and exposes race metadata.
        self._init_temp_race_db(with_ready_rider=True)
        post_data = client.get("/detection/data", base_url=private_url).get_json()
        self.assertTrue(post_data["race_loaded"])
        self.assertEqual(post_data["course"]["nom"], "Test Modular Race")
        self.assertEqual(post_data["roster_count"], 1)

    def test_detection_live_standby_toggle_and_zero_ml_imports(self) -> None:
        flask_app = chronolive_app.create_app(disabled_modules=(), state_file=None)
        client = flask_app.test_client()
        private_url = f"http://127.0.0.1:{PORT_PRIVE}"
        public_url = f"http://127.0.0.1:{PORT_PUBLIC}"

        # Put detection_live into standby from /controle.
        off_resp = client.post(
            "/controle/toggle/detection_live",
            json={"enabled": False},
            base_url=private_url,
        )
        self.assertEqual(off_resp.status_code, 200)
        self.assertEqual(off_resp.get_json()["result"]["state"], "standby")

        # Home page hides pre-race shortcut and /detection returns 503 standby page.
        home_html = client.get("/", base_url=private_url).get_data(as_text=True)
        self.assertNotIn("Suivi détection", home_html)

        priv_standby = client.get("/detection", base_url=private_url)
        self.assertEqual(priv_standby.status_code, 503)
        self.assertIn("Gestionnaire de modules", priv_standby.get_data(as_text=True))
        self.assertEqual(client.get("/detection", base_url=public_url).status_code, 403)

        # Core Flask app + detection_live must never pull ML/CV dependencies.
        forbidden = {"ultralytics", "easyocr", "openvino", "rapidocr_onnxruntime", "cv2"}
        self.assertEqual(forbidden & set(sys.modules.keys()), set())

    def test_detection_live_roster_enrichment_is_read_only(self) -> None:
        import modules.detection_live as detection_live

        self._init_temp_race_db(with_ready_rider=True)
        roster = detection_live._load_race_roster()
        self.assertIn("42", roster)

        enriched = detection_live._enrich_tracks(
            [
                {"track_id": 1, "bib_number": "42", "bib_stable": True},
                {"track_id": 2, "bib_number": "999", "bib_stable": False},
            ],
            roster,
        )
        self.assertTrue(enriched[0]["in_roster"])
        self.assertEqual(enriched[0]["rider_name"], "Jean DUPONT")
        self.assertEqual(enriched[0]["rider_category"], "Open")
        self.assertFalse(enriched[1]["in_roster"])
        self.assertIsNone(enriched[1]["rider_name"])

        # Step 1 monitoring must never create Arrivee rows or modify rider status.
        session = database.Session()
        try:
            self.assertEqual(session.query(Arrivee).count(), 0)
            rider = session.query(Coureur).filter_by(dossard=42).first()
            self.assertIsNotNone(rider)
            self.assertEqual(rider.statut, STATUT_PRET)
        finally:
            session.close()

    def test_partition_home_races_selects_featured_upcoming_and_past(self) -> None:
        empty = database.partition_home_races([], reference_date=date(2026, 9, 20))
        self.assertIsNone(empty["featured_race"])
        self.assertFalse(empty["featured_is_upcoming"])
        self.assertFalse(empty["featured_is_today"])
        self.assertEqual(empty["upcoming_races"], [])
        self.assertEqual(empty["past_races"], [])

        sample = [
            {"nom": "Past Old", "date": date(2026, 5, 10), "fichier": Path("2026-05-10_old.db")},
            {"nom": "Future Far", "date": date(2026, 10, 4), "fichier": Path("2026-10-04_far.db")},
            {"nom": "Today Race", "date": date(2026, 9, 20), "fichier": Path("2026-09-20_today.db")},
            {"nom": "Future Near", "date": date(2026, 9, 25), "fichier": Path("2026-09-25_near.db")},
            {"nom": "Past Recent", "date": date(2026, 7, 14), "fichier": Path("2026-07-14_recent.db")},
        ]

        with_today = database.partition_home_races(sample, reference_date=date(2026, 9, 20))
        self.assertEqual(with_today["featured_race"]["nom"], "Today Race")
        self.assertTrue(with_today["featured_is_upcoming"])
        self.assertTrue(with_today["featured_is_today"])
        self.assertEqual(
            [r["nom"] for r in with_today["upcoming_races"]],
            ["Future Near", "Future Far"],
        )
        self.assertEqual(
            [r["nom"] for r in with_today["past_races"]],
            ["Past Recent", "Past Old"],
        )

        future_only = [r for r in sample if r["nom"] != "Today Race"]
        with_future = database.partition_home_races(future_only, reference_date=date(2026, 9, 20))
        self.assertEqual(with_future["featured_race"]["nom"], "Future Near")
        self.assertTrue(with_future["featured_is_upcoming"])
        self.assertFalse(with_future["featured_is_today"])
        self.assertEqual([r["nom"] for r in with_future["upcoming_races"]], ["Future Far"])
        self.assertEqual([r["nom"] for r in with_future["past_races"]], ["Past Recent", "Past Old"])

        past_only = [r for r in sample if r["date"] < date(2026, 9, 20)]
        with_past = database.partition_home_races(past_only, reference_date=date(2026, 9, 20))
        self.assertEqual(with_past["featured_race"]["nom"], "Past Recent")
        self.assertFalse(with_past["featured_is_upcoming"])
        self.assertFalse(with_past["featured_is_today"])
        self.assertEqual(with_past["upcoming_races"], [])
        self.assertEqual([r["nom"] for r in with_past["past_races"]], ["Past Old"])

    def test_pre_race_ui_and_shared_stylesheet_served_cleanly(self) -> None:
        flask_app = chronolive_app.create_app(disabled_modules=(), state_file=None)
        client = flask_app.test_client()
        private_url = f"http://127.0.0.1:{PORT_PRIVE}"
        public_url = f"http://127.0.0.1:{PORT_PUBLIC}"

        # Shared stylesheet is served before race load on private port and on public port.
        for base in (private_url, public_url):
            css_resp = client.get("/static/css/chronolive.css", base_url=base)
            self.assertEqual(css_resp.status_code, 200)
            self.assertIn("--cl-accent", css_resp.get_data(as_text=True))
            css_resp.close()

        # New race form uses the shared stylesheet and keeps required inputs.
        new_resp = client.get("/nouvelle_course", base_url=private_url)
        self.assertEqual(new_resp.status_code, 200)
        new_html = new_resp.get_data(as_text=True)
        self.assertIn("chronolive.css", new_html)
        self.assertIn('name="nom"', new_html)
        self.assertIn('name="type_course"', new_html)

        # Populated home page sorts newest-first, renders featured race + timeline, and styles edit form.
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_courses = Path(tmp_dir)
            with patch.object(database, "COURSES_DIR", tmp_courses):
                past_path = database.creer_base_course(
                    nom="Past Crit Race",
                    date_course=date(2025, 6, 15),
                    lieu="Voiron",
                    type_course=TYPE_CLM,
                    heure_depart=time(14, 0),
                )
                upcoming_path = database.creer_base_course(
                    nom="Next Hill Climb",
                    date_course=date(2099, 9, 20),
                    lieu="Tullins",
                    type_course=TYPE_GRIMPEE,
                    heure_depart=time(9, 0),
                )

                listed = database.lister_courses()
                self.assertEqual(
                    [c["fichier"].name for c in listed],
                    [upcoming_path.name, past_path.name],
                )

                home_resp = client.get("/", base_url=private_url)
                self.assertEqual(home_resp.status_code, 200)
                home_html = home_resp.get_data(as_text=True)
                self.assertIn("chronolive.css", home_html)
                self.assertIn("Gestionnaire de modules", home_html)
                self.assertNotIn("Suivi détection", home_html)
                self.assertIn("Prochaine course", home_html)
                self.assertIn("Next Hill Climb", home_html)
                self.assertIn("Past Crit Race", home_html)
                self.assertIn("Passées", home_html)

                edit_resp = client.get(
                    f"/modifier_course/{upcoming_path.name}",
                    base_url=private_url,
                )
                self.assertEqual(edit_resp.status_code, 200)
                edit_html = edit_resp.get_data(as_text=True)
                self.assertIn("chronolive.css", edit_html)
                self.assertIn("Next Hill Climb", edit_html)
                self.assertIn("Départ commun", edit_html)

        # Shared stylesheet stays accessible after a race DB is initialized.
        self._init_temp_race_db(with_ready_rider=False)
        css_after = client.get("/static/css/chronolive.css", base_url=private_url)
        self.assertEqual(css_after.status_code, 200)
        css_after.close()

    def test_dashboard_cockpit_ui_and_race_type_payload(self) -> None:
        self._init_temp_race_db(with_ready_rider=True)
        flask_app = chronolive_app.create_app(disabled_modules=(), state_file=None)
        client = flask_app.test_client()
        private_url = f"http://127.0.0.1:{PORT_PRIVE}"
        public_url = f"http://127.0.0.1:{PORT_PUBLIC}"

        dash_resp = client.get("/dashboard", base_url=private_url)
        self.assertEqual(dash_resp.status_code, 200)
        dash_html = dash_resp.get_data(as_text=True)

        self.assertIn("chronolive.css", dash_html)
        self.assertIn("cl-cockpit", dash_html)
        self.assertIn('id="raceFilter"', dash_html)
        self.assertIn('id="pendingArrivalsCard"', dash_html)
        self.assertIn('class="system-module-button"', dash_html)
        self.assertIn('<nav class="navigation">', dash_html)
        nav_match = re.search(
            r'<nav class="navigation">(.*?)</nav>',
            dash_html,
            re.DOTALL,
        )
        self.assertIsNotNone(nav_match)
        nav_labels = re.findall(
            r'<span class="nav-label">([^<]+)</span>',
            nav_match.group(1),
        )
        self.assertEqual(
            nav_labels,
            ["Inscriptions", "Chronométrage", "Résultats", "Classement live", "Détection"],
        )
        self.assertIn("Test Modular Race", dash_html)
        self.assertIn("CLM", dash_html)
        self.assertNotIn("https://", dash_html)

        data_resp = client.get("/dashboard/data", base_url=private_url)
        self.assertEqual(data_resp.status_code, 200)
        payload = data_resp.get_json()
        self.assertEqual(payload["course"]["type_course"], TYPE_CLM)

        self.assertEqual(client.get("/dashboard", base_url=public_url).status_code, 403)

    def test_inscription_ui_and_rider_crud_flow(self) -> None:
        self._init_temp_race_db(with_ready_rider=True)
        flask_app = chronolive_app.create_app(disabled_modules=(), state_file=None)
        client = flask_app.test_client()
        private_url = f"http://127.0.0.1:{PORT_PRIVE}"
        public_url = f"http://127.0.0.1:{PORT_PUBLIC}"

        # Private port renders redesigned offline UI; public port blocks it.
        resp = client.get("/inscription", base_url=private_url)
        self.assertEqual(resp.status_code, 200)
        html = resp.get_data(as_text=True)
        self.assertIn("chronolive.css", html)
        self.assertIn("cl-split-layout", html)
        self.assertIn('id="ridersTable"', html)
        self.assertIn('id="searchInput"', html)
        self.assertIn('id="categoryFilter"', html)
        self.assertIn('id="sexFilter"', html)
        self.assertIn("data-ready-filter", html)
        self.assertIn("Test Modular Race", html)
        self.assertIn("CLM", html)
        self.assertIn("DUPONT", html)
        self.assertNotIn("https://", html)
        self.assertEqual(client.get("/inscription", base_url=public_url).status_code, 403)

        # Create rider via POST /ajouter_coureur.
        add_resp = client.post(
            "/ajouter_coureur",
            data={
                "prenom": "Alice",
                "nom": "MARTIN",
                "licence": "48079999",
                "club": "UC Tullins",
                "sexe": "F",
                "date_naissance": "1998-04-12",
                "categorie": "Femme",
                "categorie_ffc": "Open2",
            },
            base_url=private_url,
            follow_redirects=False,
        )
        self.assertEqual(add_resp.status_code, 302)

        session = database.Session()
        try:
            alice = session.query(Coureur).filter_by(nom="MARTIN", prenom="Alice").first()
            self.assertIsNotNone(alice)
            alice_id = alice.id
        finally:
            session.close()

        after_add = client.get("/inscription", base_url=private_url).get_data(as_text=True)
        self.assertIn("MARTIN", after_add)
        self.assertIn("Alice", after_add)

        # Edit rider to assign bib + CLM start time with seconds -> status becomes ready.
        edit_resp = client.post(
            f"/modifier_coureur/{alice_id}",
            data={
                "prenom": "Alice",
                "nom": "MARTIN",
                "licence": "48079999",
                "club": "UC Tullins",
                "sexe": "F",
                "date_naissance": "1998-04-12",
                "categorie": "Femme",
                "categorie_ffc": "Open2",
                "dossard": "77",
                "heure_depart": "09:15:30",
            },
            base_url=private_url,
            follow_redirects=False,
        )
        self.assertEqual(edit_resp.status_code, 302)

        session = database.Session()
        try:
            alice = session.query(Coureur).filter_by(id=alice_id).first()
            self.assertIsNotNone(alice)
            self.assertEqual(alice.dossard, 77)
            self.assertEqual(alice.statut, STATUT_PRET)
        finally:
            session.close()

        after_edit = client.get("/inscription", base_url=private_url).get_data(as_text=True)
        self.assertIn("#77", after_edit)
        self.assertIn("09:15:30", after_edit)

        # Delete rider via POST /supprimer_coureur/<id>.
        del_resp = client.post(
            f"/supprimer_coureur/{alice_id}",
            base_url=private_url,
            follow_redirects=False,
        )
        self.assertEqual(del_resp.status_code, 302)

        after_del = client.get("/inscription", base_url=private_url).get_data(as_text=True)
        self.assertNotIn("MARTIN", after_del)

    def test_chronometrage_ui_missed_arrival_and_status_flow(self) -> None:
        self._init_temp_race_db(with_ready_rider=True)
        flask_app = chronolive_app.create_app(disabled_modules=(), state_file=None)
        client = flask_app.test_client()
        private_url = f"http://127.0.0.1:{PORT_PRIVE}"
        public_url = f"http://127.0.0.1:{PORT_PUBLIC}"

        # Private port renders redesigned offline UI; public port blocks it.
        resp = client.get("/chronometrage", base_url=private_url)
        self.assertEqual(resp.status_code, 200)
        html = resp.get_data(as_text=True)
        self.assertIn("chronolive.css", html)
        self.assertIn("cl-chrono-hero", html)
        self.assertIn("cl-arrivals-grid", html)
        self.assertIn('id="arrivalForm"', html)
        self.assertIn('id="paneStarters"', html)
        self.assertIn('id="paneRiders"', html)
        self.assertIn('id="managementSearch"', html)
        self.assertIn("CLM", html)
        self.assertIn("Test Modular Race", html)
        self.assertNotIn("https://", html)
        self.assertEqual(client.get("/chronometrage", base_url=public_url).status_code, 403)

        # Record a missed arrival with centiseconds.
        missed_resp = client.post(
            "/enregistrer_arrivee_passee",
            data={"heure": "09:12:34.56"},
            base_url=private_url,
            follow_redirects=False,
        )
        self.assertEqual(missed_resp.status_code, 302)

        after_missed = client.get("/chronometrage", base_url=private_url).get_data(as_text=True)
        self.assertIn("09:12:34.56", after_missed)

        # Associate the missed arrival with rider #42.
        session = database.Session()
        try:
            arrival = session.query(Arrivee).first()
            rider = session.query(Coureur).filter_by(dossard=42).first()
            self.assertIsNotNone(arrival)
            self.assertIsNotNone(rider)
            arrival_id = arrival.id
            rider_id = rider.id
        finally:
            session.close()

        assoc_resp = client.post(
            f"/associer_arrivee/{arrival_id}",
            data={"dossard": "42"},
            base_url=private_url,
            follow_redirects=False,
        )
        self.assertEqual(assoc_resp.status_code, 302)

        after_assoc = client.get("/chronometrage", base_url=private_url).get_data(as_text=True)
        self.assertIn("#42", after_assoc)
        self.assertIn("DUPONT", after_assoc)
        self.assertIn("09:12:34.56", after_assoc)

        # Transition arrived rider to DSQ and restore back to ready.
        dsq_resp = client.post(
            f"/modifier_statut/{rider_id}",
            data={"statut": "dsq"},
            base_url=private_url,
            follow_redirects=False,
        )
        self.assertEqual(dsq_resp.status_code, 302)

        session = database.Session()
        try:
            rider = session.query(Coureur).filter_by(id=rider_id).first()
            self.assertIsNotNone(rider)
            self.assertEqual(rider.statut, "dsq")
        finally:
            session.close()

        restore_resp = client.post(
            f"/modifier_statut/{rider_id}",
            data={"statut": "pret"},
            base_url=private_url,
            follow_redirects=False,
        )
        self.assertEqual(restore_resp.status_code, 302)

        session = database.Session()
        try:
            rider = session.query(Coureur).filter_by(id=rider_id).first()
            self.assertIsNotNone(rider)
            self.assertEqual(rider.statut, STATUT_PRET)
            self.assertEqual(session.query(Arrivee).count(), 0)
        finally:
            session.close()

    def test_results_ui_live_data_and_export_flow(self) -> None:
        self._init_temp_race_db(with_ready_rider=False)
        session = database.Session()
        try:
            session.add_all(
                [
                    Coureur(
                        nom="DUPONT",
                        prenom="Jean",
                        club="UC Tullins",
                        sexe="M",
                        date_naissance=date(1995, 5, 10),
                        categorie="Open",
                        categorie_ffc="Open1",
                        dossard=42,
                        heure_depart=time(9, 1, 0),
                        heure_arrivee=time(9, 21, 0),
                        temps_centisecondes=120000,
                        statut=STATUT_ARRIVE,
                    ),
                    Coureur(
                        nom="MARTIN",
                        prenom="Alice",
                        club="VC Voiron",
                        sexe="F",
                        date_naissance=date(1998, 4, 12),
                        categorie="Femme",
                        categorie_ffc="Open2",
                        dossard=77,
                        heure_depart=time(9, 2, 0),
                        heure_arrivee=time(9, 24, 30),
                        temps_centisecondes=135050,
                        statut=STATUT_ARRIVE,
                    ),
                ]
            )
            session.commit()
        finally:
            session.close()

        flask_app = chronolive_app.create_app(disabled_modules=(), state_file=None)
        client = flask_app.test_client()
        private_url = f"http://127.0.0.1:{PORT_PRIVE}"
        public_url = f"http://127.0.0.1:{PORT_PUBLIC}"

        # Private port renders redesigned offline UI with retractable export & live indicator.
        resp = client.get("/resultats", base_url=private_url)
        self.assertEqual(resp.status_code, 200)
        html = resp.get_data(as_text=True)
        self.assertIn("chronolive.css", html)
        self.assertIn("cl-split-layout", html)
        self.assertIn('id="btnToggleExport"', html)
        self.assertIn('id="liveRefreshPill"', html)
        self.assertIn('id="resultsTable"', html)
        self.assertIn('id="exportButton"', html)
        self.assertIn("CLM", html)
        self.assertIn("Test Modular Race", html)
        self.assertIn("DUPONT", html)
        self.assertIn("MARTIN", html)
        self.assertNotIn("https://", html)

        # Public port strictly blocks all results routes.
        for path in ("/resultats", "/resultats/data", "/export_resultats"):
            self.assertEqual(client.get(path, base_url=public_url).status_code, 403)

        # Live JSON endpoint: scratch ranking, ordering, gap, counts, updated_at.
        scratch_resp = client.get("/resultats/data?type=scratch", base_url=private_url)
        self.assertEqual(scratch_resp.status_code, 200)
        scratch = scratch_resp.get_json()
        self.assertEqual(scratch["titre"], "Classement Scratch")
        self.assertEqual(scratch["total"], 2)
        self.assertEqual([r["dossard"] for r in scratch["resultats"]], [42, 77])
        self.assertEqual(scratch["resultats"][0]["ecart_centisecondes"], 0)
        self.assertEqual(scratch["resultats"][1]["ecart_centisecondes"], 15050)
        self.assertEqual(scratch["category_counts"]["Open"], 1)
        self.assertEqual(scratch["category_counts"]["Femme"], 1)
        self.assertEqual(scratch["category_ffc_counts"]["Open1"], 1)
        self.assertEqual(scratch["category_ffc_counts"]["Open2"], 1)
        self.assertRegex(scratch["updated_at"], r"^\d{2}:\d{2}:\d{2}$")

        # Category filter.
        cat_resp = client.get("/resultats/data?type=categorie&valeur=Open", base_url=private_url)
        self.assertEqual(cat_resp.status_code, 200)
        cat_data = cat_resp.get_json()
        self.assertEqual(cat_data["titre"], "Classement Open")
        self.assertEqual([r["dossard"] for r in cat_data["resultats"]], [42])

        # FFC category filter.
        ffc_resp = client.get("/resultats/data?type=categorie_ffc&valeur=Open2", base_url=private_url)
        self.assertEqual(ffc_resp.status_code, 200)
        ffc_data = ffc_resp.get_json()
        self.assertEqual(ffc_data["titre"], "Classement FFC Open2")
        self.assertEqual([r["dossard"] for r in ffc_data["resultats"]], [77])

        # Sex filter.
        sex_resp = client.get("/resultats/data?type=sexe&valeur=F", base_url=private_url)
        self.assertEqual(sex_resp.status_code, 200)
        sex_data = sex_resp.get_json()
        self.assertEqual(sex_data["titre"], "Classement Femmes")
        self.assertEqual([r["dossard"] for r in sex_data["resultats"]], [77])

        # Invalid ranking type rejected.
        bad_resp = client.get("/resultats/data?type=bogus", base_url=private_url)
        self.assertEqual(bad_resp.status_code, 400)

        # CSV export & all-categories ZIP export.
        csv_resp = client.get("/export_resultats?type=scratch&format=csv", base_url=private_url)
        self.assertEqual(csv_resp.status_code, 200)
        self.assertIn("text/csv", csv_resp.headers.get("Content-Type", ""))
        csv_text = csv_resp.get_data(as_text=True)
        self.assertIn("DUPONT", csv_text)
        self.assertIn("MARTIN", csv_text)
        csv_resp.close()

        zip_resp = client.get("/export_resultats?type=categorie&format=csv", base_url=private_url)
        self.assertEqual(zip_resp.status_code, 200)
        self.assertEqual(zip_resp.mimetype, "application/zip")
        zip_resp.close()

    def test_classement_live_public_ui_and_sse_payload(self) -> None:
        self._init_temp_race_db(with_ready_rider=False)
        session = database.Session()
        try:
            session.add_all(
                [
                    Coureur(
                        nom="DUPONT",
                        prenom="Jean",
                        club="UC Tullins",
                        sexe="M",
                        date_naissance=date(1995, 5, 10),
                        categorie="Open",
                        categorie_ffc="Open1",
                        dossard=42,
                        heure_depart=time(9, 1, 0),
                        heure_arrivee=time(9, 21, 0),
                        temps_centisecondes=120000,
                        statut=STATUT_ARRIVE,
                    ),
                    Coureur(
                        nom="MARTIN",
                        prenom="Alice",
                        club="VC Voiron",
                        sexe="F",
                        date_naissance=date(1998, 4, 12),
                        categorie="Femme",
                        categorie_ffc="Open2",
                        dossard=77,
                        heure_depart=time(9, 2, 0),
                        heure_arrivee=time(9, 24, 30),
                        temps_centisecondes=135050,
                        statut=STATUT_ARRIVE,
                    ),
                ]
            )
            session.commit()
        finally:
            session.close()

        flask_app = chronolive_app.create_app(disabled_modules=(), state_file=None)
        client = flask_app.test_client()
        public_url = f"http://127.0.0.1:{PORT_PUBLIC}"

        # Public page renders offline amber-graphite UI with zero operator links.
        resp = client.get("/classement_live", base_url=public_url)
        self.assertEqual(resp.status_code, 200)
        html = resp.get_data(as_text=True)
        self.assertIn("chronolive.css", html)
        self.assertIn("cl-live-panel", html)
        self.assertIn('data-stream-url="/classement_live/stream"', html)
        self.assertIn('id="categoryFilter"', html)
        self.assertIn('id="sexFilter"', html)
        self.assertIn('id="searchInput"', html)
        self.assertIn("CLM", html)
        self.assertIn("Test Modular Race", html)
        self.assertIn("UC Tullins", html)
        self.assertIn("DUPONT", html)
        self.assertIn("MARTIN", html)
        self.assertNotIn("https://", html)
        for forbidden_href in (
            'href="/dashboard"',
            'href="/controle"',
            'href="/chronometrage"',
            'href="/inscription"',
            'href="/resultats"',
        ):
            self.assertNotIn(forbidden_href, html)

        # SSE stream emits initial JSON ranking including club, temps, and ecart.
        stream_resp = client.get(
            "/classement_live/stream",
            base_url=public_url,
            buffered=False,
        )
        try:
            self.assertEqual(stream_resp.status_code, 200)
            self.assertIn("text/event-stream", stream_resp.headers.get("Content-Type", ""))
            first_chunk = next(iter(stream_resp.response))
            chunk_text = first_chunk.decode("utf-8") if isinstance(first_chunk, bytes) else first_chunk
            self.assertTrue(chunk_text.startswith("data: "))
            payload = json.loads(chunk_text[len("data: "):].strip())
            self.assertEqual([r["dossard"] for r in payload], [42, 77])
            self.assertEqual(payload[0]["club"], "UC Tullins")
            self.assertIn("temps", payload[0])
            self.assertIn("ecart", payload[0])
        finally:
            stream_resp.close()

    def test_detection_model_discovery_presets_and_validation(self) -> None:
        import modules.detection_live as detection_live

        with tempfile.TemporaryDirectory() as tmp:
            models_dir = Path(tmp)
            ov_dir = models_dir / "yolo26s_openvino_model"
            ov_dir.mkdir()
            (ov_dir / "yolo26s.xml").write_text("<net/>", encoding="utf-8")

            ignored_dir = models_dir / "empty_dir"
            ignored_dir.mkdir()

            (models_dir / "yolo26m.pt").write_bytes(b"pt")
            (models_dir / "yolo26a.onnx").write_bytes(b"onnx")
            (models_dir / "notes.txt").write_text("ignore", encoding="utf-8")

            discovered = detection_live._discover_yolo_models(models_dir)
            self.assertEqual(
                [item["id"] for item in discovered],
                ["yolo26s_openvino_model", "yolo26m.pt", "yolo26a.onnx"],
            )
            self.assertEqual(discovered[0]["label"], "yolo26s · OpenVINO")
            self.assertEqual(discovered[1]["label"], "yolo26m · PyTorch (.pt)")
            self.assertEqual(discovered[2]["label"], "yolo26a · ONNX (.onnx)")

            self.assertEqual(
                detection_live._validate_yolo_model_choice("yolo26m.pt", discovered),
                "yolo26m.pt",
            )
            for bad_choice in ("../secret.pt", "sub/yolo26m.pt", "missing.pt"):
                with self.assertRaises(ValueError):
                    detection_live._validate_yolo_model_choice(bad_choice, discovered)

        # Unified OCR presets and legacy compatibility.
        self.assertEqual(
            detection_live._parse_ocr_preset("auto"),
            ("auto", "auto", "tiny"),
        )
        self.assertEqual(
            detection_live._parse_ocr_preset("rapidocr:tiny"),
            ("rapidocr:tiny", "rapidocr", "tiny"),
        )
        self.assertEqual(
            detection_live._parse_ocr_preset("rapidocr:mobile"),
            ("rapidocr:mobile", "rapidocr", "mobile"),
        )
        self.assertEqual(
            detection_live._parse_ocr_preset("rapidocr:small"),
            ("rapidocr:small", "rapidocr", "small"),
        )
        self.assertEqual(
            detection_live._parse_ocr_preset("easyocr"),
            ("easyocr", "easyocr", "tiny"),
        )
        self.assertEqual(
            detection_live._parse_ocr_preset(ocr_engine="rapidocr", ocr_model_profile="small"),
            ("rapidocr:small", "rapidocr", "small"),
        )

    def test_detection_selectors_ui_restart_isolation_and_worker_args(self) -> None:
        import modules.detection_live as detection_live

        flask_app = chronolive_app.create_app(disabled_modules=(), state_file=None)
        client = flask_app.test_client()
        private_url = f"http://127.0.0.1:{PORT_PRIVE}"
        public_url = f"http://127.0.0.1:{PORT_PUBLIC}"

        # Public port strictly blocks the new restart route.
        self.assertEqual(
            client.post("/detection/worker/restart", json={}, base_url=public_url).status_code,
            403,
        )

        # /detection renders YOLO selector and unified OCR presets without innerHTML or https://.
        fake_models = [
            {
                "id": "yolo26s_openvino_model",
                "name": "yolo26s",
                "format": "openvino",
                "label": "yolo26s · OpenVINO",
                "short_label": "yolo26s (OpenVINO)",
            },
            {
                "id": "yolo26m.pt",
                "name": "yolo26m",
                "format": "pt",
                "label": "yolo26m · PyTorch (.pt)",
                "short_label": "yolo26m (.pt)",
            },
        ]
        with patch.object(detection_live, "_discover_yolo_models", return_value=fake_models):
            resp = client.get("/detection", base_url=private_url)
            self.assertEqual(resp.status_code, 200)
            html = resp.get_data(as_text=True)
            self.assertIn('id="yoloModelSelect"', html)
            self.assertIn('value="yolo26s_openvino_model"', html)
            self.assertIn("yolo26s · OpenVINO", html)
            self.assertIn('value="yolo26m.pt"', html)
            self.assertIn('value="rapidocr:mobile"', html)
            self.assertIn('value="rapidocr:small"', html)
            self.assertNotIn("innerHTML", html)
            self.assertNotIn("https://", html)

            # Worker start and restart forward --model, --ocr-engine, --ocr-model-profile
            # and preserve source/filter on restart.
            manager = detection_live.DetectionWorkerManager()
            spawned_cmds: list[list[str]] = []

            class FakeProc:
                def __init__(self, pid: int) -> None:
                    self.pid = pid
                    self.stdout = iter([])
                    self._terminated = False

                def poll(self) -> int | None:
                    return 0 if self._terminated else None

                def terminate(self) -> None:
                    self._terminated = True

                def wait(self, timeout: float | None = None) -> int:
                    self._terminated = True
                    return 0

            def fake_popen(cmd, **_kwargs):
                spawned_cmds.append(list(cmd))
                return FakeProc(pid=1000 + len(spawned_cmds))

            with patch.object(detection_live.subprocess, "Popen", side_effect=fake_popen):
                start_res = manager.start(
                    source_type="camera",
                    filter_mode="all_persons",
                    yolo_model="yolo26s_openvino_model",
                    ocr_preset="rapidocr:mobile",
                )
                self.assertTrue(start_res["ok"])
                self.assertIn("--model", spawned_cmds[0])
                self.assertEqual(
                    spawned_cmds[0][spawned_cmds[0].index("--model") + 1],
                    "yolo26s_openvino_model",
                )
                self.assertEqual(
                    spawned_cmds[0][spawned_cmds[0].index("--ocr-engine") + 1],
                    "rapidocr",
                )
                self.assertEqual(
                    spawned_cmds[0][spawned_cmds[0].index("--ocr-model-profile") + 1],
                    "mobile",
                )

                restart_res = manager.restart(
                    yolo_model="yolo26m.pt",
                    ocr_preset="easyocr",
                )
                self.assertTrue(restart_res["ok"])
                self.assertEqual(len(spawned_cmds), 2)
                self.assertEqual(
                    spawned_cmds[1][spawned_cmds[1].index("--filter-mode") + 1],
                    "all_persons",
                )
                self.assertEqual(
                    spawned_cmds[1][spawned_cmds[1].index("--source") + 1],
                    "camera",
                )
                self.assertEqual(
                    spawned_cmds[1][spawned_cmds[1].index("--model") + 1],
                    "yolo26m.pt",
                )
                self.assertEqual(
                    spawned_cmds[1][spawned_cmds[1].index("--ocr-engine") + 1],
                    "easyocr",
                )
                manager.stop()


if __name__ == "__main__":
    unittest.main()
