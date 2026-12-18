"""Unit and integration tests for ChronoLive core and optional module architecture."""

from __future__ import annotations

import logging
import re
import sys
import tempfile
import types
import unittest
from datetime import date, time
from pathlib import Path

from flask import Blueprint

import app as chronolive_app
import database
from config import PORT_PRIVE, PORT_PUBLIC, STATUT_PRET, TYPE_CLM
from core import ModuleSpec
from models import Base, Coureur, Course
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
        flask_app = chronolive_app.create_app(disabled_modules=())
        registry = flask_app.extensions["chronolive_registry"]

        self.assertEqual(
            sorted(flask_app.blueprints.keys()),
            [
                "chronometrage",
                "classement_live",
                "dashboard",
                "debug_database",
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
            ["chronometrage", "dashboard", "inscription", "resultats"],
        )
        self.assertEqual(
            summary["optional"],
            ["classement_live", "debug_database"],
        )
        self.assertEqual(summary["disabled"], [])
        self.assertEqual(summary["failed"], {})

    def test_disable_classement_live_keeps_core_working(self) -> None:
        self._init_temp_race_db(with_ready_rider=True)
        flask_app = chronolive_app.create_app(disabled_modules={"classement_live"})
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
        self.assertIn("Résultats / exports", nav_html)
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
                    "inscription",
                    "dashboard",
                    "resultats",
                }
            )

        registry = flask_app.extensions["chronolive_registry"]
        for core_name in ("chronometrage", "inscription", "dashboard", "resultats"):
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
        app_with_live = chronolive_app.create_app(disabled_modules=())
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
            disabled_modules={"classement_live"}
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


if __name__ == "__main__":
    unittest.main()
