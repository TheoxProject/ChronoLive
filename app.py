# ------------------------------------------------------------
# APPLICATION CHRONOLIVE
# ------------------------------------------------------------
# Point d'entrée principal de ChronoLive.
#
# Gestion :
# - création de l'application Flask
# - enregistrement des modules
# - protection des routes publiques et privées
# - gestion des courses
# - sélection d'une base au démarrage
# - lancement des serveurs
#
# Une seule course est utilisée par lancement du logiciel.
# Pour changer de course, ChronoLive doit être fermé puis relancé.
# ------------------------------------------------------------

import logging
import threading
import time

from datetime import datetime
from datetime import time as datetime_time

from flask import (
    Flask,
    redirect,
    render_template,
    request,
    url_for,
)

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from werkzeug.serving import make_server

from collections.abc import Iterable
from pathlib import Path

from config import (
    DISABLED_MODULES,
    MODULES_STATE_FILE,
    PORT_PRIVE,
    PORT_PUBLIC,
    URL_CLASSEMENT_PUBLIC,
    TYPES_COURSE,
    TYPE_GRIMPEE,
    TYPE_CRITERIUM,
)

from core import EventBus, ModuleRegistry, bind_app_core

from database import (
    Session,
    base_est_initialisee,
    construire_url_sqlite,
    creer_base_course,
    initialiser_base,
    lister_courses,
    partition_home_races,
)

from models import Course, Coureur


# ------------------------------------------------------------
# FILTRE TERMINAL DASHBOARD
# ------------------------------------------------------------
# Masque les requêtes réussies de /dashboard/data
# mais conserve les erreurs pour le débogage.
# ------------------------------------------------------------

class FiltreDashboard(logging.Filter):

    def filter(
        self,
        record
    ):

        message = record.getMessage()
        if (
            "/dashboard/data" in message
            or "/detection/data" in message
            or "/detection/events" in message
        ):

            try:

                status_code = int(
                    record.args[1]
                )

                if status_code < 400:
                    return False

            except (
                IndexError,
                TypeError,
                ValueError
            ):
                pass

        return True


werkzeug_logger = logging.getLogger("werkzeug")
if not any(isinstance(f, FiltreDashboard) for f in werkzeug_logger.filters):
    werkzeug_logger.addFilter(FiltreDashboard())


# ------------------------------------------------------------
# ROUTES DE GESTION DES COURSES
# ------------------------------------------------------------

ENDPOINTS_GESTION_COURSES = {
    "accueil",
    "charger_course",
    "nouvelle_course",
    "creer_course",
    "modifier_course",
    "enregistrer_modification_course",
}

ENDPOINTS_ACCES_TOUJOURS_PRIVE = {
    "controle.controle",
    "controle.controle_data",
    "controle.toggle_module",
}

_UNSET = object()


# ------------------------------------------------------------
# OUTIL : RECHERCHE D'UNE COURSE
# ------------------------------------------------------------

def trouver_course(
    nom_fichier
):
    """
    Recherche une course à partir du nom de son fichier DB.
    """

    for course in lister_courses():

        if course["fichier"].name == nom_fichier:

            return course

    return None


def _get_request_port() -> int:
    """Safely extract the local server port serving the active request."""
    try:
        return int(request.environ.get("SERVER_PORT", 0))
    except (TypeError, ValueError):
        return 0


def _is_stream_endpoint(endpoint: str | None) -> bool:
    """Return True if the request targets an SSE streaming endpoint."""
    return bool(endpoint and endpoint.endswith("_stream")) or request.path.endswith("/stream")


def _render_disabled_module_page(
    *,
    title: str,
    message: str,
    badge_label: str,
    module_name: str | None,
    is_public: bool,
    status_code: int = 503,
):
    """Render the dedicated ChronoLive unavailable-module HTML page."""
    headers = {"Retry-After": "10"} if is_public else {}
    controle_url = None if is_public else url_for("controle.controle")
    back_url = None
    back_label = None
    if not is_public:
        if base_est_initialisee():
            back_url = url_for("dashboard.dashboard")
            back_label = "Retour au Dashboard"
        else:
            back_url = url_for("accueil")
            back_label = "Retour aux courses"

    html = render_template(
        "module_desactive.html",
        title=title,
        message=message,
        badge_label=badge_label,
        module_name=module_name,
        is_public=is_public,
        auto_refresh_seconds=10 if is_public else None,
        controle_url=controle_url,
        back_url=back_url,
        back_label=back_label,
    )
    return html, status_code, headers


# ------------------------------------------------------------
# FACTORY APPLICATION FLASK
# ------------------------------------------------------------

def create_app(
    disabled_modules: Iterable[str] | None = None,
    extra_optional_paths: Iterable[str] = (),
    state_file: Path | None | object = _UNSET,
) -> Flask:
    """Create and configure a ChronoLive Flask application instance."""

    flask_app = Flask(__name__)
    event_bus = EventBus()
    resolved_state_file = (
        MODULES_STATE_FILE if state_file is _UNSET else state_file
    )
    registry = ModuleRegistry(
        event_bus,
        state_file=resolved_state_file,  # type: ignore[arg-type]
    )
    bind_app_core(flask_app, registry, event_bus)

    resolved_disabled = (
        DISABLED_MODULES if disabled_modules is None else disabled_modules
    )
    registry.load_all(
        flask_app,
        disabled_modules=resolved_disabled,
        extra_optional_paths=extra_optional_paths,
    )

    @flask_app.context_processor
    def inject_module_context():
        """Expose active module navigation and capabilities to Jinja templates."""
        return {
            "nav_modules": registry.get_nav_items(),
            "dashboard_nav_modules": registry.get_dashboard_nav_items(),
            "module_enabled": registry.is_enabled,
            "has_capability": registry.has_capability,
            "module_summary": registry.get_summary(),
        }

    @flask_app.before_request
    def proteger_routes():

        endpoint = request.endpoint

        # Read-only static assets (shared stylesheets, etc.) stay accessible
        # before race selection and on the public port.
        if endpoint == "static":
            return

        # ----------------------------------------------------
        # ROUTES PUBLIQUES (dynamiques selon modules actifs)
        # ----------------------------------------------------

        if endpoint in registry.get_public_endpoints():

            if not base_est_initialisee():

                if _is_stream_endpoint(endpoint):
                    return (
                        "Aucune course n'est actuellement chargée.",
                        503,
                        {"Retry-After": "10"},
                    )

                return _render_disabled_module_page(
                    title="Aucune course en cours",
                    message=(
                        "Aucune course n'est actuellement chargée par "
                        "l'organisation. Le classement apparaîtra automatiquement "
                        "dès le lancement de l'épreuve."
                    ),
                    badge_label="En attente de course",
                    module_name="Classement Live",
                    is_public=True,
                )

            return

        # ----------------------------------------------------
        # PORT UTILISÉ & MODULES OPTIONNELS EN VEILLE
        # ----------------------------------------------------

        port = _get_request_port()
        disabled_spec = registry.get_disabled_module_for_endpoint(endpoint)

        if disabled_spec is not None:

            mod_display = disabled_spec.display_name or disabled_spec.name

            if registry.is_registered_public_endpoint(endpoint):

                if _is_stream_endpoint(endpoint):
                    return (
                        "Service momentanément indisponible.",
                        503,
                        {"Retry-After": "10"},
                    )

                if port != PORT_PRIVE:
                    return _render_disabled_module_page(
                        title="Classement en direct momentanément indisponible",
                        message=(
                            "La diffusion en direct est actuellement désactivée "
                            "par l'organisation. La page s'actualisera "
                            "automatiquement dès sa réactivation."
                        ),
                        badge_label="Diffusion en pause",
                        module_name=mod_display,
                        is_public=True,
                    )

            if port != PORT_PRIVE:
                return (
                    "Accès interdit.<br><br>"
                    "Cette page est réservée au PC de course.",
                    403,
                )

            return _render_disabled_module_page(
                title=f"{mod_display} est désactivé",
                message=(
                    "Ce module optionnel est actuellement en veille. Vous "
                    "pouvez le réactiver à chaud sans redémarrer ChronoLive "
                    "depuis le Gestionnaire de modules."
                ),
                badge_label="Module en veille",
                module_name=mod_display,
                is_public=False,
            )

        # ----------------------------------------------------
        # TOUT LE RESTE EST PRIVÉ
        # ----------------------------------------------------

        if port != PORT_PRIVE:

            return (
                "Accès interdit.<br><br>"
                "Cette page est réservée au PC de course.",
                403,
            )

        # ----------------------------------------------------
        # ROUTES TOUJOURS ACCESSIBLES SUR PORT PRIVÉ
        # ----------------------------------------------------

        if (
            endpoint in ENDPOINTS_ACCES_TOUJOURS_PRIVE
            or registry.is_endpoint_allowed_without_race(endpoint)
        ):

            return

        # ----------------------------------------------------
        # UNE DB EST DÉJÀ CHARGÉE
        # ----------------------------------------------------

        if base_est_initialisee():

            if endpoint in ENDPOINTS_GESTION_COURSES:

                return redirect(
                    url_for(
                        "dashboard.dashboard"
                    )
                )

            return

        # ----------------------------------------------------
        # AUCUNE DB N'EST CHARGÉE
        # ----------------------------------------------------

        if endpoint not in ENDPOINTS_GESTION_COURSES:

            return redirect(
                url_for(
                    "accueil"
                )
            )

    # --------------------------------------------------------
    # PAGE D'ACCUEIL
    # --------------------------------------------------------

    @flask_app.route("/")
    def accueil():

        if base_est_initialisee():

            return redirect(
                url_for(
                    "dashboard.dashboard"
                )
            )

        courses = lister_courses()
        partition = partition_home_races(courses)

        return render_template(
            "courses.html",
            courses=courses,
            types_course=TYPES_COURSE,
            **partition,
        )

    # --------------------------------------------------------
    # CHARGER UNE COURSE
    # --------------------------------------------------------

    @flask_app.route(
        "/charger_course/<path:nom_fichier>"
    )
    def charger_course(
        nom_fichier
    ):

        if base_est_initialisee():

            return redirect(
                url_for(
                    "dashboard.dashboard"
                )
            )

        course = trouver_course(
            nom_fichier
        )

        if course is None:

            return (
                "Course introuvable.",
                404,
            )

        initialiser_base(
            course["fichier"]
        )

        return redirect(
            url_for(
                "dashboard.dashboard"
            )
        )

    # --------------------------------------------------------
    # NOUVELLE COURSE - FORMULAIRE
    # --------------------------------------------------------

    @flask_app.route(
        "/nouvelle_course"
    )
    def nouvelle_course():

        if base_est_initialisee():

            return redirect(
                url_for(
                    "dashboard.dashboard"
                )
            )

        return render_template(
            "nouvelle_course.html",
            types_course=TYPES_COURSE,
        )

    # --------------------------------------------------------
    # NOUVELLE COURSE - CREATION
    # --------------------------------------------------------

    @flask_app.route(
        "/nouvelle_course",
        methods=["POST"]
    )
    def creer_course():

        if base_est_initialisee():

            return redirect(
                url_for(
                    "dashboard.dashboard"
                )
            )

        nom = request.form.get(
            "nom",
            ""
        ).strip()

        lieu = request.form.get(
            "lieu",
            ""
        ).strip()

        date_str = request.form.get(
            "date",
            ""
        ).strip()

        type_course = request.form.get(
            "type_course",
            ""
        ).strip()

        heure_depart_str = request.form.get(
            "heure_depart",
            ""
        ).strip()

        # ----------------------------------------------------
        # VALIDATION
        # ----------------------------------------------------

        if not nom:

            return (
                "Le nom de la course est obligatoire.",
                400,
            )

        if not date_str:

            return (
                "La date de la course est obligatoire.",
                400,
            )

        if type_course not in TYPES_COURSE:

            return (
                "Type de course invalide.",
                400,
            )

        try:

            date_course = datetime.strptime(
                date_str,
                "%Y-%m-%d"
            ).date()

        except ValueError:

            return (
                "Date invalide.",
                400,
            )

        heure_depart = None

        if heure_depart_str:

            try:

                heure_depart = datetime.strptime(
                    heure_depart_str,
                    "%H:%M"
                ).time()

            except ValueError:

                return (
                    "Heure de départ invalide.",
                    400,
                )

        # ----------------------------------------------------
        # CREATION DE LA DB
        # ----------------------------------------------------

        chemin = creer_base_course(
            nom=nom,
            date_course=date_course,
            lieu=lieu,
            type_course=type_course,
            heure_depart=heure_depart,
        )

        # ----------------------------------------------------
        # LA NOUVELLE COURSE EST DIRECTEMENT CHARGEE
        # ----------------------------------------------------

        initialiser_base(
            chemin
        )

        return redirect(
            url_for(
                "dashboard.dashboard"
            )
        )

    # --------------------------------------------------------
    # MODIFIER UNE COURSE
    # --------------------------------------------------------
    # Le type de course n'est volontairement PAS modifiable.
    # Il est défini lors de la création et reste inchangé.
    # --------------------------------------------------------

    @flask_app.route(
        "/modifier_course/<path:nom_fichier>"
    )
    def modifier_course(
        nom_fichier
    ):

        if base_est_initialisee():

            return redirect(
                url_for(
                    "dashboard.dashboard"
                )
            )

        course = trouver_course(
            nom_fichier
        )

        if course is None:

            return (
                "Course introuvable.",
                404,
            )

        return render_template(
            "modifier_course.html",
            course=course,
        )

    # --------------------------------------------------------
    # ENREGISTRER LA MODIFICATION
    # --------------------------------------------------------

    @flask_app.route(
        "/modifier_course/<path:nom_fichier>",
        methods=["POST"]
    )
    def enregistrer_modification_course(
        nom_fichier
    ):

        if base_est_initialisee():

            return redirect(
                url_for(
                    "dashboard.dashboard"
                )
            )

        course_info = trouver_course(
            nom_fichier
        )

        if course_info is None:

            return (
                "Course introuvable.",
                404,
            )

        chemin = course_info["fichier"]

        nom = request.form.get(
            "nom",
            ""
        ).strip()

        lieu = request.form.get(
            "lieu",
            ""
        ).strip()

        date_str = request.form.get(
            "date",
            ""
        ).strip()

        heure_depart_str = request.form.get(
            "heure_depart",
            ""
        ).strip()

        # ----------------------------------------------------
        # VALIDATION
        # ----------------------------------------------------

        if not nom:

            return (
                "Le nom de la course est obligatoire.",
                400,
            )

        if not date_str:

            return (
                "La date de la course est obligatoire.",
                400,
            )

        try:

            date_course = datetime.strptime(
                date_str,
                "%Y-%m-%d"
            ).date()

        except ValueError:

            return (
                "Date invalide.",
                400,
            )

        heure_depart = None

        if heure_depart_str:

            try:

                heure_depart = datetime.strptime(
                    heure_depart_str,
                    "%H:%M"
                ).time()

            except ValueError:

                return (
                    "Heure de départ invalide.",
                    400,
                )

        # ----------------------------------------------------
        # OUVERTURE TEMPORAIRE DE LA DB
        # ----------------------------------------------------

        temp_engine = create_engine(
            construire_url_sqlite(
                chemin
            ),
            connect_args={
                "check_same_thread": False
            }
        )

        TempSession = sessionmaker(
            bind=temp_engine
        )

        session = TempSession()

        try:

            course = (
                session.query(
                    Course
                )
                .first()
            )

            if course is None:

                return (
                    "Course invalide.",
                    400,
                )

            # ------------------------------------------------
            # ANCIENNE HEURE DE DEPART
            # ------------------------------------------------

            ancienne_heure_depart = (
                course.heure_depart
            )

            # ------------------------------------------------
            # MODIFICATION DES INFORMATIONS
            # ------------------------------------------------

            course.nom = nom
            course.date = date_course
            course.lieu = lieu
            course.heure_depart = heure_depart

            # ------------------------------------------------
            # DEPART COMMUN
            # ------------------------------------------------

            if (
                course.type_course
                in {
                    TYPE_GRIMPEE,
                    TYPE_CRITERIUM,
                }

                and ancienne_heure_depart is not None

                and heure_depart is not None

                and ancienne_heure_depart
                != heure_depart
            ):

                decalage_secondes = (
                    calculer_decalage_secondes(
                        ancienne_heure_depart,
                        heure_depart,
                    )
                )

                coureurs = (
                    session.query(
                        Coureur
                    )
                    .all()
                )

                for coureur in coureurs:

                    if coureur.heure_depart is None:
                        continue

                    coureur.heure_depart = (
                        appliquer_decalage_depart(
                            coureur.heure_depart,
                            decalage_secondes,
                        )
                    )

            session.commit()

        except Exception:

            session.rollback()
            raise

        finally:

            session.close()
            temp_engine.dispose()

        return redirect(
            url_for(
                "accueil"
            )
        )

    return flask_app


# ------------------------------------------------------------
# CALCUL DU DECALAGE D'UNE HEURE
# ------------------------------------------------------------

def calculer_decalage_secondes(
    ancienne_heure,
    nouvelle_heure
):
    """
    Retourne le décalage en secondes entre deux heures.
    """

    ancienne_secondes = (
        ancienne_heure.hour * 3600
        + ancienne_heure.minute * 60
        + ancienne_heure.second
        + ancienne_heure.microsecond / 1_000_000
    )

    nouvelle_secondes = (
        nouvelle_heure.hour * 3600
        + nouvelle_heure.minute * 60
        + nouvelle_heure.second
        + nouvelle_heure.microsecond / 1_000_000
    )

    return nouvelle_secondes - ancienne_secondes


def appliquer_decalage_depart(
    heure_depart,
    decalage_secondes
):
    """
    Applique un décalage à une heure.
    """

    secondes = (
        heure_depart.hour * 3600
        + heure_depart.minute * 60
        + heure_depart.second
        + heure_depart.microsecond / 1_000_000
    )

    secondes = (
        secondes + decalage_secondes
    ) % 86400

    heures = int(
        secondes // 3600
    )

    secondes_restantes = (
        secondes % 3600
    )

    minutes = int(
        secondes_restantes // 60
    )

    secondes_restantes %= 60

    secondes_entieres = int(
        secondes_restantes
    )

    microsecondes = int(
        round(
            (
                secondes_restantes
                - secondes_entieres
            ) * 1_000_000
        )
    )

    if microsecondes >= 1_000_000:

        secondes_entieres += 1
        microsecondes -= 1_000_000

    if secondes_entieres >= 60:

        minutes += 1
        secondes_entieres -= 60

    if minutes >= 60:

        heures += 1
        minutes -= 60

    heures %= 24

    return datetime_time(
        heures,
        minutes,
        secondes_entieres,
        microsecondes,
    )


# ------------------------------------------------------------
# APPLICATION GLOBALE
# ------------------------------------------------------------

app = create_app()
ENDPOINTS_PUBLICS = app.extensions["chronolive_registry"].get_public_endpoints()


# ------------------------------------------------------------
# SERVEUR
# ------------------------------------------------------------

def lancer_serveur(
    host,
    port
):

    serveur = make_server(
        host,
        port,
        app,
        threaded=True,
    )

    serveur.serve_forever()


# ------------------------------------------------------------
# DEMARRAGE
# ------------------------------------------------------------

if __name__ == "__main__":

    registry = app.extensions["chronolive_registry"]
    summary = registry.get_summary()
    has_public_listener = registry.has_any_registered_public_endpoints()
    public_enabled = bool(registry.get_public_endpoints())

    serveur_prive = threading.Thread(
        target=lancer_serveur,
        args=(
            "127.0.0.1",
            PORT_PRIVE,
        ),
        daemon=True,
    )
    serveur_prive.start()

    if has_public_listener:
        serveur_public = threading.Thread(
            target=lancer_serveur,
            args=(
                "0.0.0.0",
                PORT_PUBLIC,
            ),
            daemon=True,
        )
        serveur_public.start()

    print(
        "============================================================"
    )

    print(
        "                    CHRONOLIVE DÉMARRÉ"
    )

    print(
        "============================================================"
    )

    print()

    print(
        "  GESTION DES COURSES"
    )

    print(
        f"      http://127.0.0.1:{PORT_PRIVE}/"
    )

    print()

    print(
        "  MODULES CHARGÉS"
    )
    print(
        f"      Cœur       : {', '.join(summary['core']) or 'aucun'}"
    )
    print(
        f"      Optionnels : {', '.join(summary['optional']) or 'aucun'}"
    )
    if summary.get("standby"):
        print(
            f"      En veille  : {', '.join(summary['standby'])}"
        )
    if summary["disabled"]:
        print(
            f"      Désactivés : {', '.join(summary['disabled'])}"
        )
    if summary["failed"]:
        print(
            f"      En erreur  : {', '.join(summary['failed'].keys())}"
        )

    print()

    print(
        "  Choisissez ou créez une course."
    )

    print(
        "  Une seule course peut être utilisée par lancement."
    )

    print(
        "  Pour changer de course : fermer puis relancer ChronoLive."
    )

    print()

    print(
        "------------------------------------------------------------"
    )

    if public_enabled:

        print(
            "  CLASSEMENT LIVE PUBLIC"
        )

        print()

        print(
            f"      {URL_CLASSEMENT_PUBLIC}"
        )

        print()

        print(
            f"  Commande Tailscale : tailscale funnel {PORT_PUBLIC}"
        )

        print()

        print(
            "  Les serveurs privé et public sont actifs."
        )

    else:

        print(
            "  CLASSEMENT LIVE PUBLIC DÉSACTIVÉ"
        )

        print(
            "  Aucun module public chargé : seul le serveur privé est actif."
        )

    print(
        "============================================================"
    )

    print()

    try:

        while True:

            time.sleep(
                1
            )

    except KeyboardInterrupt:

        print(
            "\nArrêt de ChronoLive."
        )


