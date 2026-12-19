#-----------
# MODULE 4 - RÉSULTATS
#-----------
# Gestion de l'affichage et de l'export des résultats
# de la course.
#
# Fonctionnalités :
# - classement scratch
# - classement par catégorie
# - classement par catégorie FFC
# - classement par sexe
# - export PDF, PNG, Excel et CSV
#
# Une base SQLite correspond à UNE seule course.
#
# Routes :
# - /resultats
# - /export_resultats
#-----------

import re
from datetime import datetime
from io import BytesIO
from zipfile import ZipFile

from flask import (
    Blueprint,
    jsonify,
    render_template,
    request,
    send_file,
)

from config import CATEGORIES, CATEGORIES_FFC
from core import ModuleSpec
from database import Session
from models import Course, Coureur
from utils.temps import formater_temps

from exports.pdf import exporter_pdf
from exports.png import exporter_png
from exports.excel import exporter_excel
from exports.csv import exporter_csv


resultats_bp = Blueprint(
    "resultats",
    __name__
)


SEXES = {
    "M": "Hommes",
    "F": "Femmes",
}

ALLOWED_RANKING_TYPES = {
    "scratch",
    "categorie",
    "categorie_ffc",
    "sexe",
}


def _compute_ranking_title(type_classement: str, valeur: str | None) -> str:
    """Return the French display heading for a ranking scope."""
    if type_classement == "scratch":
        return "Classement Scratch"
    if type_classement == "categorie":
        return f"Classement {valeur}" if valeur else "Toutes les catégories (aperçu scratch)"
    if type_classement == "categorie_ffc":
        return f"Classement FFC {valeur}" if valeur else "Toutes les catégories FFC (aperçu scratch)"
    if type_classement == "sexe":
        if valeur:
            return f"Classement {SEXES.get(valeur, valeur)}"
        return "Classement par sexe"
    return "Résultats"


def _build_category_counts(session) -> tuple[dict[str, int], dict[str, int]]:
    """Count classified riders per standard and FFC category."""
    classified_rows = (
        session.query(Coureur.categorie, Coureur.categorie_ffc)
        .filter(Coureur.temps_centisecondes.isnot(None))
        .all()
    )

    category_counts = {cat: 0 for cat in CATEGORIES}
    category_ffc_counts = {cat: 0 for cat in CATEGORIES_FFC}

    for cat, cat_ffc in classified_rows:
        if cat in category_counts:
            category_counts[cat] += 1
        if cat_ffc in category_ffc_counts:
            category_ffc_counts[cat_ffc] += 1

    return category_counts, category_ffc_counts


def _serialize_ranking_rows(rows: list[dict]) -> list[dict]:
    """Convert ranking rows into JSON-serializable dictionaries with formatted times."""
    serialized = []
    for row in rows:
        gap = row["ecart_centisecondes"]
        serialized.append({
            "position": row["position"],
            "dossard": row["dossard"],
            "nom": row["nom"],
            "prenom": row["prenom"],
            "club": row["club"] or "",
            "categorie": row["categorie"],
            "categorie_ffc": row["categorie_ffc"],
            "sexe": row["sexe"],
            "temps_centisecondes": row["temps_centisecondes"],
            "ecart_centisecondes": gap,
            "temps": formater_temps(row["temps_centisecondes"]),
            "ecart": "—" if gap == 0 else f"+{formater_temps(gap)}",
        })
    return serialized


def construire_resultat(
    session,
    type_classement="scratch",
    valeur=None
):
    # Construit le classement demandé.

    coureurs = (
        session.query(Coureur)
        .filter(
            Coureur.temps_centisecondes.isnot(None)
        )
    )

    # Application du filtre sélectionné.
    if type_classement == "categorie" and valeur:
        coureurs = coureurs.filter(
            Coureur.categorie == valeur
        )

    elif type_classement == "categorie_ffc" and valeur:
        coureurs = coureurs.filter(
            Coureur.categorie_ffc == valeur
        )

    elif type_classement == "sexe" and valeur:
        coureurs = coureurs.filter(
            Coureur.sexe == valeur
        )

    # Classement du plus rapide au plus lent.
    coureurs = (
        coureurs
        .order_by(
            Coureur.temps_centisecondes.asc()
        )
        .all()
    )

    if not coureurs:
        return []

    # Le premier coureur sert de référence pour les écarts.
    meilleur_temps = (
        coureurs[0].temps_centisecondes
    )

    resultats = []

    for position, coureur in enumerate(
        coureurs,
        start=1
    ):
        resultats.append({
            "position": position,
            "dossard": coureur.dossard,
            "nom": coureur.nom,
            "prenom": coureur.prenom,
            "club": coureur.club,
            "categorie": coureur.categorie,
            "categorie_ffc": (
                coureur.categorie_ffc or "-"
            ),
            "sexe": coureur.sexe,
            "heure_depart": coureur.heure_depart,
            "heure_arrivee": coureur.heure_arrivee,
            "temps_centisecondes": (
                coureur.temps_centisecondes
            ),
            "ecart_centisecondes": (
                coureur.temps_centisecondes
                - meilleur_temps
            ),
        })

    return resultats


@resultats_bp.route("/resultats")
def page_resultats():
    """Render the results consultation and export studio page."""

    type_classement = request.args.get(
        "type",
        "scratch"
    )
    if type_classement not in ALLOWED_RANKING_TYPES:
        type_classement = "scratch"

    valeur = request.args.get("valeur") or ""
    if type_classement == "sexe" and not valeur:
        valeur = "M"

    session = Session()

    try:
        course = (
            session.query(Course)
            .first()
        )

        resultats_data = construire_resultat(
            session,
            type_classement,
            valeur or None,
        )

        titre = _compute_ranking_title(type_classement, valeur or None)
        category_counts, category_ffc_counts = _build_category_counts(session)

        return render_template(
            "resultats.html",
            resultats=resultats_data,
            titre=titre,
            categories=CATEGORIES,
            categories_ffc=CATEGORIES_FFC,
            category_counts=category_counts,
            category_ffc_counts=category_ffc_counts,
            course_nom=course.nom,
            course_lieu=course.lieu,
            course_date=course.date,
            course_type=course.type_course,
            type_classement=type_classement,
            valeur=valeur,
            formater_temps=formater_temps,
            updated_at=datetime.now().strftime("%H:%M:%S"),
        )

    finally:
        session.close()


@resultats_bp.route("/resultats/data")
def resultats_data():
    """Return live ranking JSON payload for silent auto-refresh."""

    type_classement = request.args.get("type", "scratch")
    if type_classement not in ALLOWED_RANKING_TYPES:
        return jsonify({"error": "Type de classement invalide."}), 400

    valeur = request.args.get("valeur") or ""
    if type_classement == "sexe" and not valeur:
        valeur = "M"

    session = Session()

    try:
        course = session.query(Course).first()
        if course is None:
            return jsonify({"error": "Aucune course chargée."}), 404

        rows = construire_resultat(
            session,
            type_classement,
            valeur or None,
        )
        serialized = _serialize_ranking_rows(rows)
        category_counts, category_ffc_counts = _build_category_counts(session)
        titre = _compute_ranking_title(type_classement, valeur or None)

        return jsonify({
            "type_classement": type_classement,
            "valeur": valeur,
            "titre": titre,
            "resultats": serialized,
            "total": len(serialized),
            "category_counts": category_counts,
            "category_ffc_counts": category_ffc_counts,
            "updated_at": datetime.now().strftime("%H:%M:%S"),
        })
    finally:
        session.close()


@resultats_bp.route("/export_resultats")
def export_resultats():
    # Génère et télécharge les résultats dans le format demandé.

    type_classement = request.args.get(
        "type",
        "scratch"
    )

    valeur = request.args.get(
        "valeur"
    )

    format_export = request.args.get(
        "format",
        "pdf"
    )

    formats_autorises = {
        "pdf",
        "png",
        "excel",
        "csv",
    }

    types_autorises = {
        "scratch",
        "categorie",
        "categorie_ffc",
        "sexe",
    }

    if format_export not in formats_autorises:
        return "Format d'export invalide.", 400

    if type_classement not in types_autorises:
        return "Type de classement invalide.", 400

    session = Session()

    try:
        course = (
            session.query(Course)
            .first()
        )

        # Cas particulier :
        # export de toutes les catégories dans un ZIP.
        if (
            type_classement in {
                "categorie",
                "categorie_ffc",
            }
            and not valeur
        ):
            categories_export = (
                CATEGORIES
                if type_classement == "categorie"
                else CATEGORIES_FFC
            )

            zip_buffer = BytesIO()

            with ZipFile(
                zip_buffer,
                "w"
            ) as zip_file:

                for categorie in categories_export:

                    resultats_data = construire_resultat(
                        session,
                        type_classement,
                        categorie
                    )

                    # Ignore les catégories sans coureur classé.
                    if not resultats_data:
                        continue

                    titre = (
                        f"Classement {categorie}"
                        if type_classement == "categorie"
                        else f"Classement FFC {categorie}"
                    )

                    categorie_export = categorie

                    fichier = generer_export(
                        format_export,
                        resultats_data,
                        course,
                        titre,
                        categorie_export,
                    )

                    nom_categorie = re.sub(
                        r'[\\/*?:"<>|]',
                        "_",
                        categorie
                    )

                    extension = {
                        "pdf": "pdf",
                        "png": "png",
                        "excel": "xlsx",
                        "csv": "csv",
                    }[format_export]

                    nom_fichier = (
                        f"{nom_categorie}.{extension}"
                    )

                    zip_file.writestr(
                        nom_fichier,
                        fichier
                    )

            zip_buffer.seek(0)

            nom_zip = (
                "resultats_categories.zip"
                if type_classement == "categorie"
                else "resultats_categories_ffc.zip"
            )

            return send_file(
                zip_buffer,
                mimetype="application/zip",
                as_attachment=True,
                download_name=nom_zip,
            )

        # Construction du classement demandé.
        resultats_data = construire_resultat(
            session,
            type_classement,
            valeur
        )

        if type_classement == "scratch":
            titre = "Classement Scratch"

        elif type_classement == "categorie":
            titre = f"Classement {valeur}"
            categorie_export = valeur

        elif type_classement == "categorie_ffc":
            titre = f"Classement FFC {valeur}"
            categorie_export = valeur

        elif type_classement == "sexe":
            titre = (
                SEXES.get(valeur, valeur)
                if valeur
                else "Classement par sexe"
            )

        fichier = generer_export(
            format_export,
            resultats_data,
            course,
            titre,
            locals().get("categorie_export"),
        )

        extensions = {
            "pdf": "pdf",
            "png": "png",
            "excel": "xlsx",
            "csv": "csv",
        }

        mimetypes = {
            "pdf": "application/pdf",
            "png": "image/png",
            "excel": (
                "application/vnd.openxmlformats-officedocument."
                "spreadsheetml.sheet"
            ),
            "csv": "text/csv",
        }

        extension = extensions[format_export]

        nom_fichier = (
            f"resultats_{type_classement}"
        )

        if valeur:
            nom_valeur = re.sub(
                r'[\\/*?:"<>|]',
                "_",
                valeur
            )

            nom_fichier += f"_{nom_valeur}"

        nom_fichier += f".{extension}"

        return send_file(
            BytesIO(fichier),
            mimetype=mimetypes[format_export],
            as_attachment=True,
            download_name=nom_fichier,
        )

    finally:
        session.close()


def generer_export(
    format_export,
    resultats_data,
    course,
    titre,
    categorie_export=None,
):
    # Sélectionne le générateur correspondant au format demandé.

    if format_export == "pdf":
        return exporter_pdf(
            resultats_data,
            titre,
            course,
        )

    if format_export == "png":
        return exporter_png(
            resultats_data,
            titre,
            course,
            categorie_export,
        )

    if format_export == "excel":
        return exporter_excel(
            resultats_data,
            titre,
            categorie_export,
        )

    if format_export == "csv":
        return exporter_csv(
            resultats_data,
            categorie_export,
        )

    raise ValueError(
        "Format d'export inconnu."
    )


MODULE_SPEC = ModuleSpec(
    name="resultats",
    blueprint=resultats_bp,
    required=True,
    nav_label="Résultats / exports",
    nav_endpoint="resultats.page_resultats",
    nav_order=40,
    display_name="Résultats / Exports",
    description="Consultation des classements finaux (scratch, catégories, sexe) et exports PDF, PNG, Excel et CSV.",
    icon="trophy",
)