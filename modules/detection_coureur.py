# ------------------------------------------------------------
# MODULE - DETECTION COUREUR
# ------------------------------------------------------------
# Acquisition vidéo + détection des coureurs.
#
# Étape actuelle :
# - réception des images du téléphone
# - détection des personnes et vélos avec YOLO
# - tracking
# - association personne / vélo
# - lecture des dossards
# - accumulation des lectures OCR
# - stabilisation des numéros de dossard
# - visualisation des détections
# - mesure des temps de traitement
#
# Étapes futures :
# - détection spécialisée du dossard
# - lecture améliorée du numéro
# - détection de la ligne d'arrivée
# - génération du timestamp de passage
# - envoi de l'arrivée à ChronoLive
#
# Routes :
# - /detection_coureur/camera
# - /detection_coureur/frame
# - /detection_coureur/monitor
# - /detection_coureur/flux
# - /detection_coureur/status
# ------------------------------------------------------------


import threading
import time

from collections import deque

import cv2
import easyocr
import numpy as np

from flask import (
    Blueprint,
    Response,
    jsonify,
    render_template,
    request,
)

from ultralytics import YOLO

from ultralytics.trackers.track import (
    register_tracker,
)

from config import (
    YOLO_DETECTION_IMGSZ,
    YOLO_DETECTION_CONF,
)


detection_coureur_bp = Blueprint(
    "detection_coureur",
    __name__
)


# ------------------------------------------------------------
# MODELE YOLO
# ------------------------------------------------------------

modele = YOLO(
    "yolo26s_openvino_model/"
)


# ------------------------------------------------------------
# LECTEUR OCR
# ------------------------------------------------------------
#
# EasyOCR tourne ici sur CPU.
#
# Il est initialisé une seule fois au démarrage.
# ------------------------------------------------------------

lecteur_ocr = easyocr.Reader(
    ["en"],
    gpu=False,
    verbose=False
)


# ------------------------------------------------------------
# CLASSES COCO UTILISEES
# ------------------------------------------------------------
#
# 0 = person
# 1 = bicycle
# ------------------------------------------------------------

CLASSE_PERSONNE = 0

CLASSE_VELO = 1


# ------------------------------------------------------------
# ETAT DU FLUX
# ------------------------------------------------------------

derniere_image = None

numero_image = 0

derniere_reception = None

nombre_cyclistes = 0


# ------------------------------------------------------------
# TEMPS DE TRAITEMENT
# ------------------------------------------------------------

temps_reception_ms = 0.0

temps_decodage_ms = 0.0

temps_pretraitement_ms = 0.0

temps_yolo_ms = 0.0

temps_posttraitement_ms = 0.0

temps_tracking_ms = 0.0

temps_yolo_tracking_ms = 0.0

temps_extraction_ms = 0.0

temps_association_ms = 0.0

temps_ocr_ms = 0.0

temps_annotation_ms = 0.0

temps_encodage_ms = 0.0

temps_total_ms = 0.0


# ------------------------------------------------------------
# FPS
# ------------------------------------------------------------

fps_entree = 0.0

fps_traitement = 0.0

dernier_timestamp_frame = None

historique_total_ms = deque(
    maxlen=30
)


# ------------------------------------------------------------
# RESOLUTION
# ------------------------------------------------------------

resolution_largeur = 0

resolution_hauteur = 0


# ------------------------------------------------------------
# OCR
# ------------------------------------------------------------

OCR_INTERVAL_FRAMES = 5

OCR_CONFIANCE_MIN = 0.35

OCR_CONFIANCE_STABLE = 0.50

OCR_VOTES_STABLES = 3

OCR_HISTORIQUE_MAX = 15

OCR_LONGUEUR_MAX = 4


numero_frame_detection = 0

historique_dossards = {}

dernieres_lectures_dossard = {}

dossards_stabilises = {}

derniere_lecture_ocr = {}

nombre_dossards_lus = 0

nombre_dossards_stables = 0


# ------------------------------------------------------------
# SYNCHRONISATION
# ------------------------------------------------------------

stats_lock = threading.Lock()

condition_image = threading.Condition()

lock_inference = threading.Lock()


# ------------------------------------------------------------
# OUTILS GEOMETRIQUES
# ------------------------------------------------------------

def calculer_iou(
    boite_a,
    boite_b
):
    """
    Calcule l'IoU entre deux bounding boxes.

    Format :
        [x1, y1, x2, y2]
    """

    ax1, ay1, ax2, ay2 = (
        boite_a
    )

    bx1, by1, bx2, by2 = (
        boite_b
    )


    intersection_x1 = max(
        ax1,
        bx1
    )

    intersection_y1 = max(
        ay1,
        by1
    )

    intersection_x2 = min(
        ax2,
        bx2
    )

    intersection_y2 = min(
        ay2,
        by2
    )


    largeur = max(
        0,
        intersection_x2
        - intersection_x1
    )

    hauteur = max(
        0,
        intersection_y2
        - intersection_y1
    )


    aire_intersection = (
        largeur
        * hauteur
    )


    aire_a = (
        max(
            0,
            ax2 - ax1
        )
        *
        max(
            0,
            ay2 - ay1
        )
    )


    aire_b = (
        max(
            0,
            bx2 - bx1
        )
        *
        max(
            0,
            by2 - by1
        )
    )


    union = (
        aire_a
        + aire_b
        - aire_intersection
    )


    if union <= 0:

        return 0.0


    return (
        aire_intersection
        / union
    )


def associer_personnes_velos(
    personnes,
    velos
):
    """
    Associe approximativement chaque personne
    à un vélo.

    Cette logique est volontairement simple
    pour le premier prototype.
    """

    associations = []

    velos_utilises = set()


    for personne_index, personne in enumerate(
        personnes
    ):

        boite_personne = (
            personne["bbox"]
        )


        px1, py1, px2, py2 = (
            boite_personne
        )


        largeur_personne = (
            px2 - px1
        )

        hauteur_personne = (
            py2 - py1
        )


        if (
            largeur_personne <= 0
            or hauteur_personne <= 0
        ):

            continue


        # ----------------------------------------------------
        # Extension de la boîte vers le bas.
        # ----------------------------------------------------

        boite_etendue = [

            px1
            - largeur_personne * 0.5,

            py1,

            px2
            + largeur_personne * 0.5,

            py2
            + hauteur_personne * 0.8,

        ]


        meilleur_velo = None

        meilleure_score = 0.0


        for velo_index, velo in enumerate(
            velos
        ):

            if velo_index in velos_utilises:

                continue


            boite_velo = (
                velo["bbox"]
            )


            iou = calculer_iou(
                boite_etendue,
                boite_velo
            )


            vx1, vy1, vx2, vy2 = (
                boite_velo
            )


            centre_velo_x = (
                vx1 + vx2
            ) / 2


            centre_personne_x = (
                px1 + px2
            ) / 2


            distance_x = abs(
                centre_velo_x
                - centre_personne_x
            )


            distance_x_normalisee = (
                distance_x
                / largeur_personne
            )


            if (
                distance_x_normalisee
                > 1.2
            ):

                continue


            score = iou


            if score > meilleure_score:

                meilleure_score = score

                meilleur_velo = (
                    velo_index
                )


        if (
            meilleur_velo is not None
            and meilleure_score >= 0.03
        ):

            associations.append({

                "personne_index":
                    personne_index,

                "velo_index":
                    meilleur_velo,

                "score":
                    meilleure_score,

            })


            velos_utilises.add(
                meilleur_velo
            )


    return associations


# ------------------------------------------------------------
# INSTRUMENTATION DU TRACKER
# ------------------------------------------------------------

def installer_mesure_tracking(
    predictor
):
    """
    Instrumente tracker.update().

    Cette fonction est exécutée sur l'événement
    on_predict_start après la création du tracker
    par Ultralytics.

    Elle mesure uniquement l'appel à update().
    """

    trackers = getattr(
        predictor,
        "trackers",
        None
    )


    if not trackers:

        return


    for tracker in trackers:

        if getattr(
            tracker,
            "_chronolive_tracking_instrumente",
            False
        ):

            continue


        update_original = (
            tracker.update
        )


        def update_chronometre(
            *args,
            _update_original=update_original,
            **kwargs
        ):

            global temps_tracking_ms


            debut_tracking = (
                time.perf_counter()
            )


            resultat_tracking = (
                _update_original(
                    *args,
                    **kwargs
                )
            )


            fin_tracking = (
                time.perf_counter()
            )


            temps_mesure = (

                fin_tracking
                - debut_tracking

            ) * 1000


            with stats_lock:

                temps_tracking_ms = (
                    temps_mesure
                )


            return resultat_tracking


        tracker.update = (
            update_chronometre
        )


        tracker._chronolive_tracking_instrumente = (
            True
        )


# ------------------------------------------------------------
# INSTALLATION DU CALLBACK TRACKING
# ------------------------------------------------------------

register_tracker(
    modele,
    persist=True
)


modele.add_callback(

    "on_predict_start",

    installer_mesure_tracking

)


# ------------------------------------------------------------
# EXTRACTION DE LA ZONE DU DOSSARD
# ------------------------------------------------------------

def extraire_zone_dossard(
    image,
    bbox
):
    """
    Extrait une zone approximative du torse
    à partir de la bounding box du cycliste.

    Pour cette première version, la zone couvre
    le haut du corps et une partie du torse.
    """

    x1, y1, x2, y2 = (
        bbox
    )


    largeur = (
        x2 - x1
    )

    hauteur = (
        y2 - y1
    )


    if (
        largeur <= 10
        or hauteur <= 20
    ):

        return (
            None,
            None
        )


    # --------------------------------------------------------
    # Zone approximative du torse
    # --------------------------------------------------------

    zone_x1 = int(

        x1
        + largeur * 0.10

    )


    zone_x2 = int(

        x2
        - largeur * 0.10

    )


    zone_y1 = int(

        y1
        + hauteur * 0.20

    )


    zone_y2 = int(

        y1
        + hauteur * 0.75

    )


    # --------------------------------------------------------
    # Limites de l'image
    # --------------------------------------------------------

    hauteur_image, largeur_image = (
        image.shape[:2]
    )


    zone_x1 = max(

        0,

        min(

            largeur_image - 1,

            zone_x1

        )

    )


    zone_x2 = max(

        0,

        min(

            largeur_image,

            zone_x2

        )

    )


    zone_y1 = max(

        0,

        min(

            hauteur_image - 1,

            zone_y1

        )

    )


    zone_y2 = max(

        0,

        min(

            hauteur_image,

            zone_y2

        )

    )


    if (

        zone_x2 <= zone_x1

        or

        zone_y2 <= zone_y1

    ):

        return (

            None,

            None

        )


    crop = image[

        zone_y1:zone_y2,

        zone_x1:zone_x2

    ]


    if crop.size == 0:

        return (

            None,

            None

        )


    # --------------------------------------------------------
    # Agrandissement
    # --------------------------------------------------------

    crop = cv2.resize(

        crop,

        None,

        fx=2.0,

        fy=2.0,

        interpolation=cv2.INTER_CUBIC

    )


    return (

        crop,

        (

            zone_x1,

            zone_y1,

            zone_x2,

            zone_y2

        )

    )


# ------------------------------------------------------------
# LECTURE OCR
# ------------------------------------------------------------

def lire_dossard(
    crop
):
    """
    Recherche un numéro dans le crop.

    Retourne :

        (numero, confiance)

    ou :

        None
    """

    if crop is None:

        return None


    try:

        resultats_ocr = (
            lecteur_ocr.readtext(

                crop,

                detail=1,

                paragraph=False,

                allowlist="0123456789",

                decoder="greedy",

                batch_size=1,

                workers=0,

                text_threshold=0.5,

                low_text=0.3,

                link_threshold=0.3,

                min_size=10,

                mag_ratio=1.0

            )
        )

    except Exception as erreur:

        print(
            f"[OCR] Erreur : {erreur}"
        )

        return None


    candidats = []


    for detection in resultats_ocr:

        if len(detection) != 3:

            continue


        boite, texte, confiance = (
            detection
        )


        try:

            confiance = float(
                confiance
            )

        except (
            TypeError,
            ValueError
        ):

            continue


        chiffres = "".join(

            caractere

            for caractere in str(
                texte
            )

            if caractere.isdigit()

        )


        if not chiffres:

            continue


        if len(chiffres) > OCR_LONGUEUR_MAX:

            continue


        candidats.append({

            "texte":
                chiffres,

            "confiance":
                confiance,

            "bbox":
                boite,

        })


    if not candidats:

        return None


    # --------------------------------------------------------
    # Recherche d'un candidat complet
    # --------------------------------------------------------

    candidats_multi = [

        candidat

        for candidat in candidats

        if len(
            candidat["texte"]
        ) >= 2

    ]


    if candidats_multi:

        meilleur = max(

            candidats_multi,

            key=lambda candidat:
                candidat[
                    "confiance"
                ]

        )


        if (

            meilleur[
                "confiance"
            ]

            >= OCR_CONFIANCE_MIN

        ):

            return (

                meilleur[
                    "texte"
                ],

                meilleur[
                    "confiance"
                ]

            )


    # --------------------------------------------------------
    # Cas où EasyOCR sépare les chiffres
    # --------------------------------------------------------

    candidats_un_chiffre = [

        candidat

        for candidat in candidats

        if len(
            candidat["texte"]
        ) == 1

    ]


    if len(
        candidats_un_chiffre
    ) >= 2:

        candidats_un_chiffre.sort(

            key=lambda candidat:

                min(

                    point[0]

                    for point
                    in candidat[
                        "bbox"
                    ]

                )

        )


        numero = "".join(

            candidat[
                "texte"
            ]

            for candidat
            in candidats_un_chiffre

        )


        confiance = (

            sum(

                candidat[
                    "confiance"
                ]

                for candidat
                in candidats_un_chiffre

            )

            /

            len(
                candidats_un_chiffre
            )

        )


        if (

            1
            <= len(numero)
            <= OCR_LONGUEUR_MAX

            and

            confiance
            >= OCR_CONFIANCE_MIN

        ):

            return (

                numero,

                confiance

            )


    # --------------------------------------------------------
    # Dernier recours :
    # meilleur candidat unique
    # --------------------------------------------------------

    meilleur = max(

        candidats,

        key=lambda candidat:

            candidat[
                "confiance"
            ]

    )


    if (

        meilleur[
            "confiance"
        ]

        >= OCR_CONFIANCE_MIN

    ):

        return (

            meilleur[
                "texte"
            ],

            meilleur[
                "confiance"
            ]

        )


    return None


# ------------------------------------------------------------
# STABILISATION DU DOSSARD
# ------------------------------------------------------------

def enregistrer_lecture_dossard(
    track_id,
    numero,
    confiance
):
    """
    Accumule les lectures d'un même numéro
    pour un Track ID.

    Le numéro est considéré stable après
    plusieurs lectures concordantes.
    """

    if track_id is None:

        return None


    historique = (
        historique_dossards.setdefault(

            track_id,

            deque(
                maxlen=OCR_HISTORIQUE_MAX
            )

        )
    )


    historique.append({

        "numero":
            numero,

        "confiance":
            confiance,

        "frame":
            numero_frame_detection,

    })


    # --------------------------------------------------------
    # Votes
    # --------------------------------------------------------

    statistiques = {}


    for lecture in historique:

        numero_lecture = (
            lecture["numero"]
        )


        if (
            numero_lecture
            not in statistiques
        ):

            statistiques[
                numero_lecture
            ] = {

                "votes":
                    0,

                "somme_confiance":
                    0.0,

            }


        statistiques[
            numero_lecture
        ][
            "votes"
        ] += 1


        statistiques[
            numero_lecture
        ][
            "somme_confiance"
        ] += lecture[
            "confiance"
        ]


    meilleur_numero = None

    meilleur_score = -1.0


    for numero_candidat, donnees in (
        statistiques.items()
    ):

        votes = (
            donnees[
                "votes"
            ]
        )


        confiance_moyenne = (

            donnees[
                "somme_confiance"
            ]

            /

            votes

        )


        # ----------------------------------------------------
        # Score pondéré :
        #
        # plus de votes
        # +
        # meilleure confiance
        # ----------------------------------------------------

        score = (

            votes
            *
            confiance_moyenne

        )


        if score > meilleur_score:

            meilleur_score = score

            meilleur_numero = (
                numero_candidat
            )


    if meilleur_numero is None:

        return None


    votes = (

        statistiques[
            meilleur_numero
        ][
            "votes"
        ]

    )


    confiance_moyenne = (

        statistiques[
            meilleur_numero
        ][
            "somme_confiance"
        ]

        /

        votes

    )


    stable = (

        votes
        >= OCR_VOTES_STABLES

        and

        confiance_moyenne
        >= OCR_CONFIANCE_STABLE

    )


    resultat = {

        "numero":
            meilleur_numero,

        "confiance":
            confiance_moyenne,

        "votes":
            votes,

        "stable":
            stable,

    }


    dernieres_lectures_dossard[
        track_id
    ] = resultat


    if stable:

        dossards_stabilises[
            track_id
        ] = resultat


    return resultat


# ------------------------------------------------------------
# LECTURE DES DOSSARDS POUR LES CYCLISTES
# ------------------------------------------------------------

# ------------------------------------------------------------
# LECTURE DES DOSSARDS POUR LES PERSONNES
# ------------------------------------------------------------

def traiter_ocr_cyclistes(
    image,
    personnes
):
    """
    Effectue périodiquement l'OCR pour toutes
    les personnes suivies par le tracking.

    L'association avec un vélo n'est PAS nécessaire.

    Retourne un dictionnaire :

        {
            track_id: {
                numero,
                confiance,
                votes,
                stable,
                bbox_ocr
            }
        }
    """

    global temps_ocr_ms
    global nombre_dossards_lus
    global nombre_dossards_stables


    debut_ocr = (
        time.perf_counter()
    )


    dossards_actifs = {}


    # --------------------------------------------------------
    # IMPORTANT :
    # On parcourt toutes les personnes détectées,
    # et non uniquement les associations personne / vélo.
    # --------------------------------------------------------

    for personne in personnes:

        track_id = (
            personne[
                "track_id"
            ]
        )


        if track_id is None:

            continue


        # ----------------------------------------------------
        # Dernière lecture OCR
        # ----------------------------------------------------

        derniere_frame = (

            derniere_lecture_ocr.get(

                track_id,

                -999999

            )

        )


        doit_lire = (

            numero_frame_detection
            - derniere_frame

        ) >= OCR_INTERVAL_FRAMES


        if doit_lire:

            crop, bbox_ocr = (

                extraire_zone_dossard(

                    image,

                    personne[
                        "bbox"
                    ]

                )

            )


            derniere_lecture_ocr[
                track_id
            ] = (

                numero_frame_detection

            )


            if crop is not None:

                lecture = (
                    lire_dossard(
                        crop
                    )
                )


                if lecture is not None:

                    numero, confiance = (
                        lecture
                    )


                    resultat = (

                        enregistrer_lecture_dossard(

                            track_id,

                            numero,

                            confiance

                        )

                    )


                    if resultat is not None:

                        dossards_actifs[
                            track_id
                        ] = {

                            **resultat,

                            "bbox_ocr":
                                bbox_ocr,

                        }


        # ----------------------------------------------------
        # Entre deux lectures OCR :
        # conserver le dernier résultat connu.
        # ----------------------------------------------------

        if (
            track_id
            not in dossards_actifs
        ):

            dernier_resultat = (

                dossards_stabilises.get(

                    track_id

                )

            )


            if dernier_resultat is None:

                dernier_resultat = (

                    dernieres_lectures_dossard.get(

                        track_id

                    )

                )


            if dernier_resultat is not None:

                dossards_actifs[
                    track_id
                ] = {

                    **dernier_resultat,

                    "bbox_ocr":
                        None,

                }


    fin_ocr = (
        time.perf_counter()
    )


    temps_ocr_ms = (

        fin_ocr
        - debut_ocr

    ) * 1000


    nombre_dossards_lus = len(
        dossards_actifs
    )


    nombre_dossards_stables = sum(

        1

        for resultat
        in dossards_actifs.values()

        if resultat[
            "stable"
        ]

    )


    return dossards_actifs

# ------------------------------------------------------------
# TRAITEMENT YOLO
# ------------------------------------------------------------

def traiter_image(
    image
):
    """
    Effectue :

    - prétraitement
    - inférence YOLO
    - post-traitement
    - tracking
    - extraction
    - association
    - OCR
    - annotation

    Retourne :
    - image annotée
    - nombre de cyclistes
    - statistiques
    """

    global numero_frame_detection

    global temps_yolo_tracking_ms

    global temps_pretraitement_ms

    global temps_yolo_ms

    global temps_posttraitement_ms

    global temps_tracking_ms

    global temps_extraction_ms

    global temps_association_ms

    global temps_annotation_ms


    statistiques = {}


    numero_frame_detection += 1


    # --------------------------------------------------------
    # YOLO + TRACKING
    # --------------------------------------------------------

    debut_yolo_tracking = (
        time.perf_counter()
    )


    with lock_inference:

        resultats = modele.track(

            image,

            persist=True,

            classes=[
                CLASSE_PERSONNE,
                CLASSE_VELO,
            ],

            conf=YOLO_DETECTION_CONF,

            imgsz=YOLO_DETECTION_IMGSZ,

            device="intel:gpu",

            verbose=False

        )


    fin_yolo_tracking = (
        time.perf_counter()
    )


    temps_yolo_tracking_ms = (

        fin_yolo_tracking
        - debut_yolo_tracking

    ) * 1000


    resultat = (
        resultats[0]
    )


    # --------------------------------------------------------
    # TEMPS ULTRALYTICS
    # --------------------------------------------------------

    vitesse = (
        resultat.speed
    )


    temps_pretraitement_ms = float(

        vitesse.get(
            "preprocess",
            0.0
        )

    )


    temps_yolo_ms = float(

        vitesse.get(
            "inference",
            0.0
        )

    )


    temps_posttraitement_ms = float(

        vitesse.get(
            "postprocess",
            0.0
        )

    )


    with stats_lock:

        temps_tracking_local = (
            temps_tracking_ms
        )


    statistiques[
        "pretraitement_ms"
    ] = (
        temps_pretraitement_ms
    )


    statistiques[
        "yolo_ms"
    ] = (
        temps_yolo_ms
    )


    statistiques[
        "posttraitement_ms"
    ] = (
        temps_posttraitement_ms
    )


    statistiques[
        "tracking_ms"
    ] = (
        temps_tracking_local
    )


    statistiques[
        "yolo_tracking_ms"
    ] = (
        temps_yolo_tracking_ms
    )


    # --------------------------------------------------------
    # EXTRACTION DES DETECTIONS
    # --------------------------------------------------------

    debut_extraction = (
        time.perf_counter()
    )


    personnes = []

    velos = []


    if resultat.boxes is not None:

        boites = (

            resultat.boxes.xyxy
            .cpu()
            .numpy()

        )


        classes = (

            resultat.boxes.cls
            .cpu()
            .numpy()

        )


        confiances = (

            resultat.boxes.conf
            .cpu()
            .numpy()

        )


        ids = None


        if resultat.boxes.id is not None:

            ids = (

                resultat.boxes.id
                .cpu()
                .numpy()

            )


        for index, boite in enumerate(
            boites
        ):

            classe = int(
                classes[index]
            )


            confiance = float(
                confiances[index]
            )


            track_id = None


            if ids is not None:

                track_id = int(
                    ids[index]
                )


            detection = {

                "bbox":
                    boite.tolist(),

                "confidence":
                    confiance,

                "track_id":
                    track_id,

            }


            if classe == CLASSE_PERSONNE:

                personnes.append(
                    detection
                )


            elif classe == CLASSE_VELO:

                velos.append(
                    detection
                )


    fin_extraction = (
        time.perf_counter()
    )


    temps_extraction_ms = (

        fin_extraction
        - debut_extraction

    ) * 1000


    statistiques[
        "extraction_ms"
    ] = (
        temps_extraction_ms
    )


    # --------------------------------------------------------
    # ASSOCIATION
    # --------------------------------------------------------

    debut_association = (
        time.perf_counter()
    )


    associations = (
        associer_personnes_velos(

            personnes,

            velos

        )

    )


    fin_association = (
        time.perf_counter()
    )


    temps_association_ms = (

        fin_association
        - debut_association

    ) * 1000


    statistiques[
        "association_ms"
    ] = (
        temps_association_ms
    )


    nombre_cyclistes = len(
        associations
    )


    # --------------------------------------------------------
    # OCR
    # --------------------------------------------------------

    dossards_actifs = (

        traiter_ocr_cyclistes(

            image,

            personnes

        )

    )


    statistiques[
        "ocr_ms"
    ] = (
        temps_ocr_ms
    )


    statistiques[
        "dossards_lus"
    ] = (
        nombre_dossards_lus
    )


    statistiques[
        "dossards_stables"
    ] = (
        nombre_dossards_stables
    )


    # --------------------------------------------------------
    # ANNOTATION
    # --------------------------------------------------------

    debut_annotation = (
        time.perf_counter()
    )


    image_annotee = (
        resultat.plot(

            labels=True,

            conf=True,

            boxes=True,

        )
    )


    # --------------------------------------------------------
    # ANNOTATION DES CYCLISTES
    # --------------------------------------------------------

   # --------------------------------------------------------
    # ANNOTATION DES PERSONNES / COUREURS
    # --------------------------------------------------------

    for personne in personnes:

        x1, y1, x2, y2 = map(

            int,

            personne["bbox"]

        )


        track_id = (
            personne["track_id"]
        )


        confiance = (
            personne["confidence"]
        )


        texte = "COUREUR"


        if track_id is not None:

            texte += (

                f" · Track {track_id}"

            )


        texte += (

            f" · {confiance:.0%}"

        )


        # ----------------------------------------------------
        # DOSSARD
        # ----------------------------------------------------

        dossard = (

            dossards_actifs.get(
                track_id
            )

        )


        if dossard is not None:

            numero = (
                dossard[
                    "numero"
                ]
            )


            confiance_ocr = (
                dossard[
                    "confiance"
                ]
            )


            if dossard[
                "stable"
            ]:

                texte += (

                    f" · Dossard {numero}"

                )

            else:

                texte += (

                    f" · ? {numero}"

                )


        # ----------------------------------------------------
        # BOX PERSONNE
        # ----------------------------------------------------

        cv2.rectangle(

            image_annotee,

            (
                x1,
                y1
            ),

            (
                x2,
                y2
            ),

            (
                0,
                255,
                0
            ),

            3,

        )


        cv2.putText(

            image_annotee,

            texte,

            (
                x1,
                max(
                    25,
                    y1 - 10
                )
            ),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.65,

            (
                0,
                255,
                0
            ),

            2,

            cv2.LINE_AA,

        )


        # ----------------------------------------------------
        # BOX ZONE OCR
        # ----------------------------------------------------

        if (

            dossard is not None

            and

            dossard.get(
                "bbox_ocr"
            ) is not None

        ):

            ox1, oy1, ox2, oy2 = (

                dossard[
                    "bbox_ocr"
                ]

            )


            cv2.rectangle(

                image_annotee,

                (
                    ox1,
                    oy1
                ),

                (
                    ox2,
                    oy2
                ),

                (
                    0,
                    255,
                    255
                ),

                2,

            )

    fin_annotation = (
        time.perf_counter()
    )


    temps_annotation_ms = (

        fin_annotation
        - debut_annotation

    ) * 1000


    statistiques[
        "annotation_ms"
    ] = (
        temps_annotation_ms
    )


    return (

        image_annotee,

        nombre_cyclistes,

        statistiques,

    )


# ------------------------------------------------------------
# AFFICHAGE DES STATISTIQUES
# ------------------------------------------------------------

def ajouter_statistiques_image(
    image
):
    """
    Ajoute les statistiques directement
    sur l'image.
    """

    with stats_lock:

        reception = (
            temps_reception_ms
        )

        decodage = (
            temps_decodage_ms
        )

        pretraitement = (
            temps_pretraitement_ms
        )

        yolo = (
            temps_yolo_ms
        )

        posttraitement = (
            temps_posttraitement_ms
        )

        tracking = (
            temps_tracking_ms
        )

        yolo_tracking = (
            temps_yolo_tracking_ms
        )

        extraction = (
            temps_extraction_ms
        )

        association = (
            temps_association_ms
        )

        ocr = (
            temps_ocr_ms
        )

        annotation = (
            temps_annotation_ms
        )

        encodage = (
            temps_encodage_ms
        )

        total = (
            temps_total_ms
        )

        entree = (
            fps_entree
        )

        traitement = (
            fps_traitement
        )

        cyclistes = (
            nombre_cyclistes
        )

        dossards_lus = (
            nombre_dossards_lus
        )

        dossards_stables = (
            nombre_dossards_stables
        )


    hauteur, largeur = (
        image.shape[:2]
    )


    # --------------------------------------------------------
    # FOND
    # --------------------------------------------------------

    largeur_panneau = min(

        largeur - 20,

        520

    )


    hauteur_panneau = 420


    hauteur_panneau_reelle = min(

        hauteur - 20,

        hauteur_panneau

    )


    cv2.rectangle(

        image,

        (
            10,
            10
        ),

        (

            10 + largeur_panneau,

            10
            + hauteur_panneau_reelle

        ),

        (
            8,
            26,
            47
        ),

        -1,

    )


    # --------------------------------------------------------
    # TEXTE
    # --------------------------------------------------------

    lignes = [

        "DETECTION",

        f"Reception        {reception:6.1f} ms",

        f"Decodage         {decodage:6.1f} ms",

        f"Pretraitement    {pretraitement:6.1f} ms",

        f"YOLO             {yolo:6.1f} ms",

        f"Post-traitement  {posttraitement:6.1f} ms",

        f"Tracking         {tracking:6.1f} ms",

        f"YOLO + Track     {yolo_tracking:6.1f} ms",

        f"Extraction       {extraction:6.1f} ms",

        f"Association      {association:6.1f} ms",

        f"OCR              {ocr:6.1f} ms",

        f"Annotation       {annotation:6.1f} ms",

        f"Encodage         {encodage:6.1f} ms",

        f"TOTAL            {total:6.1f} ms",

        "",

        f"FPS entree        {entree:5.1f}",

        f"FPS traitement    {traitement:5.1f}",

        f"Cyclistes         {cyclistes}",

        f"Dossards lus      {dossards_lus}",

        f"Dossards stables  {dossards_stables}",

        "",

        f"Image             {largeur} × {hauteur}",

    ]


    y = 35


    for ligne in lignes:

        if y > hauteur - 15:

            break


        cv2.putText(

            image,

            ligne,

            (
                20,
                y
            ),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.49,

            (
                255,
                255,
                255
            ),

            1,

            cv2.LINE_AA,

        )


        y += 17


    return image


# ------------------------------------------------------------
# PAGE CAMERA - TELEPHONE
# ------------------------------------------------------------

@detection_coureur_bp.route(
    "/detection_coureur/camera"
)
def camera():

    return render_template(
        "detection_camera.html"
    )


# ------------------------------------------------------------
# RECEPTION D'UNE IMAGE
# ------------------------------------------------------------

@detection_coureur_bp.route(
    "/detection_coureur/frame",
    methods=["POST"]
)
def recevoir_frame():

    global derniere_image

    global numero_image

    global derniere_reception

    global nombre_cyclistes

    global temps_reception_ms

    global temps_decodage_ms

    global temps_pretraitement_ms

    global temps_yolo_ms

    global temps_posttraitement_ms

    global temps_tracking_ms

    global temps_yolo_tracking_ms

    global temps_extraction_ms

    global temps_association_ms

    global temps_ocr_ms

    global temps_annotation_ms

    global temps_encodage_ms

    global temps_total_ms

    global fps_entree

    global fps_traitement

    global dernier_timestamp_frame

    global resolution_largeur

    global resolution_hauteur


    # --------------------------------------------------------
    # DEBUT TOTAL
    # --------------------------------------------------------

    debut_total = (
        time.perf_counter()
    )


    # --------------------------------------------------------
    # RECEPTION
    # --------------------------------------------------------

    debut_reception = (
        time.perf_counter()
    )


    image_bytes = request.get_data()


    fin_reception = (
        time.perf_counter()
    )


    with stats_lock:

        temps_reception_ms = (

            fin_reception
            - debut_reception

        ) * 1000


    if not image_bytes:

        return (

            "Image vide",

            400

        )


    # --------------------------------------------------------
    # FPS ENTREE
    # --------------------------------------------------------

    maintenant_perf = (
        time.perf_counter()
    )


    if dernier_timestamp_frame is not None:

        delta = (

            maintenant_perf
            - dernier_timestamp_frame

        )


        if delta > 0:

            fps_instantane = (
                1 / delta
            )


            with stats_lock:

                if fps_entree <= 0:

                    fps_entree = (
                        fps_instantane
                    )

                else:

                    fps_entree = (

                        0.9 * fps_entree

                        + 0.1
                        * fps_instantane

                    )


    dernier_timestamp_frame = (
        maintenant_perf
    )


    # --------------------------------------------------------
    # DECODAGE JPEG
    # --------------------------------------------------------

    debut_decodage = (
        time.perf_counter()
    )


    tableau = np.frombuffer(

        image_bytes,

        dtype=np.uint8

    )


    image = cv2.imdecode(

        tableau,

        cv2.IMREAD_COLOR

    )


    fin_decodage = (
        time.perf_counter()
    )


    with stats_lock:

        temps_decodage_ms = (

            fin_decodage
            - debut_decodage

        ) * 1000


    if image is None:

        return (

            "Image JPEG invalide",

            400

        )


    # --------------------------------------------------------
    # RESOLUTION
    # --------------------------------------------------------

    resolution_hauteur = (
        image.shape[0]
    )

    resolution_largeur = (
        image.shape[1]
    )


    # --------------------------------------------------------
    # TRAITEMENT
    # --------------------------------------------------------

    (
        image_annotee,

        nombre,

        statistiques,

    ) = traiter_image(

        image

    )


    with stats_lock:

        temps_pretraitement_ms = (
            statistiques[
                "pretraitement_ms"
            ]
        )

        temps_yolo_ms = (
            statistiques[
                "yolo_ms"
            ]
        )

        temps_posttraitement_ms = (
            statistiques[
                "posttraitement_ms"
            ]
        )

        temps_tracking_ms = (
            statistiques[
                "tracking_ms"
            ]
        )

        temps_yolo_tracking_ms = (
            statistiques[
                "yolo_tracking_ms"
            ]
        )

        temps_extraction_ms = (
            statistiques[
                "extraction_ms"
            ]
        )

        temps_association_ms = (
            statistiques[
                "association_ms"
            ]
        )

        temps_ocr_ms = (
            statistiques[
                "ocr_ms"
            ]
        )

        temps_annotation_ms = (
            statistiques[
                "annotation_ms"
            ]
        )

        nombre_cyclistes = (
            nombre
        )


    # --------------------------------------------------------
    # PANNEAU DE TELEMETRIE
    # --------------------------------------------------------

    image_annotee = (
        ajouter_statistiques_image(
            image_annotee
        )
    )


    # --------------------------------------------------------
    # ENCODAGE JPEG UNIQUE
    # --------------------------------------------------------

    debut_encodage = (
        time.perf_counter()
    )


    succes, buffer = cv2.imencode(

        ".jpg",

        image_annotee,

        [

            cv2.IMWRITE_JPEG_QUALITY,

            80,

        ]

    )


    fin_encodage = (
        time.perf_counter()
    )


    temps_encodage_mesure = (

        fin_encodage
        - debut_encodage

    ) * 1000


    with stats_lock:

        temps_encodage_ms = (
            temps_encodage_mesure
        )


    if not succes:

        return (

            "Impossible d'encoder l'image",

            500

        )


    image_bytes_annotee = (
        buffer.tobytes()
    )


    # --------------------------------------------------------
    # TOTAL
    # --------------------------------------------------------

    fin_total = (
        time.perf_counter()
    )


    temps_total_mesure = (

        fin_total
        - debut_total

    ) * 1000


    with stats_lock:

        temps_total_ms = (
            temps_total_mesure
        )


        # ----------------------------------------------------
        # FPS DE TRAITEMENT
        # ----------------------------------------------------

        historique_total_ms.append(

            temps_total_ms

        )


        moyenne_total = (

            sum(
                historique_total_ms
            )

            /

            len(
                historique_total_ms
            )

        )


        if moyenne_total > 0:

            fps_traitement = (

                1000
                / moyenne_total

            )


    # --------------------------------------------------------
    # MISE A JOUR DU FLUX
    # --------------------------------------------------------

    with condition_image:

        derniere_image = (
            image_bytes_annotee
        )

        numero_image += 1

        derniere_reception = (
            time.time()
        )

        nombre_cyclistes = (
            nombre
        )

        condition_image.notify_all()


    return (

        "",

        204

    )


# ------------------------------------------------------------
# PAGE MONITORING - PC
# ------------------------------------------------------------

@detection_coureur_bp.route(
    "/detection_coureur/monitor"
)
def monitor():

    return render_template(
        "detection_monitor.html"
    )


# ------------------------------------------------------------
# FLUX VIDEO MJPEG
# ------------------------------------------------------------

@detection_coureur_bp.route(
    "/detection_coureur/flux"
)
def flux():

    def generate():

        dernier_numero = 0


        while True:

            with condition_image:

                while (

                    derniere_image is None

                    or

                    numero_image
                    == dernier_numero

                ):

                    condition_image.wait(
                        timeout=1
                    )


                image = (
                    derniere_image
                )


                dernier_numero = (
                    numero_image
                )


            yield (

                b"--frame\r\n"

                b"Content-Type: "
                b"image/jpeg\r\n"

                b"Content-Length: "

                + str(
                    len(image)
                ).encode()

                + b"\r\n\r\n"

                + image

                + b"\r\n"

            )


    return Response(

        generate(),

        mimetype=(

            "multipart/x-mixed-replace;"
            " boundary=frame"

        ),

        headers={

            "Cache-Control":
                "no-cache",

            "Pragma":
                "no-cache",

        },

    )


# ------------------------------------------------------------
# ETAT DU SYSTEME
# ------------------------------------------------------------

@detection_coureur_bp.route(
    "/detection_coureur/status"
)
def status():

    with condition_image:

        if (
            derniere_reception
            is None
        ):

            return jsonify({

                "connectee":
                    False,

                "numero_image":
                    0,

                "nombre_cyclistes":
                    0,

                "inference_ms":
                    0,

                "yolo_ms":
                    0,

                "tracking_ms":
                    0,

                "reception_ms":
                    0,

                "decodage_ms":
                    0,

                "pretraitement_ms":
                    0,

                "posttraitement_ms":
                    0,

                "yolo_tracking_ms":
                    0,

                "extraction_ms":
                    0,

                "association_ms":
                    0,

                "ocr_ms":
                    0,

                "annotation_ms":
                    0,

                "encodage_ms":
                    0,

                "total_ms":
                    0,

                "fps_entree":
                    0,

                "fps_traitement":
                    0,

                "dossards_lus":
                    0,

                "dossards_stables":
                    0,

                "resolution":
                    "-",

            })


        age = (

            time.time()
            - derniere_reception

        )


        with stats_lock:

            return jsonify({

                "connectee":
                    age < 2,

                "numero_image":
                    numero_image,

                "nombre_cyclistes":
                    nombre_cyclistes,

                "inference_ms":
                    round(
                        temps_yolo_ms,
                        1
                    ),

                "yolo_ms":
                    round(
                        temps_yolo_ms,
                        1
                    ),

                "tracking_ms":
                    round(
                        temps_tracking_ms,
                        1
                    ),

                "reception_ms":
                    round(
                        temps_reception_ms,
                        1
                    ),

                "decodage_ms":
                    round(
                        temps_decodage_ms,
                        1
                    ),

                "pretraitement_ms":
                    round(
                        temps_pretraitement_ms,
                        1
                    ),

                "posttraitement_ms":
                    round(
                        temps_posttraitement_ms,
                        1
                    ),

                "yolo_tracking_ms":
                    round(
                        temps_yolo_tracking_ms,
                        1
                    ),

                "extraction_ms":
                    round(
                        temps_extraction_ms,
                        1
                    ),

                "association_ms":
                    round(
                        temps_association_ms,
                        1
                    ),

                "ocr_ms":
                    round(
                        temps_ocr_ms,
                        1
                    ),

                "annotation_ms":
                    round(
                        temps_annotation_ms,
                        1
                    ),

                "encodage_ms":
                    round(
                        temps_encodage_ms,
                        1
                    ),

                "total_ms":
                    round(
                        temps_total_ms,
                        1
                    ),

                "fps_entree":
                    round(
                        fps_entree,
                        1
                    ),

                "fps_traitement":
                    round(
                        fps_traitement,
                        1
                    ),

                "dossards_lus":
                    nombre_dossards_lus,

                "dossards_stables":
                    nombre_dossards_stables,

                "resolution":
                    (
                        f"{resolution_largeur}"
                        f" × "
                        f"{resolution_hauteur}"
                    ),

            })