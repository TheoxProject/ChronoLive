# ChronoLive

Application web de gestion et de chronométrage de courses cyclistes, développée avec Flask et SQLite, avec classement en direct disponible sur internet et un module autonome expérimental de détection des coureurs à l'arrivée.

## Contexte

ChronoLive a été développé comme projet bénévole pour un club cycliste afin de disposer d'un outil dédié à la gestion et au chronométrage de compétitions (contre-la-montre, grimpée et critérium).

## Modules principaux

- **Inscription** — gestion des coureurs, dossards, catégories et heures de départ.
- **Chronométrage** — enregistrement et association des arrivées, avec gestion des statuts.
- **Classement live** — diffusion du classement en temps réel via Server-Sent Events (SSE).
- **Résultats** — consultation des classements et export en PDF, PNG, Excel et CSV.
- **Dashboard** — suivi de l'état de la course et du fonctionnement du système.
- **Détection autonome (`detection/`)** — module autonome (WebSocket + YOLO/OpenVINO + EasyOCR) en cours de développement pour détecter les coureurs et lire les dossards depuis un flux caméra Android.

## Architecture

```text
ChronoLive/
├── app.py                   # Point d'entrée Flask (port privé 5001 + port public 5000)
├── config.py                # Configuration générale (ports, statuts, catégories, URL publique)
├── database.py              # Gestion des bases SQLite (1 fichier .db par course)
├── models.py                # Modèles SQLAlchemy (Course, Coureur, Arrivee)
├── requirements.txt         # Dépendances Python de l'application web
├── AGENTS.md                # Conventions de développement pour agents IA
│
├── modules/                 # Blueprints Flask (inscription, chronometrage, classement_live, resultats, dashboard)
├── templates/               # Templates HTML Jinja2
├── exports/                 # Exportateurs PDF, PNG, Excel et CSV
├── utils/                   # Utilitaires de calcul et formatage des temps
├── debug/                   # Interface locale d'inspection de base de données
├── courses/                 # Bases SQLite locales (non versionnées)
│
└── detection/               # Module autonome de détection vidéo et lecture de dossards
    ├── detection_coureur.py # Orchestration YOLO/OpenVINO + tracking + EasyOCR
    ├── camera_receiver.py   # Serveur WebSocket (protocole Camera2)
    ├── buffer_frames.py     # Pré-buffer circulaire et gestion mémoire des bursts
    ├── traitement_images.py # Extraction ROI torse, OCR et annotations
    ├── apercu_pc.py         # Interface Tkinter (flux brut / annoté + métriques)
    ├── config_detection.py  # Paramètres configurables via variables d'environnement
    ├── test_easyocr_frame.py  # Outil ponctuel de test OCR sur une image
    ├── test_easyocr_camera.py # Outil de test OCR en direct sur le flux caméra
    ├── models/              # Modèles YOLO / OpenVINO locaux (non versionnés)
    ├── tests/               # Tests unitaires pytest (avec modèles simulés)
    ├── requirements.txt     # Dépendances spécifiques à la détection
    └── README.md            # Documentation détaillée du module de détection
```

## Installation

### 1. Application web (chronométrage & classement live)

```powershell
python -m pip install -r requirements.txt
```

### 2. Module de détection autonome (optionnel)

```powershell
python -m pip install -r detection/requirements.txt
```

Les poids YOLO et exports OpenVINO (ex. `yolo26s_openvino_model/`) ne sont pas versionnés dans Git : placez-les localement dans `detection/models/` (détecté automatiquement) ou définissez `CHRONOLIVE_YOLO_MODEL`.

## Démarrage

### Application web

```powershell
# Optionnel : URL publique affichée au démarrage (ex. via Tailscale Funnel)
$env:CHRONOLIVE_PUBLIC_URL = "https://votre-machine.tailnet.ts.net/classement_live"

python app.py
```

- Interface privée d'organisation : `http://127.0.0.1:5001/`
- Classement live public : `http://0.0.0.0:5000/classement_live` (exposable sur internet via `tailscale funnel 5000`)

### Module de détection autonome

```powershell
python detection/detection_coureur.py
```

Consultez [detection/README.md](detection/README.md) pour la configuration avancée et les variables d'environnement.

## Tests

```powershell
python -m pytest detection/tests -q
```
