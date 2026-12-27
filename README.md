# ChronoLive

Application web de gestion et de chronométrage de courses cyclistes, développée avec Flask et SQLite, avec classement en direct disponible sur internet et un module autonome expérimental de détection des coureurs à l'arrivée.

## Contexte

ChronoLive a été développé comme projet bénévole pour un club cycliste afin de disposer d'un outil fiable, lisible en extérieur et simple à opérer le jour J (contre-la-montre, grimpée et critérium).

L'ensemble des pages partage une interface unifiée **Ambre / Or & Graphite** centralisée dans `static/css/chronolive.css`, **100 % hors ligne** (aucun CDN ni police externe, icônes SVG intégrées).

## Modules principaux

- **Accueil & Gestion des courses** — mise en avant de la prochaine course, frise chronologique des épreuves à venir et passées, création et modification (CLM, Grimpée, Critérium).
- **Tableau de bord** — cockpit temps réel de la course et raccourcis ordonnés (`Inscriptions` → `Chronométrage` → `Résultats` → `Classement live` → `Détection`), plus l'accès au **Gestionnaire de modules**.
- **Inscriptions** — gestion des coureurs, dossards, catégories, édition en ligne, filtres et heures de départ.
- **Chronométrage** — mode manuel verrouillé dans le cœur : enregistrement des arrivées et arrivées manquées, association aux dossards et gestion des statuts.
- **Résultats** — rafraîchissement automatique en direct et panneau d'export rétractable (PDF, PNG, Excel, CSV et archive ZIP multi-catégories).
- **Classement live** — diffusion publique du classement en temps réel via Server-Sent Events (SSE) sur le port `5000`, adaptée au mobile comme à l'écran desktop.
- **Détection & Validation IA (`/detection`)** — cockpit privé (port `5001`) intégrant le pipeline temps réel `vision/` (caméra S24 WebSocket, webcam USB, RTSP/HTTP ou rejeu MP4, détection YOLO26 OpenVINO / RF-DETR Apache-2.0, suivi ByteTrack, OCR RapidOCR / PARSeq, ligne d'arrivée Y réglable) et la file de validation commissaire au clavier (`Entrée`, `1/2/3`, `0-9 + Entrée`, `X/Suppr`, `Ctrl+Z`).
- **Debug Database (`/debug/database/`)** — inspecteur SQLite en lecture seule réservé au port privé : sélecteur de tables (`courses`, `coureurs`, `arrivees`), mise en évidence des valeurs `NULL`, recherche et filtres par statut ou association.
- **Pipeline Vision (`vision/`)** — sous-package découplé à imports paresseux (aucun import ML/CV au démarrage Flask) : prétraitement letterboxing 114 & ROI bas du dos, porte de netteté Laplacien (10–15 Hz), suivi Kalman ByteTrack, vote pondéré multi-frames avec bonus liste de départ (`1.35x`) et rétention des 5 crops les plus nets.

## Architecture modulaire (Cœur + Modules optionnels)

ChronoLive s'appuie sur un noyau (`core/`) qui charge automatiquement :

- **Modules cœur (verrouillés)** : `dashboard`, `inscription`, `chronometrage` (mode manuel & arrivées manquées), `resultats` et `controle` (`/controle`). L'application refuse de les désactiver afin de garantir le fonctionnement minimal le jour de la course.
- **Modules optionnels** : découverts automatiquement dans `modules/` (`classement_live`, `detection_live`) et `debug/database.py`. Si un module optionnel est désactivé, absent ou en erreur, ChronoLive démarre et fonctionne normalement sans lui.

### Gestionnaire de modules (`/controle`)

Accessible sur le port privé (`http://127.0.0.1:5001/controle`) **avant** comme **pendant** la course :
- Carte de topologie interactive des modules cœur verrouillés, des modules optionnels, des erreurs isolées et de l'emplacement prévu pour le futur chronométrage automatique.
- Activation / mise en veille **sans redémarrage** des modules optionnels, avec sauvegarde locale automatique dans `modules_state.json` (gitignored).
- Commande `tailscale funnel 5000` prête à copier directement dans l'inspecteur du module **Classement Live**.
- Écrans d'indisponibilité `503` dédiés : page publique de mise en pause avec vérification automatique (sans lien opérateur) sur le port `5000`, et page de veille privée pointant vers `/controle` sur le port `5001`.

### Désactiver un ou plusieurs modules au démarrage

```powershell
$env:CHRONOLIVE_DISABLED_MODULES = "classement_live,debug_database"
python app.py
```

### Ajouter un nouveau module optionnel

Créez un fichier dans `modules/` exposant un `Blueprint` Flask et un objet `MODULE_SPEC = ModuleSpec(...)` (voir `core/registry.py`) : il est automatiquement enregistré au démarrage, ajouté à la navigation du tableau de bord s'il définit `nav_label` / `nav_endpoint`, et relié au bus d'événements sans modifier `app.py` ni `dashboard.html`.

## Architecture

```mermaid
flowchart TD
    CL["ChronoLive"]

    CL --> CFG["Configuration"]
    CL --> CHR["Chronométrage"]
    CL --> DIF["Diffusion"]

    CFG --> C1["CLM · Grimpée · Critérium"]
    C1 --> DB[("SQLite · 1 base / course")]

    CHR --> MAN["Manuel (Cœur verrouillé)"]
    CHR --> AUTO["Automatique (Slot prêt)"]
    AUTO -.-> DET["detection/ · Caméra Android"]
    DET --> AI["YOLO / OpenVINO + OCR"]

    DIF --> LIVE["Classement live · Port 5000"]
    DIF --> EXP["Exports · PDF · PNG · Excel · CSV"]

    classDef primary fill:#111827,stroke:#111827,color:#f59e0b
    classDef ai fill:#d97706,stroke:#b45309,color:#ffffff
    classDef live fill:#059669,stroke:#047857,color:#ffffff

    class CL primary
    class AI ai
    class LIVE live
```

## Installation

### 1. Application web (chronométrage & classement live)

```powershell
python -m pip install -r requirements.txt
```

### 2. Module de vision & détection IA (optionnel)

```powershell
# CPU (recommandé Intel OpenVINO + ONNX Runtime CPU)
python -m pip install -r requirements-vision-cpu.txt

# GPU NVIDIA CUDA 12.4 (environnement virtuel séparé, <= 6 Go VRAM)
python -m pip install -r requirements-vision-cuda.txt

# Optionnel Apache-2.0 : RF-DETR
python -m pip install -r requirements-vision-optional.txt
```

> Ne jamais installer `paddlepaddle` / `paddlepaddle-gpu`, ni `onnxruntime` et `onnxruntime-gpu` dans le même environnement virtuel.

Les poids YOLO et exports OpenVINO (ex. `yolo26n_openvino_model/`) ne sont pas versionnés dans Git : placez-les localement dans `detection/models/` (détecté automatiquement) ou définissez `CHRONOLIVE_VISION_WEIGHTS_DIR`.

## Démarrage

### Application web

```powershell
# Optionnel : URL publique affichée au démarrage (ex. via Tailscale Funnel)
$env:CHRONOLIVE_PUBLIC_URL = "https://votre-machine.tailnet.ts.net/classement_live"

python app.py
```

- Interface privée d'organisation : `http://127.0.0.1:5001/`
- Gestionnaire de modules : `http://127.0.0.1:5001/controle`
- Classement live public : `http://0.0.0.0:5000/classement_live` (exposable sur internet via `tailscale funnel 5000`)

### Pipeline Vision intégré

Ouvrez `http://127.0.0.1:5001/detection` pour démarrer la détection (caméra S24, webcam USB, RTSP/HTTP ou rejeu MP4), régler la ligne d'arrivée Y, choisir le mode de confirmation (`Manuel seul`, `Hybride auto`, `Tout auto`) et traiter la file de validation commissaire.

## Tests

```powershell
# Architecture modulaire, UI et cœur Flask
python -m unittest discover -s tests -p "test_modular_architecture.py" -v

# Pipeline vision hors ligne et intégration ChronoLive (100 % CPU, sans téléchargement)
python -m pytest tests/test_vision_pipeline_offline.py tests/test_vision_chronolive_integration.py -v
```
