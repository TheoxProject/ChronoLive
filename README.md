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
- **Suivi Détection (`/detection`)** — page opérateur privée (port `5001`) de supervision en direct du pipeline vidéo : flux MJPEG annoté/brut, zone ROI interactive, suivi des cyclistes et lecture des dossards dorsaux avant et pendant la course (sans écriture automatique dans SQLite à cette étape).
- **Détection autonome (`detection/`)** — module autonome 2 étapes (WebSocket caméra S24 / rejeu vidéo + YOLO26 OpenVINO + ByteTrack `person`/`bicycle` + OCR asynchrone RapidOCR/EasyOCR) relié à ChronoLive par un pont local `127.0.0.1:8766`.

## Architecture modulaire (Cœur + Modules optionnels)

ChronoLive s'appuie sur un noyau (`core/`) qui charge automatiquement :

- **Modules cœur (obligatoires)** : `dashboard`, `inscription`, `chronometrage` (mode manuel & arrivées manquées), `resultats` et `controle` (`/controle`). L'application refuse de les désactiver afin de garantir le fonctionnement minimal le jour de la course.
- **Modules optionnels** : découverts automatiquement dans `modules/` (comme `classement_live`) et `debug/database.py`. Si un module optionnel est désactivé, absent ou en erreur, ChronoLive démarre et fonctionne normalement sans lui.

### Gestionnaire de modules (`/controle`) et pilotage à chaud

Accessible sur le port privé (`http://127.0.0.1:5001/controle`) **avant** comme **pendant** la course :
- Visualisation des modules cœur, des modules optionnels, des erreurs isolées et du slot en attente pour le futur chronométrage automatique.
- Activation / mise en veille **à chaud** des modules optionnels sans redémarrage, avec sauvegarde locale automatique dans `modules_state.json` (gitignored).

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

    CHR --> MAN["Manuel"]
    CHR --> AUTO["Automatique"]
    AUTO -.-> DET["detection/ · Caméra Android"]
    DET --> AI["YOLO / OpenVINO + EasyOCR"]

    DIF --> LIVE["Classement live · Port 5000"]
    DIF --> EXP["Exports · PDF · PNG · Excel · CSV"]

    classDef primary fill:#1f6feb,stroke:#1f6feb,color:#ffffff
    classDef ai fill:#8957e5,stroke:#8957e5,color:#ffffff
    classDef live fill:#238636,stroke:#238636,color:#ffffff

    class CL primary
    class AI ai
    class LIVE live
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
# Architecture modulaire et cœur Flask
python -m unittest discover -s tests -v

# Module de détection autonome
python -m pytest detection/tests -q
```
