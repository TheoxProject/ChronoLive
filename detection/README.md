# ChronoLive — module autonome de détection de personnes et lecture de dossards

Ce prototype est exécuté séparément du serveur Flask ChronoLive. Il ne modifie ni le chronométrage existant, ni SQLite, ni le classement live.

## Architecture

- `camera_receiver.py` : serveur WebSocket compatible avec le protocole Camera2 existant ; séquence locale, heure de réception, mesures et attente configurable de reconnexion.
- `video_source.py` : source de rejeu depuis un fichier vidéo local ou une webcam PC, compatible avec `FrameBuffer` et pilotable (pause, reprise, redémarrage).
- `buffer_frames.py` : prébuffer circulaire de deux secondes et conservation des JPEG pendant le burst, jusqu'à une limite de 512 MiB.
- `traitement_images.py` : décodage/rotation, association personne + vélo (vue arrière / 3/4 arrière), localisation du dossard dorsal, mesure de netteté et annotation des coureurs.
- `ocr_engine.py` & `async_ocr.py` : moteur OCR rapide RapidOCR (ONNX) avec repli automatique vers EasyOCR, exécuté dans un thread asynchrone non bloquant avec file par Track ID.
- `web_bridge.py` : pont HTTP/MJPEG/SSE local (`127.0.0.1:8766`) consommé par la page web ChronoLive `/detection`.
- `apercu_pc.py` : fenêtre Tkinter locale optionnelle (image brute, image annotée et métriques).
- `config_detection.py` : réseau, cadence, seuils YOLO/OCR, zone dos, netteté, pont local et reconnexion.
- `detection_coureur.py` : orchestration 2 étapes, suivi ByteTrack (`person` + `bicycle`), verrouillage cycliste par Track ID, stabilisation des dossards et mode `--headless`.

## Principe de lecture des dossards (vue arrière / 3/4 arrière)

1. **Étape 1 (YOLO26 OpenVINO + ByteTrack)** : détecte les classes COCO `person` et `bicycle`, filtre éventuellement selon une zone ROI dessinée à l'écran, et associe chaque cycliste à son vélo (avec verrouillage sur le Track ID pour résister aux occlusions). Un mode « Toutes les personnes » reste activable à chaud pour les tests sans vélo.
2. **Étape 2 asynchrone (Localisation dos + OCR)** : extrait la zone du bas du dos (`preset=back`), évalue la netteté (variance du Laplacien) et maintient une file *latest-best* par Track ID afin de ne jamais ralentir le suivi vidéo. Un localisateur rapide de rectangle clair isole la plaque de dossard (avec repli CLAHE).
3. **OCR & stabilisation** : RapidOCR (ONNX CPU, ~4–8× plus rapide sur CPU) ou EasyOCR en repli, limité aux chiffres. Les votes par Track ID peuvent recevoir un léger bonus pour les dossards inscrits dans la course active sans rejeter les dossards hors liste.
4. Une lecture provisoire est affichée en orange (`DOSSARD ? 123`) ; un numéro confirmé est affiché en vert (`DOSSARD 123`). Si aucun chiffre fiable n'est lu, l'état indique `LECTURE...`.

## Compatibilité Android

Le protocole actuel est conservé sans modification :

`b"CL" + rotation_sur_un_octet + JPEG`

Le serveur écoute par défaut sur `ws://0.0.0.0:8765/camera`. Pour une latence minimale (< 10 ms) sans aléas Wi-Fi le jour de la course, branchez le S24 en USB et exécutez :

```powershell
adb reverse tcp:8765 tcp:8765
```

Dans l'application Android, utilisez alors `ws://127.0.0.1:8765/camera` (ou `ws://<IP_PC>:8765/camera` en Wi-Fi 5 GHz). Réglez l'obturateur sur une vitesse rapide (1/500 s à 1/1000 s) avec mise au point fixe 2–4 m après la ligne.

Le protocole Android actuel ne transmet pas l'heure de capture du capteur. Le module enregistre l'heure de réception sur le PC et une horloge monotone pour mesurer latences et intervalles. Cela ne doit pas être confondu avec une future heure officielle de franchissement.

## Prérequis et installation

- Environnement Python du projet contenant `ultralytics`, OpenVINO et le modèle `yolo26s_openvino_model` existant.
- `websockets`, `numpy`, OpenCV, Pillow, Tkinter et EasyOCR.
- Ultralytics 8.4.0 ou plus récent pour prendre en charge YOLO26.

Installer EasyOCR dans **le même environnement Python** que celui utilisé pour YOLO :

```powershell
python -m pip install "easyocr>=1.7.2"
```

Le premier lancement EasyOCR peut télécharger ses poids OCR, donc une connexion Internet peut être nécessaire la première fois. L'OCR tourne sur CPU par défaut pour éviter de concurrencer le périphérique OpenVINO utilisé par YOLO. Pour l'activer explicitement sur un GPU CUDA compatible :

```powershell
$env:CHRONOLIVE_BIB_OCR_GPU = "1"
```

La variable reste à `0` par défaut ; le GPU Intel utilisé par OpenVINO n'implique pas qu'EasyOCR puisse l'utiliser directement.

## Démarrage

Lancer depuis la racine du dépôt ou depuis le dossier `detection/`, ou directement depuis la page `/detection` de ChronoLive :

```powershell
# Interface Tkinter locale (écoute caméra S24 + pont web :8766)
python detection/detection_coureur.py

# Mode headless piloté par l'interface web /detection (port 5001)
python detection/detection_coureur.py --headless

# Rejeu d'un fichier vidéo de test (sans téléphone)
python detection/detection_coureur.py --headless --source "C:\chemin\course.mp4"
```

Par défaut, le modèle recherché est `yolo26s_openvino_model` dans le dossier courant, `detection/models/` (recommandé, ignoré par Git), `detection/` ou la racine du projet. Pour utiliser un autre chemin :

```powershell
$env:CHRONOLIVE_YOLO_MODEL = "C:\chemin\vers\yolo26s_openvino_model"
python detection_coureur.py
```

## Paramètres configurables

| Variable d'environnement | Défaut | Description |
|---|---:|---|
| `CHRONOLIVE_CAMERA_HOST` | `0.0.0.0` | Interface d'écoute WebSocket |
| `CHRONOLIVE_CAMERA_PORT` | `8765` | Port du flux vidéo |
| `CHRONOLIVE_YOLO_MODEL` | `yolo26s_openvino_model` | Chemin du modèle YOLO personne |
| `CHRONOLIVE_YOLO_DEVICE` | `intel:gpu` | Périphérique YOLO/OpenVINO demandé |
| `CHRONOLIVE_YOLO_IMAGE_SIZE` | `640` | Taille d'inférence YOLO |
| `CHRONOLIVE_YOLO_CONFIDENCE` | `0.25` | Seuil de confiance pour une personne |
| `CHRONOLIVE_BIB_OCR_BACKEND` | `auto` | Backend RapidOCR CPU (`auto`, `openvino` ou `onnxruntime`) |
| `CHRONOLIVE_BIB_OCR_MODEL_PROFILE` | `tiny` | Profil de modèle RapidOCR (`tiny` = PP-OCRv6 tiny le plus rapide, `mobile` = PP-OCRv4/v5, `small` = PP-OCRv6 small) |
| `CHRONOLIVE_BIB_OCR_THREADS` | `4` | Nombre de threads CPU alloués à l'OCR |
| `CHRONOLIVE_BIB_OCR_DET_MAX_SIDE` | `320` | Côté maximal envoyé à la détection de texte RapidOCR (évite le sur-échantillonnage) |
| `CHRONOLIVE_BIB_OCR_WORKERS` | `1` | Nombre de threads OCR parallèles (`1` à `4`, utile en peloton dense) |
| `CHRONOLIVE_BIB_OCR_GPU` | `0` | Utiliser EasyOCR sur GPU CUDA si supporté |
| `CHRONOLIVE_BIB_OCR_INTERVAL_FRAMES` | `3` | Lance l'OCR une fois toutes les N frames traitées par Track ID (avant verrouillage) |
| `CHRONOLIVE_BIB_OCR_MIN_CONFIDENCE` | `0.35` | Confiance OCR minimale d'un candidat |
| `CHRONOLIVE_BIB_OCR_STABLE_CONFIDENCE` | `0.50` | Confiance moyenne minimale pour confirmer un numéro |
| `CHRONOLIVE_BIB_OCR_FAST_LOCK_CONFIDENCE` | `0.92` | Confiance permettant le verrouillage immédiat en 1 lecture si le dossard figure dans la liste des inscrits |
| `CHRONOLIVE_BIB_OCR_STOP_AFTER_LOCK` | `1` | Arrête les appels OCR sur un Track ID fortement verrouillé pour réserver tout le budget CPU aux coureurs non lus |
| `CHRONOLIVE_BIB_MIN_DIGITS` | `1` | Nombre minimal de chiffres acceptés |
| `CHRONOLIVE_BIB_MAX_DIGITS` | `4` | Nombre maximal de chiffres acceptés |
| `CHRONOLIVE_BIB_STABILITY_WINDOW` | `15` | Nombre maximal de lectures OCR récentes par Track ID |
| `CHRONOLIVE_BIB_STABILITY_MIN_VOTES` | `2` | Nombre de votes concordants nécessaires pour stabiliser |
| `CHRONOLIVE_RECONNECT_TIMEOUT_SECONDS` | `10` | Délai maximal de reconnexion pendant un burst |

Par exemple pour relever le seuil OCR :

```powershell
$env:CHRONOLIVE_BIB_OCR_MIN_CONFIDENCE = "0.50"
python detection_coureur.py
```

## Flux d'images et burst

1. La réception ajoute les JPEG au buffer sans décoder les images ni lancer YOLO/OCR.
2. En surveillance, YOLO vise au maximum environ 30 images/s ; le prébuffer conserve les dernières deux secondes, soit environ 120 images à 60 FPS.
3. À la première détection d'une personne, le burst commence sur la frame déclencheuse et conserve les nouvelles images dans l'ordre. Toutes les images du burst sont analysées sans saut volontaire, jusqu'à fin de burst ou arrêt de sécurité.
4. En l'absence de personne durant une seconde de temps vidéo, l'événement se clôt. Les images déjà arrivées après la fin détectée sont rejouées ensuite en surveillance.
5. L'interface affiche l'image brute et la version annotée pour un même numéro de séquence. L'aperçu ne bloque jamais la réception.
6. La coupure de caméra pendant un burst lance un délai maximal configurable. Si la caméra revient avant l'expiration, le même événement reprend. Si le délai expire, l'ajout au burst est arrêté et l'événement est finalisé comme incomplet.
7. L'OCR est déclenché toutes les cinq frames analysées par Track ID (configurable), pas sur chaque frame. Les lectures de chiffres sont filtrées à une confiance minimale de 0,35, puis stabilisées sur un historique de 15 observations, avec au moins trois votes concordants et une confiance moyenne de 0,50.

## Limite mémoire et images perdues

La limite de 512 MiB s'applique aux JPEG conservés, avec une marge de sécurité de 8 MiB. Lorsque la limite de sécurité est approchée, le burst cesse d'accepter des images et est marqué incomplet ; les images déjà retenues sont encore traitées dans l'ordre. Les pertes et les événements incomplets sont comptabilisés et affichés.

Aucune écriture sur disque n'est effectuée dans cette version. La persistance ultérieure de l'image du passage et de son heure est conservée comme évolution future.

## Tests

Depuis le dossier du projet :

```powershell
python -m pip install pytest
python -m pytest -q
```

Les tests utilisent un faux modèle de personne et un faux OCR pour valider les interfaces et la stabilisation. Ils ne mesurent pas la précision réelle du dossard ni la cadence de l'inférence EasyOCR sur la machine cible.

## Test EasyOCR indépendamment sur une seule frame

Le script `test_easyocr_frame.py` permet d'évaluer une image enregistrée sans lancer le serveur WebSocket, le buffer, le burst ou le suivi temps réel. Il utilise le même `extract_bib_roi()` et le même `read_bib_number()` que le module principal.

Depuis le dossier `detection/` :

```powershell
python test_easyocr_frame.py --image "C:\chemin\vers\frame.jpg"
```

Sans argument `--image`, un sélecteur de fichier s'ouvre. Le script détecte les personnes avec le modèle YOLO existant, lance une seule lecture OCR par personne, puis affiche la frame brute et la frame annotée côte à côte. La fenêtre indique aussi les durées séparées : chargement YOLO, inférence sur une frame, initialisation EasyOCR, OCR par personne et durée OCR totale. Les numéros sont ponctuels et ne sont pas stabilisés par vote multi-frame.

Pour mesurer uniquement EasyOCR sur une personne, sans charger YOLO, fournir la boîte de cette personne en pixels (`x1 y1 x2 y2`) :

```powershell
python test_easyocr_frame.py --image "C:\chemin\vers\frame.jpg" --bbox 400 150 900 1000
```

Les coordonnées se rapportent à la frame d'origine. Pour enregistrer la sortie annotée :

```powershell
python test_easyocr_frame.py --image "C:\chemin\vers\frame.jpg" --save "C:\chemin\vers\resultat.jpg"
```

Le GPU OCR suit par défaut `CHRONOLIVE_BIB_OCR_GPU` / `BIB_OCR_GPU`. Pour imposer le CPU, ajouter `--cpu`. `--gpu` demande un GPU compatible avec PyTorch/EasyOCR ; le GPU Intel utilisé par OpenVINO pour YOLO n'est pas automatiquement pris en charge par ce paramètre.

Cette utilité affiche la lecture renvoyée par EasyOCR pour l'image choisie, sans garantir que les chiffres détectés proviennent du dossard plutôt que d'un autre texte imprimé sur le maillot.

## Test EasyOCR directement depuis le flux caméra S24

Le script `test_easyocr_camera.py` démarre son propre serveur WebSocket sur `ws://0.0.0.0:8765/camera` et utilise le même protocole Android (`CL` + rotation + JPEG) que `camera_receiver.py`. Il affiche l'aperçu reçu en direct, puis analyse uniquement la frame sélectionnée par le bouton **Analyser la dernière frame reçue** : YOLO détecte les personnes une fois, EasyOCR lit une fois le torse de chaque personne, et les deux images (brute et annotée) affichent la même séquence. La réception continue pendant l'analyse, mais le script ne fait pas d'OCR continu et ne crée donc pas de file d'analyses retardées.

Avant de démarrer le test, arrête `detection_coureur.py` ou tout autre serveur qui utilise déjà le port 8765. Lance ensuite le script depuis le dossier du module :

```powershell
python test_easyocr_camera.py
```

Attends que les modèles soient indiqués comme prêts, puis connecte le S24 à l'adresse IP du PC sur le port 8765, avec le chemin `/camera`, comme pour le récepteur normal. Le premier chargement d'EasyOCR peut prendre du temps. Le temps d'initialisation est indiqué séparément du temps de chaque appel OCR.

Options utiles : `--cpu` force EasyOCR sur CPU ; `--gpu` demande un GPU CUDA compatible ; `--model`, `--device`, `--confidence` et `--imgsz` modifient la configuration YOLO ; `--host` et `--port` changent l'adresse d'écoute (à régler aussi dans l'application Android si le port change). Pour choisir le port standard, ne passe aucun argument.

