# ChronoLive — module autonome de détection de personnes et lecture de dossards

Ce prototype est exécuté séparément du serveur Flask ChronoLive. Il ne modifie ni le chronométrage existant, ni SQLite, ni le classement live.

## Architecture

- `camera_receiver.py` : serveur WebSocket compatible avec le protocole Camera2 existant ; séquence locale, heure de réception, mesures et attente configurable de reconnexion.
- `buffer_frames.py` : prébuffer circulaire de deux secondes et conservation des JPEG pendant le burst, jusqu'à une limite de 512 MiB.
- `traitement_images.py` : décodage/rotation, extraction heuristique du torse, lecture OCR numérique et annotation des personnes.
- `apercu_pc.py` : image initiale et image annotée de la même séquence, avec métriques de réception, YOLO, OCR, latence et mémoire.
- `config_detection.py` : réseau, cadence, seuils YOLO/OCR, stabilisation des lectures, taille mémoire et délai maximal de reconnexion.
- `detection_coureur.py` : orchestration, détection YOLO des personnes, suivi Track ID, stabilisation du dossard et états surveillance/burst.

## Principe de lecture des dossards

1. Le modèle YOLO existant détecte les personnes (classe COCO `person`, classe 0) et fournit un Track ID quand le suivi en produit un.
2. Pour chaque personne détectée, le programme extrait la zone du torse (marges horizontales de 10 %, de 20 à 75 % de la hauteur de la personne) et l'agrandit ×2, comme dans le module historique.
3. EasyOCR, limité aux chiffres, propose une lecture numérique. Les lectures par Track ID sont stabilisées par vote sur plusieurs observations.
4. Une lecture provisoire est affichée en orange (`DOSSARD ? 123`) ; un numéro répété de façon cohérente est affiché en vert (`DOSSARD 123`). Si aucun chiffre fiable n'est lu, l'image indique `DOSSARD NON LU`.

**Limite actuelle :** cette version ne détecte pas encore les contours exacts du dossard par un modèle spécialisé. Elle effectue l'OCR dans une région heuristique du torse ; le texte d'un maillot ou un autre numéro imprimé peut donc être confondu avec le dossard. Les résultats doivent être évalués sur des images réelles de la course avant de les considérer comme une identification fiable. Un modèle de localisation des dossards entraîné/validé sur des vues cyclistes pourra ensuite remplacer la zone heuristique sans changer le reste de l'architecture.

Pour limiter son coût, l'OCR est lancé sur chaque personne suivie une fois toutes les cinq frames réellement analysées (configurable). La première lecture d'un Track ID est immédiate, puis les lectures suivantes sont espacées de cinq frames. Les frames intermédiaires continuent d'être traitées par YOLO et n'ajoutent pas de votes OCR artificiels. L'OCR hérite des paramètres historiques (`allowlist` chiffres, `decoder=greedy`, `batch_size=1`, `workers=0`, `text_threshold=0.5`, `low_text=0.3`, `link_threshold=0.3`, `min_size=10`, `mag_ratio=1.0`). La stabilisation utilise jusqu'à 15 lectures OCR, au moins 3 votes et une confiance moyenne minimale de 0,50. La télémétrie conserve le temps du dernier appel OCR réellement exécuté et compte les frames qui ont requis de l'OCR. La réception réseau et l'aperçu restent indépendants du calcul OCR.

## Compatibilité Android

Le protocole actuel est conservé sans modification :

`b"CL" + rotation_sur_un_octet + JPEG`

Le serveur écoute par défaut sur `ws://0.0.0.0:8765/camera`. Le port doit être autorisé dans le pare-feu Windows. Un seul téléphone/capteur est accepté à la fois.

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

Lancer depuis la racine du dépôt ou depuis le dossier `detection/` :

```powershell
python detection/detection_coureur.py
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
| `CHRONOLIVE_BIB_OCR_GPU` | `0` | Utiliser EasyOCR sur GPU CUDA si supporté |
| `CHRONOLIVE_BIB_OCR_INTERVAL_FRAMES` | `5` | Lance l'OCR une fois toutes les N frames traitées par Track ID |
| `CHRONOLIVE_BIB_OCR_MIN_CONFIDENCE` | `0.35` | Confiance OCR minimale d'un candidat |
| `CHRONOLIVE_BIB_OCR_STABLE_CONFIDENCE` | `0.50` | Confiance moyenne minimale pour confirmer un numéro |
| `CHRONOLIVE_BIB_MIN_DIGITS` | `1` | Nombre minimal de chiffres acceptés |
| `CHRONOLIVE_BIB_MAX_DIGITS` | `4` | Nombre maximal de chiffres acceptés |
| `CHRONOLIVE_BIB_STABILITY_WINDOW` | `15` | Nombre maximal de lectures OCR récentes par Track ID |
| `CHRONOLIVE_BIB_STABILITY_MIN_VOTES` | `3` | Nombre de votes concordants nécessaires pour stabiliser |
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

