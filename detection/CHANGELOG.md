# ChronoLive Detection — changements

## v2 — Lecture des dossards

- Retrait de la classification HSV de la couleur du maillot.
- Ajout de la lecture OCR numérique sur une région centrale du torse, avec EasyOCR.
- Ajout d'un historique de lectures par Track ID pour afficher un candidat provisoire ou un numéro stabilisé après plusieurs observations.
- L'aperçu montre le numéro estimé, la confiance OCR et conserve la frame brute côte à côte avec la frame annotée.
- Ajout du temps OCR et du compteur d'erreurs OCR dans les métriques.
- Application du délai maximal de reconnexion configuré pendant un burst. Une reconnexion à temps reprend le burst ; une expiration arrête l'ajout d'images et conduit à une clôture incomplète.
- Pas d'écriture sur disque ; pas de modification du protocole Android, de Flask, de SQLite ou du chronométrage.

## Limites

- Les tests utilisent un faux OCR ; la précision réelle doit être évaluée sur des images de cyclistes.
- La zone du dossard est approximée par une région du torse. Un détecteur de dossard dédié n'est pas fourni dans cette archive.
- Le modèle YOLO/OpenVINO existant reste externe et doit être présent sur le PC d'exécution.


## Réutilisation de la logique OCR historique

- Cadencement OCR à une lecture toutes les 5 frames traitées par Track ID, configurable via `CHRONOLIVE_BIB_OCR_INTERVAL_FRAMES`.
- Reprise de la ROI historique (torse, 10 % de marge horizontale, 20–75 % de la hauteur de personne), agrandissement ×2 et paramètres EasyOCR numériques (`allowlist`, `decoder=greedy`, `batch_size=1`, `workers=0`, seuils historiques).
- Stabilisation inspirée du module historique : fenêtre de 15 lectures, au moins 3 votes et confiance moyenne minimale de 0,50. Les frames sans appel OCR ne créent pas de vote.
- Longueur maximale par défaut ramenée à 4 chiffres.


## Mise à jour — Réutilisation du pipeline OCR historique

- Remplacement du traitement OCR à chaque frame par une cadence configurable : première lecture à l'apparition du Track ID, puis toutes les 5 frames traitées.
- Reprise des seuils et de la logique du module historique : confiance de lecture `0.35`, confiance moyenne de stabilisation `0.50`, minimum 3 votes, historique de 15 lectures et longueur maximale de 4 chiffres.
- Reprise de la zone de torse et du redimensionnement ×2 ainsi que des paramètres EasyOCR (`allowlist` numérique, `decoder=greedy`, `batch_size=1`, `workers=0` et seuils associés).
- Les frames sans OCR n'ajoutent pas de vote. La télémétrie conserve le temps du dernier appel OCR et compte les frames qui en ont exécuté un.
- Tests ajoutés pour vérifier la cadence effective, les paramètres OCR et le maintien de la dernière mesure.

## Outil ponctuel de test OCR

- Ajout de `test_easyocr_frame.py` pour tester une frame isolée avec détection de personnes YOLO puis OCR du torse.
- Affichage Tkinter/Pillow côte à côte de la frame brute et de la frame annotée, y compris les numéros OCR et leur confiance.
- Mesure séparée du temps de chargement YOLO, de l'inférence YOLO, de l'initialisation d'EasyOCR et des appels OCR.
- Option `--bbox` pour isoler EasyOCR en sautant l'inférence YOLO ; option `--save` pour enregistrer la frame annotée.
- Test unitaire sur faux modèle et faux OCR ; aucun réseau, caméra live ni modèle réel requis pour ces tests.

## Test EasyOCR en direct depuis le S24

- Ajout de `test_easyocr_camera.py`, un outil de test autonome qui écoute le protocole WebSocket Camera2 existant.
- L'aperçu du flux reste indépendant du calcul ; l'utilisateur choisit une seule frame à analyser via l'interface.
- YOLO détecte les personnes sur la frame capturée puis EasyOCR tente de lire leur dossard. Les temps d'inférence, par appel OCR et total sont affichés séparément.
- Le résultat annoté et la frame originale correspondent au même numéro de séquence.
- Ajout de tests unitaires du pipeline live avec modèle et OCR simulés.

