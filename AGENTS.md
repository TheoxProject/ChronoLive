# AGENTS.md

ChronoLive: cycling race timing & live results web app (Flask + SQLite) plus an optional finish-line bib capture & commissaire review package (`vision/`).

## Commands
- **Install core:** `python -m pip install -r requirements.txt`
- **Install vision CPU (optional):** `python -m pip install -r requirements-vision-cpu.txt`
- **Install vision CUDA (optional, separate venv):** `python -m pip install -r requirements-vision-cuda.txt`
- **Run web app:** `python app.py` (optional env: `CHRONOLIVE_PUBLIC_URL`)
- **Test core architecture:** `python -m unittest discover -s tests -p "test_modular_architecture.py" -v`
- **Test vision & integration:** `python -m pytest tests/test_vision_pipeline_offline.py tests/test_vision_chronolive_integration.py -v` (100% offline CPU; fake YOLO/OCR; zero downloads)
- **Flask smoke check:** `python -c "import app; print(sorted(app.app.blueprints.keys()))"`

## Non-Obvious Architecture & Invariants
- **Core + optional module registry (`core/`):** `core/registry.py` (`ModuleRegistry`) always loads required core modules (`dashboard`, `inscription`, `chronometrage`, `resultats`, `controle`) and auto-discovers optional `MODULE_SPEC` modules under `modules/` (disableable at boot via `CHRONOLIVE_DISABLED_MODULES` or hot-toggled from `/controle` with local persistence in gitignored `modules_state.json`); `core/events.py` (`EventBus`) decouples core notifications (e.g., `"ranking_updated"`) from optional listeners with owner-based filtering, and `auto_timing` capability controls the chronometrage UI switch.
- **Strictly lazy vision package (`vision/`):** `vision/` ports the benchmarked bib capture pipeline (`yolo26n_openvino` / `rfdetr_nano` + `ByteTrackTracker` + `SharpnessGate` + `rapidocr_openvino` / `parseq_tiny` + `TrackConsensus`). Core Flask startup (`app.py`, `modules/detection_live.py`) must NEVER import `torch`, `ultralytics`, `rfdetr`, `openvino`, `onnxruntime`, `rapidocr`, `cv2`, `numpy`, `scipy`, or `websockets`.
- **Dual-port isolation (`app.py:proteger_routes`):** `PORT_PRIVE` (`5001`, `127.0.0.1`) serves operator pages; `PORT_PUBLIC` (`5000`, `0.0.0.0`, exposed via Tailscale Funnel) serves ONLY `ENDPOINTS_PUBLICS` (`classement_live.*` + SSE).
- **One SQLite DB per race:** Stored in gitignored `courses/*.db`, bound once at startup via `database.initialiser_base()`. Vision adds `vision_settings` and `vision_detections` tables (zero changes to `courses`/`coureurs`/`arrivees`) and persists top-5 crop JPEGs under gitignored `courses/vision_crops/`.
- **Android camera protocol (`vision/sources.py`):** WebSocket `ws://0.0.0.0:8765/camera`, binary frames `b"CL" + <1-byte rotation> + <JPEG>`. Do not alter without updating the Android sender.
- **Local AI models:** Place YOLO `.pt` / `*_openvino_model/` exports in gitignored `detection/models/` (auto-discovered by `vision/availability.py:find_weights_dir()`, override via `CHRONOLIVE_VISION_WEIGHTS_DIR`).
- **Dependency hygiene:** Never install `paddlepaddle` / `paddlepaddle-gpu`. Never install `onnxruntime` and `onnxruntime-gpu` in the same venv. Keep `RapidOCRBackend` recognition-only (`use_det=False, use_cls=False, use_rec=True`) and `PARSeqBackend` with true `-inf` logit masking.

## Conventions & Workflow
- **Language:** Write all new code (identifiers, comments, docstrings) in **English**; keep everything **user-facing** (HTML UI, CLI messages, exports, user docs) in **French**.
- **Auto-timing bridge:** `modules/chronometrage.py:enregistrer_arrivee_auto()` delegates to `traiter_arrivee()`; manual timing fallback always stays intact.
- **GitHub workflow:** Develop every new feature or significant change via commits on a dedicated branch (e.g., `feat/<name>`, `fix/<name>`) — never develop new features directly on `main`.
- **AI identity & commits:** Act as **Nyx**, the user's AI developer, and explicitly attribute AI commits (e.g., `Co-authored-by: Nyx (AI Developer) <nyx@ai.local>`).

## Hard Boundaries
- **Explicit approval before edits:** Never start editing files, modifying repository state, or applying code/config changes without the user's explicit approval first.
- **Never commit:** `*.pt`, `*.onnx`, `*_openvino_model/`, `detection/models/`, `vision/models/`, `weights/`, `courses/vision_crops/`, `*.db`, `*.sqlite*`, `modules_state.json`, or `kernel.errors.txt`.
- **Never import** `ultralytics`, `rfdetr`, `torch`, `openvino`, `onnxruntime`, `rapidocr`, `cv2`, `numpy`, or `scipy` at Flask startup (`app.py` or `modules/`).
- **Never hardcode** personal hostnames, Tailscale URLs, IPs, or secrets — use env vars (`CHRONOLIVE_*`).
- **Never expose** operator or write routes on `PORT_PUBLIC` (`5000`).
- **Always verify** with `pytest tests/test_vision_pipeline_offline.py tests/test_vision_chronolive_integration.py -v`, `unittest`, and the Flask smoke check + `git status` before committing.
