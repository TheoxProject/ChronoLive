# AGENTS.md

ChronoLive: cycling race timing & live results web app (Flask + SQLite) plus a standalone finish-line detection module (`detection/`).

## Commands
- **Install core:** `python -m pip install -r requirements.txt`
- **Install detection (optional):** `python -m pip install -r detection/requirements.txt`
- **Run web app:** `python app.py` (optional env: `CHRONOLIVE_PUBLIC_URL`)
- **Run detection:** `python detection/detection_coureur.py`
- **Test core architecture:** `python -m unittest discover -s tests -v`
- **Test detection:** `python -m pytest detection/tests -q` (uses fake YOLO/OCR; no GPU or camera needed)
- **Flask smoke check:** `python -c "import app; print(sorted(app.app.blueprints.keys()))"`

## Non-Obvious Architecture & Invariants
- **Core + optional module registry (`core/`):** `core/registry.py` (`ModuleRegistry`) always loads required core modules (`dashboard`, `inscription`, `chronometrage`, `resultats`, `controle`) and auto-discovers optional `MODULE_SPEC` modules under `modules/` (disableable at boot via `CHRONOLIVE_DISABLED_MODULES` or hot-toggled from `/controle` with local persistence in gitignored `modules_state.json`); `core/events.py` (`EventBus`) decouples core notifications (e.g., `"ranking_updated"`) from optional listeners with owner-based filtering, and `auto_timing` capability controls the chronometrage UI switch.
- **Two decoupled processes:** `app.py` (Flask) and `detection/` (WebSocket + YOLO/OpenVINO + EasyOCR + Tkinter) run independently; `detection/` does not write to SQLite yet.
- **Dual-port isolation (`app.py:proteger_routes`):** `PORT_PRIVE` (`5001`, `127.0.0.1`) serves operator pages; `PORT_PUBLIC` (`5000`, `0.0.0.0`, exposed via Tailscale Funnel) serves ONLY `ENDPOINTS_PUBLICS` (`classement_live.*` + SSE).
- **One SQLite DB per race:** Stored in gitignored `courses/*.db`, bound once at startup via `database.initialiser_base()`. Models (`Course`, `Coureur`, `Arrivee`) have no `course_id`; changing races requires restarting `app.py`.
- **Android camera protocol (`detection/camera_receiver.py`):** WebSocket `ws://0.0.0.0:8765/camera`, binary frames `b"CL" + <1-byte rotation> + <JPEG>`. Do not alter without updating the Android sender.
- **Local AI models:** Place YOLO `.pt` / `*_openvino_model/` exports in gitignored `detection/models/` (auto-discovered by `detection/config_detection.py:resolve_model_path()`, override via `CHRONOLIVE_YOLO_MODEL`).
- **Memory & non-blocking pipeline (`detection/`):** Network reception and Tkinter preview must never block on YOLO/OCR; burst buffer is capped at 512 MiB with 8 MiB headroom.

## Conventions & Workflow
- **Language:** Write all new code (identifiers, comments, docstrings) in **English**; keep everything **user-facing** (HTML UI, CLI messages, exports, user docs) in **French**.
- **Future auto-timing bridge:** Target the designated entry point in `modules/chronometrage.py`; keep manual timing fallback intact.
- **GitHub workflow:** Develop every new feature or significant change via commits on a dedicated branch (e.g., `feat/<name>`, `fix/<name>`) — never develop new features directly on `main`.
- **AI identity & commits:** Act as **Nyx**, the user's AI developer, and explicitly attribute AI commits (e.g., `Co-authored-by: Nyx (AI Developer) <nyx@ai.local>`).

## Hard Boundaries
- **Explicit approval before edits:** Never start editing files, modifying repository state, or applying code/config changes without the user's explicit approval first.
- **Never commit:** `*.pt`, `*.onnx`, `*_openvino_model/`, `detection/models/`, `*.db`, `*.sqlite*`, `modules_state.json`, or `kernel.errors.txt`.
- **Never import** `ultralytics`, `easyocr`, or OpenVINO inside `app.py` or `modules/` (core app must start cleanly with only root `requirements.txt`).
- **Never hardcode** personal hostnames, Tailscale URLs, IPs, or secrets — use env vars (`CHRONOLIVE_*`).
- **Never expose** operator or write routes on `PORT_PUBLIC` (`5000`).
- **Always verify** with `pytest detection/tests -q` (for `detection/` edits) and the Flask smoke check + `git status` before committing.
