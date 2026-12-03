# MVP Specification, Setup Steps & Phased 5-Commit Roadmap

This document defines the exact **MVP vs. Extended Scope**, **Windows Python 3.11 setup instructions**, **Phase-by-Phase execution plan (Phases 0–6)**, **5 manual GitHub commits per phase**, and **Manual Action Stop Points** where you will configure tools, provide datasets/weights, or verify outputs before moving to the next step.

---

## 1. MVP Feature Scope Breakdown

### Core MVP (Completed by End of Phase 3)
- Local Python 3.11 virtual environment (`uv` or `venv`) with GPU detection & CPU fallback.
- Explicit YOLO license plate detector (`config/model.yaml`) with graceful `WEIGHTS_MISSING` error handling (no silent COCO fallback).
- OpenCV image loading, input validation, bounding-box cropping, and multi-variant preprocessing (preserving raw crop).
- EasyOCR reader loaded once, alphanumeric allowlist, multi-line merging, and position-aware normalization preserving `raw_ocr_text`.
- Indian registration structural validator (Standard State/UT `SS RR [S|SS|SSS] NNNN`, `BH` series, Diplomatic `CD/CC/UN`, Defence candidate) without unauthorized owner lookups.
- Separate confidence metrics (`detection_confidence`, `ocr_confidence`, `validation_status`, heuristic quality indicator) + manual review statuses (`Pending Review`, `Verified`, `Rejected`, `Needs Correction`).
- SQLite + SQLAlchemy persistence (`Detection`, `Vehicle`, `ProcessingLog`, `ModelMetadata`) with duplicate detection, parameterized queries, and configurable retention.
- Streamlit Dashboard: Home KPIs (real DB data + Plotly), Image Recognition page, Detection History (search/filter/sort/CSV export), Settings page.
- Security controls: extension + magic-byte validation, file size caps, UUID internal storage, sanitized error handling.
- Pytest unit & conditional integration tests.

### Extended MVP — Video & Optimization (Completed in Phases 4–6)
- **Phase 4 (Video):** MP4/AVI/MOV decoding, configurable frame sampling (`frame_stride`), ByteTrack transient tracking (`lapx`) with pure-IoU fallback, multi-frame OCR consensus voting, duplicate DB suppression window, browser-safe annotated video generation & download.
- **Phase 5 (Optimization):** `prepare_dataset.py` (dedup, leakage checks, corruption scan), `train_detector.py` (YOLOv8 fine-tuning), `evaluate_detector.py` (mAP@50, mAP@50-95, P/R/F1, CER, WER, Exact Plate Rate, FPS), baseline vs. fine-tuned comparison report.
- **Phase 6 (Quality & Release):** Full test coverage, hardened error paths, reproducible `README.md` + `docs/MODEL_TRAINING.md`, `docs/API_AND_OUTPUTS.md`, `docs/TESTING.md`, actual output screenshots, and final model evaluation report.

---

## 2. Dependency & Compatibility Strategy (Windows + Python 3.11)

Verified environment on this machine:
- **OS:** Windows x64 (`AMD64`, 18 logical processors)
- **Python:** `3.11.17` (managed via `uv 0.13.1`)
- **Git:** `2.56.1.windows.1`

### Key Compatibility Pinning Rules (For `requirements.txt` in Phase 1)
1. **Pin `numpy>=1.26.4,<2.0.0`:** EasyOCR `1.7.x` and associated compiled Windows extensions can break under NumPy `2.x` C-API changes. Keeping NumPy on `1.26.4` ensures clean interoperability across `torch`, `ultralytics`, `easyocr`, `opencv-python`, `pandas`, and `streamlit`.
2. **Install PyTorch before Ultralytics/EasyOCR:** Prevents `pip` from pulling a CPU-only wheel if an NVIDIA CUDA GPU is present.
3. **Include `lapx` explicitly:** Required by Ultralytics `bytetrack.yaml` tracking on Windows Python 3.11.
4. **Core Stack:** `ultralytics`, `torch`, `torchvision`, `easyocr`, `opencv-python`, `streamlit`, `sqlalchemy`, `pandas`, `numpy<2`, `pillow`, `plotly`, `pytest`, `python-dotenv`, `pyyaml`, `lapx`. *(Exact pinned versions will be verified by live resolution during Phase 1 venv setup.)*

### Hardware Requirements
- **Minimum (CPU Fallback):** Windows 10/11 x64, 4+ CPU cores, 8 GB RAM (16 GB recommended), ~5 GB free disk space. Suitable for MVP image inference and short sampled videos (`yolov8n`).
- **Recommended (GPU Acceleration):** NVIDIA GPU with >= 4–6 GB VRAM (RTX 3050 / GTX 1650 or higher) + CUDA 11.8/12.1 drivers, 16 GB RAM, 15+ GB free disk space (for datasets + YOLOv8 fine-tuning in Phase 5).

---

## 3. Phase-by-Phase Plan (5 Manual Commits Per Phase)

> [!TIP]
> Each phase below contains **5 logical commits** so you can review, test, and commit manually to GitHub step by step. At the end of each phase (or before manual setup steps), I will pause and hand over exact manual instructions to you.

---

### PHASE 0: Research, Architecture & Project Blueprint (Current Phase)
**Goal:** Complete technical discovery, license audit, architecture design, dataset planning, and phased commit roadmap before writing source code.

**5 Manual GitHub Commits for Phase 0:**
1. **`docs(init): initialize repository ignore rules and license plan`**
   - Files: `.gitignore` (to be added in Step 1 of Phase 1 or right now after approval), `LICENSE` (AGPL-3.0 compatible notice — user confirms license choice).
   - *Note: Currently only `docs/` files are generated; commit 1 can initialize Git + `.gitignore` manually or combine with Phase 1.*
   - Actually, for the 4 docs created right now in Phase 0, you can organize Phase 0 commits as:
     1. `chore(git): initialize repository and add .gitignore for python, models, datasets, and outputs`
     2. `docs(research): add Phase 0 ANPR repository, dataset, and license research report` (`docs/RESEARCH.md`)
     3. `docs(arch): add layered system architecture, schema, and security design` (`docs/ARCHITECTURE.md`)
     4. `docs(dataset): add detection and OCR dataset guide with anti-leakage rules` (`docs/DATASET_GUIDE.md`)
     5. `docs(plan): add MVP specification and 5-commit phased execution roadmap` (`docs/PHASE_PLAN.md`)

**STOP — MANUAL USER ACTIONS REQUIRED AFTER PHASE 0:**
1. **Review & Approve Assumptions** listed in Section 4 below (especially GPU vs. CPU preference, `LICENSE` selection compatible with AGPL-3.0, and where you will source initial plate weights).
2. **Initialize Git & Remote Repository** (if not yet connected):
   ```powershell
   git init
   git branch -M main
   git remote add origin <YOUR_GITHUB_REPO_URL>
   ```
3. **Check GPU / CUDA Availability on Windows:**
   - Open normal PowerShell / Terminal outside sandbox and check if you have an NVIDIA GPU (`nvidia-smi`). Tell me the output so I configure PyTorch CUDA vs. CPU setup instructions accurately in Phase 1!
4. **Make your 5 Phase 0 commits manually** once we finalize `.gitignore` (or reply with approval so we scaffold `.gitignore` / Phase 1 setup first).

---

### PHASE 1: Environment Setup, Configuration & Core Scaffolding
**Goal:** Set up Python 3.11 virtual environment, verify `torch`, `ultralytics`, `cv2`, `easyocr`, `streamlit`, externalize configs, and scaffold logging & file security utilities.

**5 Manual GitHub Commits for Phase 1:**
1. `chore(env): add pinned requirements.txt and .env.example for Python 3.11 Windows setup`
   - Files: `requirements.txt`, `.env.example`, `.gitignore`
2. `chore(config): add model.yaml and settings.yaml external configuration files`
   - Files: `config/model.yaml`, `config/settings.yaml`, `models/README.md`, `datasets/README.md`
3. `feat(utils): implement structured logging and secure file validation utilities`
   - Files: `src/utils/__init__.py`, `src/utils/logger.py`, `src/utils/file_utils.py`
4. `test(utils): add unit tests for file magic-byte validation, path safety, and config loading`
   - Files: `tests/test_utils.py`
5. `docs(setup): add environment verification smoke script and Phase 1 README setup guide`
   - Files: `scripts/verify_env.py`, `README.md` (initial setup section)

**Verification before Commit 5:** `pytest tests/test_utils.py` passes + `python scripts/verify_env.py` confirms OpenCV, PyTorch (CPU/CUDA), Ultralytics, EasyOCR, and Streamlit imports succeed.

**STOP — MANUAL USER ACTIONS REQUIRED DURING/AFTER PHASE 1:**
1. Create & activate the Python 3.11 `.venv` locally and install dependencies (especially PyTorch CUDA/CPU wheel with your network connection).
2. Copy `.env.example` to `.env` and adjust local paths/retention settings if desired.
3. Verify GPU/CPU output from `scripts/verify_env.py`.
4. Commit the 5 Phase 1 changes manually to GitHub.

---

### PHASE 2: MVP Image Recognition Pipeline
**Goal:** Load custom YOLO plate weights safely, crop plates, apply multi-stage OpenCV preprocessing, extract text with EasyOCR, and validate Indian registration formats.

**5 Manual GitHub Commits for Phase 2:**
1. `feat(detection): implement explicit YOLO model loader and plate detector`
   - Files: `src/detection/__init__.py`, `src/detection/model_loader.py`, `src/detection/detector.py`
2. `feat(processing): implement image validation, safe plate cropping, and configurable OpenCV enhancements`
   - Files: `src/processing/__init__.py`, `src/processing/image_processor.py`
3. `feat(ocr): implement single-load EasyOCR reader interface and position-aware postprocessor`
   - Files: `src/ocr/__init__.py`, `src/ocr/reader.py`, `src/ocr/postprocessor.py`
4. `feat(validation): implement Indian CMVR registration format validator and confidence evaluation`
   - Files: `src/validation/__init__.py`, `src/validation/plate_validator.py`
5. `test(mvp-core): add unit tests for detection, preprocessing, OCR normalization, and Indian plate validation`
   - Files: `tests/test_detection.py`, `tests/test_processing.py`, `tests/test_ocr.py`, `tests/test_validation.py`

**STOP — MANUAL USER ACTIONS REQUIRED BEFORE/AFTER PHASE 2:**
1. **Provide Baseline Plate Weights:** Download a real plate-detection `.pt` weight file (e.g., open-licensed Roboflow/HuggingFace YOLOv8 plate detector such as `yasirfaizahmed/license-plate-object-detection` -> `models/yolo_plate_baseline.pt`) and set its path in `config/model.yaml`. *(I will NOT substitute generic COCO `yolov8n.pt`.)*
2. **Provide 3–5 Real Sample Indian Vehicle Images** (e.g., placed in `datasets/samples/`) so integration tests run real inference without hardcoded predictions.
3. Run `pytest` and commit the 5 Phase 2 commits manually.

---

### PHASE 3: SQLite Database, Orchestration Service & Streamlit MVP Dashboard
**Goal:** Persist detections, vehicles, processing logs, and model metadata in SQLite; wire end-to-end `RecognitionService`; launch functional multi-page Streamlit dashboard (Image MVP + History + Settings + Home KPIs).

**5 Manual GitHub Commits for Phase 3:**
1. `feat(db): implement SQLAlchemy ORM models, engine setup, and parameterized repository`
   - Files: `src/database/__init__.py`, `src/database/models.py`, `src/database/connection.py`, `src/database/repository.py`
2. `feat(service): implement RecognitionService image orchestration, duplicate checks, and stage logging`
   - Files: `src/services/__init__.py`, `src/services/recognition_service.py`
3. `feat(ui): build Streamlit app shell, Home KPI dashboard, and Image Recognition page`
   - Files: `app.py`, `ui/__init__.py`, `ui/dashboard.py`, `ui/image_page.py`
4. `feat(ui): add Detection History search/CSV export and Settings/Review management pages`
   - Files: `ui/history_page.py`, `ui/settings_page.py`
5. `test(db-integration): add database, duplicate suppression, CSV export, and image integration tests`
   - Files: `tests/test_database.py`, `tests/test_integration.py`

**STOP — MANUAL USER ACTIONS REQUIRED AFTER PHASE 3:**
1. Launch `streamlit run app.py` locally, upload your real Indian vehicle test images, inspect bounding boxes, crops, separate confidences, manual review updates, and CSV export.
2. Verify Core MVP acceptance criteria pass on real images and commit the 5 Phase 3 commits manually.

---

### PHASE 4: Extended MVP — Video Processing & Multi-Frame Tracking
**Goal:** Add MP4/AVI/MOV video ingestion, frame sampling, ByteTrack (`lapx`) + IoU fallback tracking, multi-frame OCR consensus voting, duplicate DB suppression, and Streamlit Video Recognition UI.

**5 Manual GitHub Commits for Phase 4:**
1. `feat(tracking): implement ByteTrack wrapper, IoU fallback tracker, and multi-frame OCR consensus`
   - Files: `src/tracking/__init__.py`, `src/tracking/vehicle_tracker.py`
2. `feat(video): implement OpenCV video processor with frame sampling and browser-safe codec fallback`
   - Files: `src/processing/video_processor.py`
3. `feat(service): integrate video recognition pipeline and duplicate suppression window into RecognitionService`
   - Files: `src/services/recognition_service.py` (video method)
4. `feat(ui): build Video Recognition page with live progress, annotated playback, and download`
   - Files: `ui/video_page.py`, `app.py` (enable video page)
5. `test(video): add unit and integration tests for frame extraction, tracking consensus, and video errors`
   - Files: `tests/test_video.py`, `tests/test_tracking.py`

**STOP — MANUAL USER ACTIONS REQUIRED BEFORE/AFTER PHASE 4:**
1. **Provide 1–2 Short Authorized Test Videos** (`.mp4` or `.avi`, e.g., 5–15 seconds of Indian vehicle traffic/parking) in `datasets/samples/`.
2. Test video upload, playback/download in Streamlit, inspect `vehicles` & `detections` tables for zero duplicate floods, and commit the 5 Phase 4 commits manually.

---

### PHASE 5: Dataset Pipeline, Model Fine-Tuning & Benchmark Evaluation
**Goal:** Build data quality & anti-leakage pipeline, prepare Indian detection & OCR datasets, fine-tune YOLOv8 on Indian plates, and measure true detection (mAP/P/R/F1) and OCR (CER/WER/Exact Rate) metrics on independent test sets.

**5 Manual GitHub Commits for Phase 5:**
1. `feat(dataset): implement prepare_dataset.py with duplicate, corruption, bbox, and leakage checks`
   - Files: `scripts/prepare_dataset.py`, `tests/test_dataset_prep.py`
2. `feat(train): implement train_detector.py for reproducible YOLOv8 fine-tuning and artifact saving`
   - Files: `scripts/train_detector.py`
3. `feat(eval): implement evaluate_detector.py for separate detection mAP and OCR CER/WER reporting`
   - Files: `scripts/evaluate_detector.py`
4. `perf(ocr): tune preprocessing variant selection and benchmark baseline vs fine-tuned weights`
   - Files: `config/settings.yaml`, `config/model.yaml` (updated benchmark defaults)
5. `docs(training): add MODEL_TRAINING.md and real evaluation benchmark report`
   - Files: `docs/MODEL_TRAINING.md`, `docs/EVALUATION_REPORT.md`

**STOP — MANUAL USER ACTIONS REQUIRED BEFORE/DURING PHASE 5:**
1. **Download Detection Dataset Manually** (e.g., DataCluster Labs Indian Number Plates dataset + optionally Roboflow LPR) into `datasets/raw/` per `docs/DATASET_GUIDE.md`.
2. **Prepare/Verify OCR Test Crops (`datasets/ocr/annotations.csv`)** — label ~50–100 cropped Indian plates (single-line + double-line) if the detection download lacks verified OCR strings.
3. **Run Training Locally (or on GPU/Colab)** if CPU training is slow, place resulting `best.pt` into `models/`, and run `evaluate_detector.py` so real metrics are recorded.
4. Commit the 5 Phase 5 commits manually.

---

### PHASE 6: Hardening, Documentation Polish & Release Readiness
**Goal:** Finalize exception handling, verify security/retention controls, complete technical docs (`API_AND_OUTPUTS.md`, `TESTING.md`, `README.md`), capture real UI screenshots, and pass full regression suite.

**5 Manual GitHub Commits for Phase 6:**
1. `fix(hardening): tighten input validation, error sanitization, and resource cleanup across services`
   - Files: targeted refinements in `src/` & `ui/`
2. `test(regression): expand edge-case tests for missing weights, corrupt media, empty OCR, and DB errors`
   - Files: `tests/` updates
3. `docs(api): add API_AND_OUTPUTS.md and TESTING.md documenting schemas, contracts, and test results`
   - Files: `docs/API_AND_OUTPUTS.md`, `docs/TESTING.md`
4. `docs(readme): finalize reproducible installation, execution instructions, and screenshots`
   - Files: `README.md`, `docs/screenshots/` (actual app screenshots)
5. `chore(release): final verification tag, license check, and release checklist`
   - Files: `LICENSE`, `CHANGELOG.md` (or release verification check)

---

## 4. Assumptions Requiring User Approval Before Phase 1

Please confirm or adjust these assumptions before we begin Phase 1:

1. **License Choice:** Because Ultralytics YOLOv8 uses **AGPL-3.0**, I recommend using **AGPL-3.0** (or explicitly documenting AGPL-3.0 obligations alongside your chosen repo license) in `LICENSE`. Do you approve AGPL-3.0 for this portfolio project?
2. **Python Environment Tooling:** Your machine already has `uv 0.13.1` and `Python 3.11.17` installed. Should Phase 1 standardize on `uv venv .venv --python 3.11` (generating standard `venv` compatible with `pip` too)?
3. **Hardware / GPU Status:** `nvidia-smi` was not found in the sandbox PATH. Please check locally whether you have an NVIDIA GPU + CUDA installed or whether we should target **CPU-first** (or dual CUDA/CPU install instructions) for local runs.
4. **Initial Phase 2 Model Weights:** Since we must NOT substitute generic COCO `yolov8n.pt` for plate detection, are you comfortable manually downloading an open-licensed pretrained YOLOv8 plate detector `.pt` (e.g., `yasirfaizahmed/license-plate-object-detection`, Apache-2.0) for Phase 2–4 MVP testing, and then fine-tuning on Indian plates in Phase 5?
5. **Phase 0 Git Setup:** Would you like me to create `.gitignore` right away when Phase 1 begins (or now) before you run your first manual Git commits, and do you approve the 5-commits-per-phase structure?
