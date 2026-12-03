# VahanAI — AI-Based Indian Vehicle Number Plate Recognition System

A modular, portfolio-grade **Automatic Number Plate Recognition (ANPR)** system engineered for **Indian vehicle registration plates** using **YOLOv8 (Ultralytics)**, **OpenCV**, **EasyOCR**, **SQLite/SQLAlchemy**, **Plotly**, and **Streamlit**.

---

## Core Capabilities

- **Layered Clean Architecture:** Strict decoupling across detection (`src/detection`), preprocessing & video (`src/processing`), OCR & position-aware postprocessing (`src/ocr`), Indian CMVR structural validation (`src/validation`), transient tracking & consensus (`src/tracking`), persistence (`src/database`), orchestration (`src/services`), and Streamlit presentation (`ui/`).
- **Explicit Model Status (No Fake Fallbacks):** Loads configured plate detection weights once via `config/model.yaml` and surfaces explicit `weights_missing` / `generic_model_rejected` status rather than substituting generic COCO weights or fabricated predictions.
- **Multi-Variant Preprocessing & Pluggable OCR:** Preserves original plate crops alongside configurable OpenCV enhancements (bicubic upscaling, grayscale/LAB CLAHE, bilateral filtering, adaptive thresholding, 4-point contour perspective correction) and evaluates them via a single-load `EasyOCRReader` with multi-line reading-order sorting and template-constrained position-aware disambiguation.
- **Indian Registration Structural Validation:** Validates Standard State/UT (`SS RR [S|SS|SSS] N[NNN]`), Bharat (`BH`) series, Diplomatic (`CD`/`CC`/`UN`), and Defence candidate formats while storing `raw_ocr_text`, `recognized_text`, and non-destructive `corrected_text_manual` separately.
- **Video Recognition & Tracking Consensus:** Supports `.mp4`, `.avi`, and `.mov` uploads with configurable `frame_stride`, Ultralytics ByteTrack + pure-NumPy IoU fallback tracking, multi-frame weighted OCR consensus, duplicate DB suppression windows, live progress, and annotated `.mp4` download.
- **SQLite Persistence & Streamlit Dashboard:** Interactive Home KPIs & Plotly analytics (real DB data only), Image Recognition, Video Recognition, searchable Detection History with CSV export, and Settings/Retention management.
- **Security & Privacy:** Extension + magic-byte validation, file size/dimension limits, UUID internal storage paths, traversal guards, sanitized UI error handling, configurable retention purge, and zero personal/RTO owner lookups.

---

## Quick Start (Windows x64, Python 3.11)

### 1. Create & Activate Virtual Environment
```powershell
uv venv .venv --python 3.11
.\.venv\Scripts\Activate.ps1
```
*(Or `py -3.11 -m venv .venv` followed by `.\.venv\Scripts\Activate.ps1`.)*

### 2. Install Pinned Dependencies
- **CPU / Standard Windows Setup:**
  ```powershell
  uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt
  ```
- **NVIDIA CUDA GPU Setup (Optional):**
  Install matching CUDA PyTorch wheels before `requirements.txt`:
  ```powershell
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
  pip install -r requirements.txt
  ```

### 3. Configure Environment & Model Weights
```powershell
Copy-Item .env.example .env
```
Place your trained or open-licensed **license plate detection** `.pt` file under `models/` (for example, `models/yolo_plate_best.pt` or `models/yolo_plate_baseline.pt`) per [models/README.md](models/README.md).

### 4. Verify Environment & Run Automated Tests
```powershell
.\.venv\Scripts\python.exe scripts\verify_env.py
.\.venv\Scripts\python.exe -m pytest -v
```

### 5. Launch the Streamlit Dashboard
```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

---

## Dataset Preparation, Training & Evaluation

See [DATASET_GUIDE.md](docs/DATASET_GUIDE.md) and [MODEL_TRAINING.md](docs/MODEL_TRAINING.md):

```powershell
# 1. Validate, deduplicate, convert VOC->YOLO, and split without train/test leakage
.\.venv\Scripts\python.exe scripts\prepare_dataset.py --source datasets/raw --output datasets/license_plates --build-ocr-template

# 2. Fine-tune YOLOv8 and save best.pt, last.pt, config, and metrics
.\.venv\Scripts\python.exe scripts\train_detector.py --data datasets/license_plates/data.yaml --base-model yolov8n.pt --epochs 50 --promote-best

# 3. Evaluate detection (test split) + OCR (CER/WER/Exact) + E2E metrics
.\.venv\Scripts\python.exe scripts\evaluate_detector.py --weights models/yolo_plate_best.pt --data datasets/license_plates/data.yaml --ocr-csv datasets/ocr/annotations.csv
```

---

## Project Documentation

| Document | Contents |
| :--- | :--- |
| [docs/RESEARCH.md](docs/RESEARCH.md) | Reference repo audit, inaccessible repo disclosures, dataset/library research, license audit |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Layered architecture, Mermaid pipelines, database schema, security controls |
| [docs/DATASET_GUIDE.md](docs/DATASET_GUIDE.md) | Approved dataset sources, licenses, manual download instructions, anti-leakage rules |
| [docs/MODEL_TRAINING.md](docs/MODEL_TRAINING.md) | Reproducible preparation, fine-tuning, artifact promotion, and evaluation workflow |
| [docs/EVALUATION_REPORT.md](docs/EVALUATION_REPORT.md) | Hardware specifications and baseline vs. fine-tuned benchmark tables |
| [docs/API_AND_OUTPUTS.md](docs/API_AND_OUTPUTS.md) | Media input/output JSON contracts, confidence semantics, SQLite schema |
| [docs/TESTING.md](docs/TESTING.md) | Pytest coverage map, mocked vs. live integration scope, observed results |
| [docs/PHASE_PLAN.md](docs/PHASE_PLAN.md) | Phased 5-commit development roadmap |

---

## Screenshots

Live application screenshots captured after adding your plate weights and sample Indian vehicle media can be stored under `docs/screenshots/`.

---

## Privacy, Legal & Licensing Notice

- **Compliance Disclaimer:** Process only authorized images and videos. VahanAI performs structural Indian registration format validation only and does not implement facial recognition, driver identification, or unauthorized owner/RTO lookups. Do not deploy for law-enforcement or production security operations without independent validation and formal authorization.
- **License:** Distributed under the **GNU Affero General Public License v3.0 (AGPL-3.0)** in [LICENSE](LICENSE) for compatibility with **Ultralytics YOLOv8** (`AGPL-3.0`). See [docs/RESEARCH.md](docs/RESEARCH.md) for upstream component and dataset licenses.
