# VahanAI — Indian Vehicle Number Plate Recognition System

A modular, portfolio-grade Automatic Number Plate Recognition (ANPR) application designed for Indian vehicle registration plates using **YOLOv8**, **OpenCV**, **EasyOCR**, **SQLite/SQLAlchemy**, and **Streamlit**.

> **Current Status:** Phase 1 — Environment Setup, Externalized Configuration, and Core Security/Utility Layer.

---

## Key Engineering Principles

- **Real Inference Only:** No fabricated predictions, hardcoded registration strings, or silent fallback to COCO object detection weights when plate weights are missing.
- **Layered Architecture:** Strict separation across detection, image/video processing, OCR, Indian CMVR structural validation, tracking, SQLite persistence, and Streamlit presentation.
- **Privacy & Security:** Extension + magic-byte upload validation, configurable file size limits, UUID internal filenames, path traversal guards, local retention cleanup, and structural format validation only (no unauthorized owner/RTO lookups).

---

## Environment Setup (Windows x64, Python 3.11)

### 1. Create and Activate Virtual Environment
Using `uv` (recommended):
```powershell
uv venv .venv --python 3.11
.\.venv\Scripts\Activate.ps1
```
Or using standard Python 3.11:
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install Pinned Dependencies
- **CPU / Standard Windows Setup:**
  ```powershell
  uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt
  # or: pip install -r requirements.txt
  ```
- **NVIDIA GPU (CUDA) Acceleration (Optional):**
  Install matching CUDA PyTorch wheels *before* `requirements.txt`:
  ```powershell
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
  pip install -r requirements.txt
  ```

### 3. Configure Environment Variables
```powershell
Copy-Item .env.example .env
```

### 4. Verify Installation & Run Phase 1 Tests
```powershell
.\.venv\Scripts\python.exe scripts\verify_env.py
.\.venv\Scripts\python.exe -m pytest -v
```

---

## Documentation

- [Research Report](docs/RESEARCH.md) — Reference repository audit, dataset/library analysis, and license observations
- [System Architecture](docs/ARCHITECTURE.md) — Layered modules, pipelines, database schema, and security controls
- [Dataset Guide](docs/DATASET_GUIDE.md) — Detection & OCR datasets, manual download instructions, and anti-leakage checks
- [Phased Roadmap](docs/PHASE_PLAN.md) — MVP feature scope and 5-commit-per-phase execution plan

---

## Licensing Notice

This project uses **Ultralytics YOLOv8** (`AGPL-3.0`), **EasyOCR** (`Apache-2.0`), **OpenCV** (`Apache-2.0`), and **Streamlit** (`Apache-2.0`). Any distribution or networked deployment must comply with upstream license obligations (including AGPL-3.0 or an Ultralytics Enterprise License). Dataset archives are excluded from version control; verify dataset-specific terms before commercial training.
