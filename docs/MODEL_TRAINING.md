# Model Training & Optimization Guide (VahanAI)

This guide covers end-to-end preparation, fine-tuning, artifact promotion, and independent evaluation of the YOLOv8 license plate detector and EasyOCR preprocessing pipeline.

---

## 1. Prerequisites

1. Review [DATASET_GUIDE.md](DATASET_GUIDE.md) and download your raw detection dataset manually into `datasets/raw/` (never auto-downloaded).
2. Activate the Python 3.11 virtual environment:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```
3. *(Optional GPU)*: Fine-tuning runs significantly faster on an NVIDIA CUDA GPU (or Google Colab) than on CPU-only laptops.

---

## 2. Step 1 — Dataset Preparation & Anti-Leakage Audit

Run `scripts/prepare_dataset.py` to:
- Quarantine corrupted/unreadable images
- Remove exact SHA-256 duplicates
- Flag missing or out-of-bounds annotations
- Convert Pascal VOC `.xml` annotations to YOLO `.txt` automatically
- Cluster near-duplicate vehicle captures (`dHash`) so identical vehicles never split across `train`, `val`, and `test`
- Run an automated split leakage audit and generate `datasets/license_plates/quality_report.json`

```powershell
.\.venv\Scripts\python.exe scripts\prepare_dataset.py `
  --source datasets/raw `
  --output datasets/license_plates `
  --val-ratio 0.15 `
  --test-ratio 0.15 `
  --build-ocr-template
```

> If `--build-ocr-template` is passed, `datasets/ocr/images/` and `datasets/ocr/annotations.csv` are initialized with **blank** `ground_truth` cells ready for verified manual transcription.

---

## 3. Step 2 — Fine-Tune YOLOv8 Plate Detector

Start transfer learning from an Ultralytics COCO base checkpoint (`yolov8n.pt` or `yolov8s.pt`) or an existing open-licensed plate checkpoint:

```powershell
.\.venv\Scripts\python.exe scripts\train_detector.py `
  --data datasets/license_plates/data.yaml `
  --base-model yolov8n.pt `
  --epochs 50 `
  --imgsz 640 `
  --batch 16 `
  --device auto `
  --name vahanai_indian_v1 `
  --promote-best
```

### Pre-Flight Safeguards
- Refuses to start if `data.yaml`, `train/`, or `val/` splits are missing or empty.
- Runs `audit_split_leakage()` and aborts if train/val/test image leakage is detected.
- Saves `best.pt`, `last.pt`, `training_config.json`, and `metrics_summary.json` under `runs/detect/<name>/artifacts/`.
- Only promotes `best.pt` to `models/yolo_plate_best.pt` after training and validation complete cleanly.

---

## 4. Step 3 — Independent Test & OCR Benchmark

Evaluate detection and OCR **separately** on the held-out `test` split and verified `datasets/ocr/annotations.csv`:

```powershell
.\.venv\Scripts\python.exe scripts\evaluate_detector.py `
  --weights models/yolo_plate_best.pt `
  --data datasets/license_plates/data.yaml `
  --ocr-csv datasets/ocr/annotations.csv `
  --output outputs/evaluation_report.json
```

Compare baseline weights (`models/yolo_plate_baseline.pt`) vs. fine-tuned Indian weights (`models/yolo_plate_best.pt`) using the identical held-out test set and update [EVALUATION_REPORT.md](EVALUATION_REPORT.md) with observed JSON outputs.
