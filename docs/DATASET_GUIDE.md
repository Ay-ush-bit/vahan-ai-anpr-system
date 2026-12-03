# Dataset Guide: Detection & OCR Data Strategy (VahanAI)

**Policy:** Never automatically download restricted datasets, never commit raw copyrighted/sensitive vehicle images to Git, and never evaluate model performance on training images.

---

## 1. Two Distinct Datasets Required

| Dataset | Purpose | Input | Ground Truth |
| :--- | :--- | :--- | :--- |
| **A. Object Detection Dataset** | Train & evaluate YOLOv8 plate localization | Full vehicle/traffic images (`train`, `val`, `test`) | Normalized YOLO bounding boxes (`class x_c y_c w h`) |
| **B. OCR Evaluation Dataset** | Evaluate & tune preprocessing + EasyOCR + Indian regex postprocessing | Tightly cropped plate images (`single-line` & `double-line`, varied lighting/blur) | Exact verified registration string in `annotations.csv` |

> [!IMPORTANT]
> **Do NOT assume an object detection dataset contains reliable OCR text annotations.** Many detection exports only provide bounding boxes, or contain inconsistent spaces/noise in text attributes. OCR evaluation must use a verified crop dataset.

---

## 2. Dataset Sources & Licenses

### 2.1 Detection Datasets

1. **DataCluster Labs — Indian Number Plates Dataset**
   - **URL:** https://www.kaggle.com/datasets/dataclusterlabs/indian-number-plates-dataset
   - **Mirrors:** GitHub (`datacluster-labs/Indian-Number-Plates-Dataset`), Hugging Face (`Dataclusterlabspvtltd/indian-number-plates-dataset`)
   - **Scope:** Indian vehicles across 2W (~25%), heavy vehicles (~24%), 3W (~15%), 4W (~14%), commercial (~12%), tractors (~10%), varied lighting & viewpoints.
   - **Formats:** Pascal-VOC XML, COCO JSON, YOLO TXT, TFRecord.
   - **License Notice:** Kaggle lists the public sample under **CC0: Public Domain**, whereas DataCluster Labs states the full dataset is proprietary and commercial/full training use requires purchasing a license (`sales@datacluster.ai`). Verify exact terms on the downloaded archive before commercial use.

2. **Roboflow Universe — License Plate Recognition**
   - **URL:** https://universe.roboflow.com/use-cases/license-plate-recognition (e.g., `roboflow-universe-projects/license-plate-recognition`)
   - **Scale:** ~10,125 annotated images.
   - **Format:** Direct **YOLOv8 TXT** export with `data.yaml`.
   - **License:** **CC BY 4.0** (attribution required).
   - **Limitation:** Global/multi-region plates; use as auxiliary pretraining/augmentation or baseline comparison, not as a substitute for Indian validation/test sets.

3. **keremberke / license-plate-object-detection**
   - **Source:** Roboflow / Hugging Face (`keremberke/license-plate-object-detection`)
   - **License:** **CC BY 4.0**.
   - **Optional Pretrained Weights Reference:** `yasirfaizahmed/license-plate-object-detection` (Apache 2.0 weights on Hugging Face trained on `keremberke`) can serve as an **initial generic plate baseline** during Phase 2 before Indian fine-tuning in Phase 5 — **never** generic COCO weights.

### 2.2 OCR Dataset Sources
- Verified crops extracted from local authorized test images or DataCluster subsets that include verified `number_plate_text` labels.
- **Manual Curation Workflow (Built in Phase 5 if needed):** Crop plates via YOLO detector, inspect each crop visually, and record verified text, plate layout (`single_line` / `double_line`), and lighting tag (`day` / `night` / `glare` / `blur`) into `datasets/ocr/annotations.csv`.

---

## 3. Manual Download Instructions (User Action Required in Phase 2 / Phase 5)

Because Kaggle/Roboflow require user account authentication and license acceptance:

### Option A: Kaggle CLI or Web Download (Indian Number Plates Dataset)
1. Log into https://www.kaggle.com and review license terms on `dataclusterlabs/indian-number-plates-dataset`.
2. Download the archive manually (or via `kaggle datasets download -d dataclusterlabs/indian-number-plates-dataset` after configuring `%USERPROFILE%\.kaggle\kaggle.json`).
3. Extract into `datasets/raw/datacluster_indian/` (kept out of Git via `.gitignore`).

### Option B: Roboflow Universe Export (YOLOv8 Format)
1. Log into https://universe.roboflow.com and locate an Indian or general LPR dataset with an explicit **CC BY 4.0** or **Public Domain** license.
2. Click **Download Dataset** -> Format: **YOLOv8** -> **Download zip to computer**.
3. Extract into `datasets/raw/roboflow_lpr/`.

### Option C: Pretrained Baseline Plate Weights (For Phase 2 MVP Testing Before Fine-Tuning)
- Download an open-licensed YOLOv8 plate detector `.pt` file (e.g., `yasirfaizahmed/license-plate-object-detection` from Hugging Face, Apache-2.0) and save it to `models/yolo_plate_baseline.pt`, **OR** fine-tune directly in Phase 5 to produce `models/yolo_plate_indian_best.pt`.
- Do NOT rename `yolov8n.pt` (COCO) as a plate detector.

---

## 4. Required Directory Structure

### 4.1 Detection Dataset (`datasets/license_plates/`)
```text
datasets/
├── README.md
├── raw/                             # Untouched downloaded archives (ignored by Git)
├── license_plates/
│   ├── data.yaml                    # YOLOv8 dataset config (paths + class 0: license_plate)
│   ├── images/
│   │   ├── train/
│   │   ├── val/
│   │   └── test/                    # Strictly held out; never touched during training or tuning
│   └── labels/
│       ├── train/
│       ├── val/
│       └── test/
└── ocr/
    ├── images/
    │   ├── plate_001.jpg
    │   └── plate_002.jpg
    └── annotations.csv              # Ground-truth plate strings & metadata
```

#### Example `datasets/license_plates/data.yaml`
```yaml
path: datasets/license_plates
train: images/train
val: images/val
test: images/test

names:
  0: license_plate
```

#### Example YOLO Label File (`labels/train/img_001.txt`)
```text
0 0.512340 0.641200 0.184000 0.062500
```
*(Format: `<class_id> <x_center> <y_center> <width> <height>`, all normalized in `[0.0, 1.0]`.)*

#### Example OCR CSV (`datasets/ocr/annotations.csv`)
```csv
image_name,ground_truth,plate_layout,condition
plate_001.jpg,DL12AB1234,single_line,clear_day
plate_002.jpg,MH01BC5678,double_line,low_light
```

---

## 5. Data Quality & Anti-Leakage Pipeline (`scripts/prepare_dataset.py` — Planned)

Before any training starts, `scripts/prepare_dataset.py` will run automated validation checks:
1. **Corrupted Image Detection:** Attempt decode with OpenCV + Pillow `verify()`; quarantine unreadable/zero-byte files.
2. **Exact & Near-Duplicate Detection:** Compute SHA-256 hashes (exact duplicates) and perceptual difference hashes (`dHash` / average hash) to flag near-identical captures.
3. **Missing Annotation Detection:** Verify 1-to-1 stem pairing between `images/` and `labels/` (log empty-background negatives vs. missing label files).
4. **Invalid Bounding-Box Detection:** Reject out-of-range coordinates (`< 0` or `> 1`), non-positive `width`/`height`, malformed columns, or invalid class IDs.
5. **Class Distribution & Box Scale Analysis:** Report box count per image, plate aspect ratios, and tiny-plate counts (`< 20 px` height).
6. **Group-Aware Split & Leakage Guard:** Ensure near-duplicate clusters or video frames from the same vehicle/scene stay in **one** split (`train` OR `val` OR `test`) and fail validation if any hash/group overlaps across splits.

---

## 6. Planned Training & Evaluation Commands (Phase 5)

*(Scripts will be created in Phase 5; commands below document the planned CLI workflow.)*

```powershell
# 1. Validate, deduplicate, convert (if Pascal VOC XML), and split safely
python scripts/prepare_dataset.py --source datasets/raw/datacluster_indian --output datasets/license_plates --val-ratio 0.15 --test-ratio 0.15

# 2. Fine-tune YOLOv8 from COCO base checkpoint (yolov8n.pt or yolov8s.pt)
python scripts/train_detector.py --data datasets/license_plates/data.yaml --base-model yolov8n.pt --epochs 50 --imgsz 640 --batch 16

# 3. Evaluate on strictly held-out test split + independent OCR test set
python scripts/evaluate_detector.py --weights models/best.pt --data datasets/license_plates/data.yaml --ocr-csv datasets/ocr/annotations.csv
```

Trained artifacts saved under `runs/` and promoted explicitly to `models/`:
- `best.pt` and `last.pt`
- Training & validation metrics (`results.csv`, PR curves, confusion matrix)
- Frozen training hyperparameters (`args.yaml`)

---

## 7. Known Dataset Limitations

1. **Sample vs. Commercial Coverage:** Public DataCluster sample subsets contain fewer night/rain/two-wheeler motion-blur plates than full commercial corpora.
2. **Regional Font & Non-HSRP Variance:** Hand-painted truck/auto plates and decorative private plates violate standard HSRP font spacing and lower EasyOCR exact-match rates.
3. **Double-Line Two-Wheeler Skew:** Small two-wheeler plates photographed at steep downward angles frequently lose character aspect ratios unless upscaled/deskewed.
4. **Generic LPR Domain Shift:** Non-Indian Roboflow/HuggingFace LPR datasets use different plate aspect ratios (wide EU vs. square Indian two-wheeler), causing missed two-line detections before Indian fine-tuning.
