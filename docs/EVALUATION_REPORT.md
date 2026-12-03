# Model Evaluation Report (VahanAI)

**Status:** Pending Manual Dataset & Training Execution (No metrics are fabricated)

---

## 1. Verified Hardware & Software Environment

| Component | Measured Local Specification |
| :--- | :--- |
| **OS** | Windows x64 |
| **CPU** | 18 logical processors (`AMD64`) |
| **GPU / CUDA** | Intel(R) Arc(TM) Graphics (No NVIDIA CUDA driver installed locally) |
| **Execution Mode** | CPU fallback (`torch 2.15.0+cpu`) |
| **Python** | `3.11.17` |
| **Ultralytics** | `8.4.226` |
| **OpenCV** | `4.11.0` |
| **EasyOCR** | `1.7.2` |
| **NumPy** | `1.26.4` |

---

## 2. Evaluation Methodology (`scripts/evaluate_detector.py`)

1. **Object Detection (Independent `test` split only):**
   - `Precision`, `Recall`, `F1-score`, `mAP@50`, `mAP@50-95`, and `Images/sec`.
2. **OCR Evaluation (`datasets/ocr/annotations.csv`):**
   - `Character Error Rate (CER)`, `Word Error Rate (WER)`, `Exact Plate Recognition Rate`, `Character-Level Accuracy`, and per-variant preprocessing breakdown (`original_crop`, `upscaled_bicubic`, `gray_clahe`, `bilateral_clahe`, `adaptive_threshold`, `deskewed`, vs. `multi_variant_best`).
3. **End-to-End Evaluation:**
   - Correct plate localization (`IoU >= 0.50` when ground-truth box supplied) + exact normalized registration match, average latency (`ms/image`), throughput (`images/sec`), and failure rate.

---

## 3. Baseline vs. Fine-Tuned Results

> **Transparency Notice:** Real detection datasets (`datasets/raw/`) and trained plate weights (`models/yolo_plate_best.pt`) have not been provided or trained on this workstation yet. Cells below remain **Pending Execution** until you run `prepare_dataset.py`, `train_detector.py`, and `evaluate_detector.py` on real Indian data.

### 3.1 Object Detection (`test` split)

| Model Variant | Weights Path | Precision | Recall | F1-Score | mAP@50 | mAP@50-95 | Test Images |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline Generic Plate Model** | `models/yolo_plate_baseline.pt` | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |
| **Fine-Tuned Indian Plate Model** | `models/yolo_plate_best.pt` | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |

### 3.2 OCR Preprocessing Comparison (`datasets/ocr/annotations.csv`)

| Variant | Sample Count | CER | WER | Exact Plate Rate | Char Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `original_crop` | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |
| `upscaled_bicubic` | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |
| `gray_clahe` | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |
| `bilateral_clahe` | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |
| `adaptive_threshold` | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |
| `multi_variant_best` | *Pending* | *Pending* | *Pending* | *Pending* | *Pending* |

### 3.3 End-to-End Benchmark

| Metric | Value |
| :--- | :---: |
| Exact Detection + Recognition Rate | *Pending* |
| Average Processing Time (`ms/image`) | *Pending* |
| Throughput (`images/sec`) | *Pending* |
| Failure Rate | *Pending* |
