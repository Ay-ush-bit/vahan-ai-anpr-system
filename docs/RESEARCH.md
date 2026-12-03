# Phase 0 Research Report: AI-Based Indian Vehicle Number Plate Recognition System (VahanAI)

**Status:** Phase 0 (Research & Architecture Planning)  
**Target Environment:** Windows 10/11 (x64), Python 3.11, GPU with CPU Fallback  
**Date:** 2026-12-03

---

## 1. Executive Summary

This document captures the technical research, source inspection results, license audit, dataset evaluation, and architectural decisions made prior to writing application code for **VahanAI** — a modular Automatic Number Plate Recognition (ANPR) system tailored for Indian vehicle registration plates.

All claims below reflect only directly inspected local workspace state and verified public web search results. External links that could not be accessed or located in public web records are explicitly marked as inaccessible rather than inferred.

---

## 2. Reference Repository Inspection

### 2.1 Accessible Reference Repositories

| Repository | URL | Findings | License Observations | Identified Limitations vs. VahanAI Requirements |
| :--- | :--- | :--- | :--- | :--- |
| **RisAhamed/ANPR** | https://github.com/RisAhamed/ANPR | Structured Streamlit ANPR pipeline supporting images and video (`app.py`, `anpr_config.py`, `utils.py`, `detectors/yolo_detector.py`, `tracking/deepsort_tracker.py`, `recognizers/easyocr_recognizer.py`). Supports standard BBox and Oriented Bounding Box (OBB) YOLOv8 paths. Uses DeepSORT (`deep-sort-realtime`) with a pure-IoU SORT fallback. Preprocessing uses `deskew -> grayscale -> CLAHE -> Otsu thresholding -> morphology -> resize -> inversion`. EasyOCR uses an alphanumeric allowlist (`A-Z`, `0-9`) and `clean_plate_text()`. Bundles weights via Git LFS. | Wrapper repos of this family commonly use permissive licenses such as MIT, while bundled YOLOv8 weights/Ultralytics dependencies remain subject to **AGPL-3.0** (unless commercially licensed). Exact root `LICENSE` text should be verified directly before reusing any asset. | - No SQLite/SQLAlchemy persistence or vehicle history tracking.<br>- No Indian CMVR structural plate validator (State/UT, BH, diplomatic, defence).<br>- Single aggressive binarization pipeline (Otsu + inversion) can degrade low-contrast or dirty Indian plates instead of comparing candidate crops.<br>- No multi-frame consensus with duplicate DB suppression.<br>- No separation of raw vs. corrected OCR predictions or manual review workflow.<br>- No dataset leakage/quality validation or CER/WER evaluation suite. |
| **ANPR-ORG/Automatic-Number-Plate-Recognition-Using-YOLOv8-EasyOCR** | Discovered via GitHub search during `RisAhamed/ANPR` research | Common baseline reference pipeline combining YOLOv8 plate detection and EasyOCR text extraction for training and video inference tutorials. | Educational/tutorial repo; upstream YOLOv8 remains AGPL-3.0. | Tutorial-grade structure; lacks layered service separation, persistent DB, strict input security validation, Indian regex/series validation, and test suite. |

### 2.2 Inaccessible / Unverified Target Repositories

Per project integrity rules, repositories that could not be accessed or found in public search records were **not** fabricated or assumed:

| Repository URL | Inspection Status | Notes |
| :--- | :--- | :--- |
| `https://github.com/manjotGG/Indian-License-Plate-Recognition-System` | **Inaccessible / Not Found** | Not present in public search index as of research date. Repository may be private, renamed, deleted, or unindexed. **Not inspected.** |
| `https://github.com/Flashw03/Realtime-LicensePlateRecognitionML` | **Inaccessible / Not Found** | Not present in public search index as of research date. Repository may be private, renamed, deleted, or unindexed. **Not inspected.** |
| `https://github.com/Anil8824/ANPR-YOLO-App` | **Inaccessible / Not Found** | Not present in public search index as of research date. Repository may be private, renamed, deleted, or unindexed. **Not inspected.** |
| `https://github.com/this-is-abijith/indian-plate-detector` | **Inaccessible / Not Found** | Not present in public search index as of research date. Repository may be private, renamed, deleted, or unindexed. **Not inspected.** |

> [!NOTE]
> If you have local clones or direct access to any of the four inaccessible repositories above, you may optionally inspect them locally and share specific ideas; otherwise, VahanAI is engineered independently from verified public references and official documentation.

---

## 3. Official Documentation Findings

### 3.1 Ultralytics YOLOv8 (`https://docs.ultralytics.com/`)
- **Base Weights vs. Plate Weights:** Official COCO-pretrained weights (`yolov8n.pt`, `yolov8s.pt`, `yolov8m.pt`) detect 80 COCO object classes (`car`, `motorcycle`, `bus`, `truck`, etc.) and **do NOT include a `license_plate` class**.
  - **Architectural Rule:** VahanAI must NEVER silently fall back to COCO vehicle weights and pretend plate detection is available. Missing plate weights must surface an explicit `UNAVAILABLE` / `NOT_TRAINED` model status.
- **Model Variants:**
  - `yolov8n` (Nano): Fastest inference on CPU and entry-level GPUs; ideal baseline for real-time video.
  - `yolov8s` (Small): Better recall on small, angled, or distant Indian two-wheeler plates with moderate compute overhead.
  - Fine-tuning starting from `yolov8n.pt` / `yolov8s.pt` via transfer learning on Indian plate datasets is the recommended approach.
- **Built-in Multi-Object Tracking:** Supports `model.track(..., tracker="bytetrack.yaml", persist=True)` requiring the `lapx` package (Linear Assignment Problem solver) on Windows.

### 3.2 EasyOCR (`https://github.com/JaidedAI/EasyOCR`)
- **Architecture:** Two-stage deep learning OCR pipeline:
  1. **CRAFT** (Character Region Awareness for Text Detection) for locating text lines/regions inside crops.
  2. **CRNN** (CNN feature extraction + LSTM sequence modeling + CTC decoding) for character sequence recognition.
- **Configuration & Performance:**
  - Reader initialization (`easyocr.Reader(['en'], gpu=...)`) loads neural weights into memory/VRAM; it must be instantiated **once** (singleton / `@st.cache_resource`) and reused across all inferences.
  - Supports `allowlist='ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'` to suppress punctuation/symbol noise.
  - Returns `(bbox, text, confidence)` tuples per detected text block, enabling multi-line merging for double-line Indian plates (e.g., two-wheelers, commercial vehicles, three-wheelers).
- **Windows / Python 3.11 Constraint:** EasyOCR `1.7.x` relies on PyTorch and compiled C-extensions that expect **NumPy `< 2.0` (`~=1.26.4`)**. Using NumPy `2.x` introduces C-API breakage risks on Windows.

### 3.3 OpenCV (`https://docs.opencv.org/`)
- **Image Enhancement Primitives:**
  - `cv2.cvtColor(..., cv2.COLOR_BGR2GRAY)` for luminance extraction.
  - `cv2.bilateralFilter` for edge-preserving denoising (keeps character strokes crisp while smoothing sensor noise) vs. `cv2.GaussianBlur` for mild smoothing.
  - `cv2.createCLAHE(clipLimit=..., tileGridSize=...)` for handling harsh sunlight, glare, and shadow across Indian plates.
  - `cv2.adaptiveThreshold` for uneven illumination binarization (must be compared against non-binarized crops because binarization often breaks thin or corroded characters).
  - `cv2.getPerspectiveTransform` / `cv2.warpPerspective` for deskewing angled plates when quadrilateral geometry is detected.
- **Windows VideoWriter Browser Playback Constraint:**
  - On Windows, `cv2.VideoWriter_fourcc(*'mp4v')` reliably writes `.mp4` files locally, **but HTML5 browsers (and `st.video`) frequently fail to play `mp4v` streams** due to codec/MIME limitations.
  - `avc1` (H.264) works in browsers if OpenH264/FFmpeg H.264 support is available on the host; otherwise `.webm` (`VP80`) or FFmpeg H.264 transcoding (if `ffmpeg` exists on PATH) + guaranteed `.mp4` download button is required.

### 3.4 Streamlit (`https://docs.streamlit.io/`)
- **Resource Lifecycle:** `@st.cache_resource` must cache the YOLO detector, EasyOCR reader, and SQLAlchemy engine across UI reruns; `@st.cache_data` should only cache pure serializable query results.
- **File Uploads:** `st.file_uploader` returns an in-memory `UploadedFile` (`BytesIO`). OpenCV `VideoCapture` requires a physical filesystem path, requiring secure temporary file staging with deterministic cleanup and Windows file-lock handling (`cap.release()` and `out.release()` in `finally` blocks before deletion).

---

## 4. Dataset Research & Limitations

### 4.1 Object Detection Datasets

| Dataset | Source | Scale & Scope | Annotation Formats | License & Usage Restrictions | Limitations |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Indian Number Plates Dataset (DataCluster Labs)** | https://www.kaggle.com/datasets/dataclusterlabs/indian-number-plates-dataset (also mirrored on GitHub/Hugging Face) | Crowdsourced Indian vehicles (~15,000–20,000+ images in full set; public sample subsets are smaller). Covers 2W (~25%), heavy vehicles (~24%), 3W (~15%), 4W (~14%), commercial (~12%), tractors (~10%). | COCO, YOLO, Pascal-VOC XML, TFRecord (`number_plate` class + `number_plate_text` attribute in some subsets). | **CRITICAL:** Kaggle metadata lists sample under **CC0: Public Domain**, while DataCluster Labs states the full dataset is proprietary and commercial/full training usage requires purchasing a license (`sales@datacluster.ai`). | Public sample subset size is limited; users must verify exact license scope of downloaded subset and never auto-download restricted data. |
| **Roboflow Universe License Plate Recognition** | https://universe.roboflow.com/use-cases/license-plate-recognition (e.g., `roboflow-universe-projects/license-plate-recognition`) | ~10,125 images with bounding boxes. | YOLOv8 TXT + `data.yaml`, COCO JSON, Pascal VOC XML. | **CC BY 4.0** (requires attribution). | Multi-country / global plates; includes non-Indian aspect ratios, fonts, and backgrounds. Useful for pretraining/augmentation, NOT sufficient alone for Indian-specific evaluation. |
| **keremberke / license-plate-object-detection** & **yasirfaizahmed/license-plate-object-detection** | Hugging Face / Roboflow | Public LPR benchmark & pretrained YOLOv8 weights. | Parquet / YOLOv8 `.pt` weights. | Dataset: **CC BY 4.0**; Weights (`yasirfaizahmed`): **Apache 2.0** (upstream YOLOv8 framework remains AGPL-3.0). | Trained on generic global license plates; exhibits domain shift on Indian double-line two-wheeler plates, hand-painted commercial fonts, and regional HSRP styles. |

### 4.2 OCR Dataset Gap
- Most public detection datasets either omit transcription strings (`ground_truth`) or contain inconsistent punctuation/whitespace or noisy auto-labels.
- **Decision:** Detection and OCR datasets are decoupled (`datasets/license_plates/` vs. `datasets/ocr/`). A dedicated CSV schema (`image_name,ground_truth,plate_layout,lighting_condition`) and lightweight human-annotation workflow will be supported so OCR CER/WER and Exact Plate Accuracy are measured fairly on verified crops.

---

## 5. Tracking Comparison: SORT vs. ByteTrack

| Criterion | SORT (Baseline) | ByteTrack | Decision for VahanAI |
| :--- | :--- | :--- | :--- |
| **Association Logic** | Single-stage IoU + Kalman filter on high-confidence boxes only | Two-stage IoU + Kalman filter: first high-confidence, then rescues tracks using low-confidence boxes | **Primary: ByteTrack** (via Ultralytics `bytetrack.yaml` + `lapx`) |
| **Occlusion / Blur Resilience** | Drops tracks when confidence dips below threshold during motion blur or partial vehicle occlusion | Maintains track continuity across momentary confidence drops (common at highway/gate speeds) | Significantly lowers duplicate DB inserts per vehicle pass |
| **Compute Cost** | Very low (no ReID CNN) | Very low (virtually identical to SORT; no ReID CNN) | Runs smoothly even on CPU fallback |
| **Fallback Requirement** | Minimal pure-Python/NumPy IoU matcher | Requires `lapx` | Implement lightweight **IoU-based SORT-style fallback** in `src/tracking/` if `lapx` or Ultralytics tracker fails or during unit tests |

**Important Privacy & Identity Rule:** Track IDs are temporary per-video-session identifiers used only to group consecutive observations for **multi-frame OCR consensus**. A tracking ID is never persisted as a permanent vehicle identity.

---

## 6. OCR Preprocessing & Indian Registration Format Research

### 6.1 Preprocessing Reality Check
- Public ANPR scripts often apply hardcoded global/Otsu thresholding + inversion to every crop. On Indian plates (white private, yellow commercial, green EV, black rental, worn painted truck plates, uneven shadows), aggressive binarization frequently fuses characters (`B`/`8`, `0`/`D`) or erases thin strokes.
- **Decision:** Keep the **raw crop** as Candidate #1 and generate configurable lightweight variants (e.g., grayscale + CLAHE, bilateral denoise + CLAHE, upscaled bicubic crop, optional adaptive threshold, optional deskew). Run OCR across enabled variants, normalize outputs, and rank candidates using OCR confidence + structural format validity while preserving raw OCR text.

### 6.2 Indian Registration Plate Formats (MoRTH / CMVR)
Indian registration marks are governed by the Central Motor Vehicles Rules (CMVR) under MoRTH and cannot be validated with a single naive regex:

| Category | Pattern Structure | Example(s) | Notes & OCR Pitfalls |
| :--- | :--- | :--- | :--- |
| **Standard Civilian / Commercial / EV (Post-1989 & HSRP)** | `SS RR [S\|SS\|SSS] NNNN` | `DL12AB1234`, `MH01BC5678`, `KA03C1234`, `UP16ABC1234` | `SS`: 2-letter State/UT code (e.g., `AN, AP, AR, AS, BR, CG, CH, DD, DL, DN, GA, GJ, HP, HR, JH, JK, KA, KL, LA, LD, MH, ML, MN, MP, MZ, NL, OD, OR, PB, PY, RJ, SK, TN, TR, TS, TG, UK, UP, WB`; includes legacy `OR`/`DD`/`DN` and Telangana `TS`/`TG`). `RR`: 2 digits (`01`–`99`). Series: 1–3 letters (typically excluding `I` and `O` in modern HSRP, though legacy plates may exist). Number: 1–4 digits (usually 4 digits `0001`–`9999`, zero-padded in modern HSRP; older plates may have fewer digits). |
| **Bharat (BH) Series** | `YY BH NNNN XX` | `22BH1234AB`, `24BH9876XY` | `YY`: 2-digit registration year (`21`+); literal `BH`; 4 digits; 2 letters (`A`–`Z`, officially excluding `I`, `O`). |
| **Diplomatic / Consular / UN** | `(CD\|CC\|UN) N+ X+ N+` (varies by mission rank/country code) | `77CD12`, `11CC45A` | Country/mission prefix digits + `CD`/`CC`/`UN` + serial digits/letters. |
| **Defence / Armed Forces** | `[↑] YY C NNNNNN [X]` | `↑08D123456A` (`08D123456A` if arrow missed) | Broad arrow `↑` is frequently missed or misread (`1`, `T`, `A`) by general Latin OCR. Must be flagged as `special_defence_candidate` rather than silently corrupted. |
| **Double-Line Plates** | Line 1: `SS RR [Series]`<br>Line 2: `[Series] NNNN` | `MH12` / `AB1234` | Very common on two-wheelers, auto-rickshaws, and trucks. EasyOCR returns two bounding boxes sorted top-to-bottom, left-to-right before joining. |

### 6.3 Position-Aware OCR Correction Rules
- Arbitrary global replacements (e.g., replacing all `O` with `0` everywhere) corrupt valid state codes like `OD` or `OR` or series letters!
- Corrections must be **position-aware** and applied *only* against known Indian structural templates (e.g., in `SS RR LL NNNN`, positions `[0:2]` must be letters `0->O, 1->I, 8->B, 5->S`; positions `[2:4]` must be digits `O->0, I->1, B->8, S->5, Z->2, G->6`; final 4 digits must be digits).
- Both `raw_ocr_text` and `recognized_text` (normalized/corrected) MUST be stored separately, and manual UI overrides must never overwrite `raw_ocr_text`.

---

## 7. Licensing Summary & Compliance Obligations

| Component | License | Commercial / Distribution Impact |
| :--- | :--- | :--- |
| **Ultralytics YOLOv8** | **AGPL-3.0** (or Ultralytics Enterprise License) | Copyleft: distributing or hosting an AGPL-3.0 networked app requires AGPL-3.0 source availability unless an Enterprise License is acquired. **Project `LICENSE` must reflect AGPL-3.0 compatibility.** |
| **EasyOCR** | **Apache-2.0** | Permissive; requires copyright & notice retention. |
| **OpenCV / Pillow / Streamlit / SQLAlchemy / Pandas / NumPy / Plotly / Pytest / PyYAML** | Permissive (Apache-2.0 / BSD / MIT) | Compatible with AGPL-3.0 project distribution. |
| **DataCluster Labs Dataset** | CC0 (Kaggle sample card) / Proprietary (full set) | Do NOT redistribute dataset files inside the Git repository; document download & commercial terms in `docs/DATASET_GUIDE.md`. |
| **Roboflow Universe LPR Dataset** | **CC BY 4.0** | Requires attribution if used for training; do NOT commit raw dataset images to Git. |

---

## 8. Key Architectural Decisions

1. **Layered Clean Architecture:** Strict decoupling between `src/detection`, `src/processing`, `src/ocr`, `src/validation`, `src/tracking`, `src/database`, `src/services`, `src/utils`, and `ui/`.
2. **Explicit Weight Policy:** Require explicit plate detector weights configured in `config/model.yaml`. Refuse silent fallback to COCO 80-class detection weights; expose explicit `READY` vs. `WEIGHTS_MISSING` status in UI and service health checks.
3. **Pluggable OCR Abstraction:** Define a narrow `BaseOCRReader` protocol in `src/ocr/reader.py` so EasyOCR can later be complemented or swapped (e.g., PaddleOCR) without changing services or UI.
4. **Multi-Candidate Preprocessing:** Preserve original crop and compare OCR candidates across configurable OpenCV enhancement stages rather than relying on one fixed binary threshold.
5. **Independent Confidence Reporting:** Report `detection_confidence`, `ocr_confidence`, and `validation_status` independently. Any combined score is explicitly marked as a **heuristic quality indicator**.
6. **Security & Privacy First:** Enforce upload extension + magic-byte validation, file-size limits, UUID internal storage naming, path traversal guards, local retention cleanup, and strictly structural validation (zero Vahan/RTO personal data scraping).
