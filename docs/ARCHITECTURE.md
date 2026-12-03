# System Architecture: VahanAI (Indian Vehicle ANPR System)

**Status:** Phase 0 Design Blueprint  
**Python Runtime:** 3.11.x (Windows x64, CUDA GPU with automatic CPU fallback)

---

## 1. Architectural Principles

1. **Strict Separation of Concerns:** The Streamlit presentation layer (`ui/`) communicates exclusively with `src/services/recognition_service.py` and read-only repository query services. No CV inference, SQL queries, regex validation, or filesystem manipulation occurs inside UI files.
2. **Fail-Explicit Model Loading:** Model weights are loaded once via singleton/resource caching (`model_loader.py` + `reader.py`). If plate detection weights are missing or corrupted, the detector reports `WEIGHTS_MISSING` / `LOAD_ERROR` explicitly rather than substituting generic COCO weights.
3. **Configurable External Parameters:** Thresholds, model paths, preprocessing stages, retention policies, and device selection live in `config/model.yaml`, `config/settings.yaml`, and `.env` — never hardcoded inside business logic.
4. **Non-Destructive Traceability:** Original plate crops, `raw_ocr_text`, `recognized_text`, and human `review_status` are stored separately so manual corrections never erase original model predictions.
5. **Privacy & Security by Design:** Uploaded media passes extension + magic-byte + size validation, is stored under randomized UUID filenames outside web-exposed static folders, and expires automatically via configurable retention cleanup.

---

## 2. Layered Package Architecture

```text
vehicle-number-plate-recognition/
├── app.py                          # Streamlit entrypoint (UI routing & @st.cache_resource wiring)
├── config/
│   ├── model.yaml                  # YOLO weights path, conf/IoU thresholds, imgsz, device, max_det
│   └── settings.yaml               # Preprocessing flags, OCR config, validation rules, DB retention, upload limits
├── src/
│   ├── detection/
│   │   ├── model_loader.py         # Explicit model status, CUDA/CPU resolution, single load lifecycle
│   │   └── detector.py             # Image & frame inference, bbox extraction, tracking pass-through
│   ├── processing/
│   │   ├── image_processor.py      # Validation, safe cropping, configurable enhancement variants, perspective correction
│   │   └── video_processor.py      # MP4/AVI/MOV decoding, frame skipping, codec fallback writer, progress callbacks
│   ├── ocr/
│   │   ├── reader.py               # BaseOCRReader interface + EasyOCRReader implementation (single load)
│   │   └── postprocessor.py        # Multi-line merge, whitespace normalization, position-aware correction
│   ├── validation/
│   │   └── plate_validator.py      # Indian CMVR structural patterns (State/UT, BH, Diplomatic, Defence)
│   ├── tracking/
│   │   └── vehicle_tracker.py      # ByteTrack association wrapper + pure-IoU fallback + multi-frame OCR consensus
│   ├── database/
│   │   ├── models.py               # SQLAlchemy 2.0 ORM models + indexes
│   │   ├── connection.py           # Engine, parameterized session factory, SQLite WAL/FK pragmas
│   │   └── repository.py           # CRUD, duplicate suppression window, CSV export queries, retention purge
│   ├── services/
│   │   └── recognition_service.py  # End-to-end orchestration for Image & Video workflows + Stage logging
│   └── utils/
│       ├── logger.py               # Structured rotating file + console logging
│       └── file_utils.py           # Magic-byte validation, size limits, UUID naming, safe path containment
├── ui/
│   ├── dashboard.py                # Home KPIs, recent activity, Plotly charts (real DB metrics only)
│   ├── image_page.py               # Single image upload, bbox/crop display, separate confidences, review status
│   ├── video_page.py               # Video upload, progress bar, annotated playback/download, plate timeline
│   ├── history_page.py             # Search, filters, sorting, manual review updates, CSV export
│   └── settings_page.py            # Runtime config view/overrides, model status, retention & cleanup triggers
├── scripts/
│   ├── prepare_dataset.py          # Quality checks, hash dedup, leakage-safe train/val/test split
│   ├── train_detector.py           # YOLOv8 fine-tuning from base checkpoint + artifact saving
│   └── evaluate_detector.py        # Independent test-set Detection (mAP/P/R/F1) & OCR (CER/WER/Exact) eval
└── tests/                          # Pytest unit & conditional integration test suite
```

---

## 3. End-to-End Pipeline Flows

### 3.1 Image Recognition Flow

```mermaid
flowchart TD
    A["Input Image (JPG/JPEG/PNG)"] --> B["File & Magic-Byte Validation"]
    B -->|Invalid| ERR["Log Error & Return Explicit Rejection"]
    B -->|Valid| C["OpenCV Decode & Orientation Check"]
    C --> D["YOLO Plate Detector (Configured Weights)"]
    D -->|No Plate Found| EMPTY["Record No-Detection Result & ProcessingLog"]
    D -->|Bounding Boxes + Det Conf| E["Crop Plate Region (+ Margin)"]
    E --> F["Generate Preprocessing Variants (Raw, Gray+CLAHE, Bilateral+CLAHE, Upscaled, AdaptiveThresh)"]
    F --> G["EasyOCR Reader (Single Loaded Instance)"]
    G --> H["Multi-Line Merge & Position-Aware Postprocessing"]
    H --> I["Indian Format Structural Validation"]
    I --> J["Confidence Evaluation (Separate Det, OCR, Format + Heuristic Flag)"]
    J --> K["Duplicate Window Check & SQLite Persistence"]
    K --> L["Return Annotated Image, Crop, Metrics & Record ID"]
```

### 3.2 Video Recognition Flow (Multi-Frame Consensus & Duplicate Suppression)

```mermaid
flowchart TD
    V["Input Video (MP4/AVI/MOV)"] --> VAL["File Validation & Safe Temp Staging"]
    VAL --> META["Extract FPS, Frame Count, Resolution"]
    META --> LOOP["Sample Every Nth Frame (frame_skip)"]
    LOOP --> TRK["YOLO Detection + ByteTrack (Transient Track IDs)"]
    TRK --> CROP["Crop Detected Plates & Run Multi-Variant EasyOCR"]
    CROP --> BUF["Append Observation to Track Buffer (Text, OCR Conf, Format Status, Timestamp)"]
    BUF --> VOTE["Multi-Frame Consensus per Track ID (Weighted Confidence + Format Validity)"]
    VOTE --> DEDUP{"Seen Same Normalized Plate Within Dedup Window?"}
    DEDUP -->|Yes| UPD["Update Vehicle last_seen_at & Skip Duplicate DB Row"]
    DEDUP -->|No| INS["Persist Best Consensus Detection + Vehicle Record"]
    LOOP --> DRAW["Render Annotated Frame (BBox + Track ID + Best Text)"]
    DRAW --> WRITER["VideoWriter (Browser-Safe Codec Fallback) & Cleanup Temp Files"]
```

---

## 4. Module Responsibilities & Contracts

### 4.1 Detection Layer (`src/detection/`)
- **`model_loader.py`**:
  - Reads `config/model.yaml` (`weights_path`, `model_type`, `conf_threshold`, `iou_threshold`, `imgsz`, `device`, `max_det`).
  - Resolves `device="auto"` -> `"cuda:0"` if `torch.cuda.is_available()` else `"cpu"`.
  - Exposes `ModelStatus` enum (`READY`, `WEIGHTS_MISSING`, `LOAD_ERROR`) and `ModelLoadResult` dataclass so UI and CLI scripts display clear diagnostics instead of crashing or silently substituting generic COCO weights.
- **`detector.py`**:
  - Returns typed `PlateDetection(bbox_xyxy, confidence, track_id, class_id, class_name)` objects.
  - Supports both stateless `detect_image(frame)` and stateful `track_frame(frame, tracker_config)` for video streams.

### 4.2 Image & Video Processing Layer (`src/processing/`)
- **`image_processor.py`**:
  - Validates decoded matrix (non-empty, 3-channel BGR or grayscale convertible, bounded pixel dimensions).
  - Extracts padded bounding-box crops safely clipped to image bounds.
  - Produces configurable `CropVariant(name, image)` candidates:
    1. `original_crop` (always preserved and evaluated)
    2. `upscaled_bicubic` (for small plates below `min_plate_width`, e.g., `< 160 px`)
    3. `gray_clahe` (grayscale + CLAHE for uneven lighting/glare)
    4. `bilateral_clahe` (edge-preserving denoise + CLAHE)
    5. `adaptive_threshold` (optional binarization candidate — never applied blindly without comparing against raw/CLAHE)
    6. `deskewed` (optional 4-point perspective warp when plate contour quadrilateral is reliably detected)
  - Saves debug intermediate variants **only** when `debug_save_intermediates: true`.
- **`video_processor.py`**:
  - Supports `.mp4`, `.avi`, `.mov`.
  - Reads with `cv2.VideoCapture` and processes every `frame_stride`-th frame for detection/OCR while rendering smooth annotated video output.
  - **Windows Codec Strategy:** Attempts browser-compatible H.264 (`avc1`) or WebM (`VP80`) output first, falling back to `mp4v` (plus optional FFmpeg transcode if `ffmpeg` binary is available on `PATH`) and exposing the output via `st.download_button` even if browser inline playback is unsupported by local codecs.
  - Guarantees `cap.release()`, `writer.release()`, and temporary file cleanup in `try ... finally`.

### 4.3 OCR & Postprocessing Layer (`src/ocr/`)
- **`reader.py`**:
  - Defines `BaseOCRReader` abstract interface (`read_plate(image) -> OCRRawResult`) so alternative engines (e.g., PaddleOCR) can be added without modifying `RecognitionService`.
  - Implements `EasyOCRReader` using `easyocr.Reader(['en'], gpu=...)` loaded once, configured with `allowlist` (`ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789`).
  - Handles multi-block detections (common on two-line Indian plates) by sorting bounding boxes top-to-bottom (`y_center` row clustering) then left-to-right (`x_min`).
- **`postprocessor.py`**:
  - Normalizes whitespace and case (`"dl 12 ab 1234"` -> `"DL12AB1234"`).
  - Preserves `raw_ocr_text` verbatim alongside `normalized_text`.
  - Applies **position-aware character disambiguation** *only* when candidate length and segment structure align with known Indian plate slots (e.g., mapping `0->O, 1->I, 8->B` in state/series letter slots and `O->0, I->1, B->8, S->5, Z->2` in RTO/serial digit slots), logging every substitution performed.

### 4.4 Validation & Confidence Layer (`src/validation/`)
- **`plate_validator.py`**:
  - Structural validation against externalized/configurable pattern groups:
    - `standard_civilian`: `^[A-Z]{2}[0-9]{2}[A-Z]{1,3}[0-9]{1,4}$` validated against official Indian State/UT codes (`AN, AP, AR, AS, BR, CG, CH, DD, DL, DN, GA, GJ, HP, HR, JH, JK, KA, KL, LA, LD, MH, ML, MN, MP, MZ, NL, OD, OR, PB, PY, RJ, SK, TN, TR, TS, TG, UK, UP, WB`).
    - `bh_series`: `^[0-9]{2}BH[0-9]{4}[A-Z]{2}$`
    - `diplomatic`: `^[0-9]{1,3}(CD|CC|UN)[0-9]{1,4}[A-Z]?$`
    - `defence_candidate`: `^[0-9]{2}[A-Z][0-9]{5,6}[A-Z]?$` (accounts for omitted broad arrow `↑`)
  - Produces explicit `ValidationStatus` enum:
    - `VALID_STANDARD`
    - `VALID_BH_SERIES`
    - `VALID_DIPLOMATIC`
    - `CANDIDATE_DEFENCE`
    - `PARTIAL_OR_UNCERTAIN`
    - `INVALID_FORMAT`
    - `EMPTY_OCR`
  - **Confidence Policy:** Never averages `detection_confidence` and `ocr_confidence` as calibrated accuracy. Exposes:
    - `detection_confidence` (float `[0, 1]`)
    - `ocr_confidence` (float `[0, 1]`)
    - `validation_status` (enum)
    - `heuristic_quality_score` (explicitly labeled heuristic indicator: e.g., `0.4 * det_conf + 0.4 * ocr_conf + 0.2 * format_bonus`, documented as non-calibrated).
    - `needs_review` boolean flag when any confidence falls below threshold or validation fails.

### 4.5 Tracking & Consensus Layer (`src/tracking/`)
- **`vehicle_tracker.py`**:
  - Associates frame-level plate boxes using ByteTrack (`track_id`) with an automatic pure-IoU fallback tracker.
  - Accumulates per-track OCR candidates over time and selects the winning plate string by weighted voting (`sum(ocr_conf * format_weight)` across frames).
  - Enforces a configurable `duplicate_window_seconds` (e.g., 30 seconds) before emitting a new database detection for the same normalized plate.

### 4.6 Persistence Layer (`src/database/`)
SQLite with SQLAlchemy 2.0 ORM, parameterized queries, and indexes:

| Table | Key Columns | Indexes | Purpose |
| :--- | :--- | :--- | :--- |
| **`detections`** | `id`, `detection_uuid`, `recognized_text`, `raw_ocr_text`, `corrected_text_manual`, `detection_confidence`, `ocr_confidence`, `heuristic_quality_score`, `validation_status`, `review_status` (`Pending Review` / `Verified` / `Rejected` / `Needs Correction`), `source_type` (`image` / `video`), `source_filename`, `frame_timestamp_sec`, `processing_duration_ms`, `annotated_image_path`, `crop_image_path`, `model_version`, `created_at` | `detection_uuid` (unique), `recognized_text`, `validation_status`, `review_status`, `created_at` | Stores each detection event without mutating `raw_ocr_text` on manual edits |
| **`vehicles`** | `id`, `normalized_registration_number` (unique), `first_seen_at`, `last_seen_at`, `total_observations` | `normalized_registration_number` (unique), `last_seen_at` | Tracks unique recognized vehicles & aggregate observation counts |
| **`processing_logs`** | `id`, `detection_id` (FK nullable), `batch_uuid`, `processing_stage`, `status`, `error_message`, `timestamp` | `detection_id`, `batch_uuid`, `timestamp` | Audit trail per stage (validation, detection, crop, OCR, DB save) |
| **`model_metadata`** | `id`, `model_name`, `model_version`, `weights_path`, `weights_sha256`, `training_dataset`, `created_at` | `model_name`, `created_at` | Tracks provenance & hash of active detection weights |

---

## 5. Security, Privacy & Output Contract

### 5.1 Security Controls
- **Upload Allowlist & Magic Bytes:** Rejects files whose extension or file header signature (`FF D8 FF` JPEG, `89 50 4E 47` PNG, ISO BMFF/RIFF/QuickTime video signatures) do not match allowed media types.
- **Size Caps:** Default max upload size (e.g., 10 MB for images, 100 MB for videos — configurable in `config/settings.yaml`).
- **Path Safety:** Internal outputs use UUID4 names under `outputs/{annotated,crops,processed_videos}/`; user filenames are sanitized (`Path(name).name`) for display only and never joined directly to filesystem paths.
- **Sanitized Error Messages:** UI renders safe operational messages while internal stack traces go only to rotating logs (`logs/app.log`).
- **No Raw DB Download:** SQLite file path is never exposed as a static download or raw SQL input in Streamlit.

### 5.2 Image Recognition Service Output Contract (Illustrative Schema)
```json
{
  "status": "success",
  "detection_id": "DET-001",
  "detection_uuid": "a4f3b9c2-...",
  "registration_number": "DL12AB1234",
  "raw_ocr_text": "DL 12 AB 1234",
  "detection_confidence": 0.96,
  "ocr_confidence": 0.91,
  "heuristic_quality_score": 0.948,
  "validation_status": "valid_standard",
  "review_status": "Pending Review",
  "processing_time_ms": 245,
  "source_type": "image",
  "annotated_image_path": "outputs/annotated/a4f3b9c2.jpg",
  "crop_image_path": "outputs/crops/a4f3b9c2_0.jpg"
}
```
*(Exact values are always populated from live inference and database insertion — never hardcoded.)*
