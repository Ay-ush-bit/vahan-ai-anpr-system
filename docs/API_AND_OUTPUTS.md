# Service API, Input/Output Contracts & Database Schema (VahanAI)

---

## 1. Media Input Contract

| Input Type | Allowed Extensions | Magic-Byte Validation | Default Limits (`config/settings.yaml`) |
| :--- | :--- | :--- | :--- |
| **Image** | `.jpg`, `.jpeg`, `.png` | JPEG (`FF D8 FF`), PNG (`89 50 4E 47 0D 0A 1A 0A`) | Max `10 MB`, Max `4096 x 4096` px |
| **Video** | `.mp4`, `.avi`, `.mov` | ISO BMFF (`ftyp`), RIFF (`RIFF....AVI `), QuickTime atoms | Max `100 MB` |

Invalid, empty, oversized, or header-spoofed files are rejected before CV/OCR execution with `status: "validation_error"`.

---

## 2. Python Service Layer Interface (`src/services/recognition_service.py`)

### 2.1 `RecognitionService.process_image_bytes(...) -> ImageRecognitionResponse`
- **Inputs:** `data: bytes`, `filename: str`, optional `conf_threshold`, `ocr_threshold`, `duplicate_window_seconds`.
- **Statuses:** `"success"`, `"no_plates_detected"`, `"model_unavailable"`, `"validation_error"`, `"error"`.
- **Contract Payload (`response.to_contract_dict()` — Illustrative Schema Only):**
```json
{
  "status": "success",
  "detection_id": "DET-0001",
  "registration_number": "DL12AB1234",
  "raw_ocr_text": "DL 12 AB 1234",
  "detection_confidence": 0.96,
  "ocr_confidence": 0.91,
  "validation_status": "valid_standard",
  "processing_time_ms": 245.12,
  "source_type": "image"
}
```
*(All values in live execution originate strictly from YOLO inference, EasyOCR, validation, and SQLite persistence.)*

### 2.2 `RecognitionService.process_video_bytes(...) -> VideoRecognitionResponse`
- **Inputs:** `data: bytes`, `filename: str`, optional `frame_stride`, `conf_threshold`, `ocr_threshold`, `duplicate_window_seconds`, `progress_callback(ratio, current, total)`.
- **Contract Payload (`response.to_contract_dict()` — Illustrative Schema Only):**
```json
{
  "status": "success",
  "source_type": "video",
  "annotated_video_path": "outputs/processed_videos/annotated_abc123.mp4",
  "unique_plate_observations": [
    {
      "detection_id": "DET-0002",
      "track_id": 1,
      "registration_number": "MH01BC5678",
      "raw_ocr_text": "MH 01 BC 5678",
      "first_seen_sec": 0.0,
      "last_seen_sec": 1.2,
      "frame_observations": 4,
      "detection_confidence": 0.94,
      "ocr_confidence": 0.92,
      "validation_status": "valid_standard",
      "is_duplicate": false
    }
  ],
  "processing_statistics": {
    "processing_time_ms": 1450.5,
    "video_duration_sec": 2.0,
    "fps": 24.0,
    "total_frames": 48,
    "sampled_frames": 16,
    "processing_fps": 33.1,
    "codec_used": "mp4v"
  }
}
```

### 2.3 Confidence & Review Semantics
- `detection_confidence` and `ocr_confidence` are reported independently in `[0.0, 1.0]`.
- `heuristic_quality_score` is explicitly documented as a non-calibrated ranking heuristic (`0.40 * det + 0.40 * ocr + 0.20 * format_bonus`).
- `validation_status`: `valid_standard`, `valid_bh_series`, `valid_diplomatic`, `candidate_defence`, `partial_or_uncertain`, `invalid_format`, `empty_ocr`.
- `review_status`: `Pending Review`, `Verified`, `Rejected`, `Needs Correction`. Manual corrections write to `corrected_text_manual` and never mutate `raw_ocr_text`.

---

## 3. SQLite Database Schema (`src/database/models.py`)

| Table | Key Columns | Purpose |
| :--- | :--- | :--- |
| `detections` | `id`, `detection_uuid`, `recognized_text`, `raw_ocr_text`, `corrected_text_manual`, `detection_confidence`, `ocr_confidence`, `heuristic_quality_score`, `validation_status`, `review_status`, `source_type`, `source_filename`, `frame_timestamp_sec`, `processing_duration_ms`, `annotated_image_path`, `crop_image_path`, `model_version`, `timestamp` | Stores every persisted detection event without mutating raw OCR |
| `vehicles` | `id`, `normalized_registration_number`, `first_seen_at`, `last_seen_at`, `total_observations` | Unique plate observation counter & recency |
| `processing_logs` | `id`, `detection_id`, `batch_uuid`, `processing_stage`, `status`, `error_message`, `timestamp` | Per-stage processing & error audit trail |
| `model_metadata` | `id`, `model_name`, `model_version`, `weights_path`, `weights_sha256`, `training_dataset`, `created_at` | Provenance of loaded plate detector weights |

CSV exports from `DetectionRepository.export_detections_csv()` escape leading `=`, `+`, `-`, `@` characters to mitigate CSV spreadsheet injection.
