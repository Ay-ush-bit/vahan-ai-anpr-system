# Testing Strategy & Verification Report (VahanAI)

---

## 1. Running the Test Suite

From the project root on Windows:

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

To run environment verification independently:

```powershell
.\.venv\Scripts\python.exe scripts\verify_env.py
```

---

## 2. Test Coverage Map

| Test File | Scope & Verified Behaviors |
| :--- | :--- |
| [test_utils.py](../tests/test_utils.py) | YAML config loading, env overrides, threshold bounds, magic-byte validation (JPG/PNG/MP4/AVI/MOV), spoofed/oversized upload rejection, path traversal protection, UUID path generation, retention purge, logger idempotency |
| [test_detection.py](../tests/test_detection.py) | Explicit `WEIGHTS_MISSING` status, rejection of generic 80-class COCO models (`allow_coco_fallback=false`), CUDA/CPU resolution, SHA-256 weight checksum, mocked YOLO box clipping & sorting, invalid frames |
| [test_processing.py](../tests/test_processing.py) | OpenCV byte/file decoding, pixel dimension limits, padded plate cropping, grayscale, Gaussian, bilateral, CLAHE (gray & LAB BGR), adaptive threshold, bicubic resize, 4-point contour perspective warp, debug intermediate saving |
| [test_ocr.py](../tests/test_ocr.py) | Single-load & thread-safe EasyOCR lifecycle, double-line block reading-order sort, empty/broken reader handling, whitespace normalization, position-aware correction preserving `OD`/`KA03AB123`, multi-variant candidate ranking |
| [test_validation.py](../tests/test_validation.py) | Indian State/UT standard plates (1/2/3-letter series), BH series, Diplomatic (`CD`/`CC`/`UN`), Defence candidates, strict vs. relaxed state checks, empty/invalid handling, separate confidence evaluation |
| [test_database.py](../tests/test_database.py) | SQLite ORM schema, `Vehicle` observation counting, duplicate suppression within configurable window, non-destructive manual review (`raw_ocr_text` preserved), search/filter/sort, CSV formula-injection escaping, retention purge, `DatabaseError` propagation |
| [test_tracking.py](../tests/test_tracking.py) | `compute_iou_xyxy`, `IoUFallbackTracker` transient ID maintenance & stale expiry, `TrackConsensusAggregator` weighted multi-frame voting, empty-OCR track handling |
| [test_video.py](../tests/test_video.py) | OpenCV MP4 metadata inspection, `frame_stride` sampling verification, corrupt/spoofed video rejection, end-to-end mocked video recognition with consensus & temp file cleanup, duplicate suppression across video passes, conditional live video test |
| [test_dataset_prep.py](../tests/test_dataset_prep.py) | Corrupted image quarantine, SHA-256 deduplication, missing/invalid YOLO boxes, Pascal VOC XML -> YOLO TXT conversion, leakage detection across train/test splits, blank OCR template generation |
| [test_training_eval.py](../tests/test_training_eval.py) | Levenshtein distance, `CER`/`WER`/Exact Plate Rate/Character Accuracy, pre-flight leakage abort in `train_detector.py`, mock YOLO training artifact generation, multi-variant OCR CSV & end-to-end evaluation |
| [test_integration.py](../tests/test_integration.py) | Full image pipeline persistence & JSON contract, `WEIGHTS_MISSING` / `no_plates_detected` / `validation_error` / `empty_ocr` / `DatabaseError` sanitization, path traversal blocking in `reload_detector`, headless Streamlit `AppTest` navigation across all 5 pages, conditional live image test |

---

## 3. Observed Suite Status & Scope Note

- **Executed on:** Python `3.11.17`, Windows x64, CPU runtime (`torch 2.15.0+cpu`).
- **Automated Suite Outcome:** **57 passed, 2 skipped**.
- **Scope Clarification:**
  - The 57 passing tests cover unit behavior, SQLite persistence, OpenCV image/video container encoding/decoding, dataset/training/evaluation workflows, Streamlit `AppTest` rendering across all 5 pages, and end-to-end pipelines using **mocked YOLO and EasyOCR inference outputs**.
  - The 2 skipped tests (`test_live_inference_integration_when_assets_present` and `test_live_video_integration_when_assets_present`) execute **actual YOLO + EasyOCR inference** once you place plate weights (`models/yolo_plate_best.pt` or `models/yolo_plate_baseline.pt`) and real sample media (`datasets/samples/`).
