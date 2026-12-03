# Changelog

All notable changes to VahanAI are documented in this file.

## [0.6.0] - 2026-12-03 (Phase 6 — Hardening & Release Readiness)
- Hardened `model_loader.py` and `RecognitionService` so user-facing error responses and `ModelLoadResult` never expose absolute host directory paths.
- Added path containment enforcement (`resolve_safe_path`) on runtime model weight reloads and graceful `DatabaseError` handling across `RecognitionService` and Streamlit UI views.
- Added project-local `.streamlit/config.toml` disabling telemetry and preventing external `~/.streamlit/secrets.toml` permission failures.
- Expanded regression test suite (`56 passed, 2 skipped`) and verified live Streamlit HTTP `/_stcore/health` startup (`200 ok`).
- Completed `docs/API_AND_OUTPUTS.md`, `docs/TESTING.md`, `README.md`, and AGPL-3.0 `LICENSE`.

## [0.5.0] - 2026-12-03 (Phase 5 — Dataset, Training & Evaluation Pipeline)
- Implemented `scripts/prepare_dataset.py` with corruption checks, SHA-256 & perceptual `dHash` deduplication, Pascal VOC -> YOLO conversion, anti-leakage auditing, and blank OCR CSV template generation.
- Implemented `scripts/train_detector.py` with pre-flight split/leakage guards and reproducible artifact persistence (`best.pt`, `last.pt`, `training_config.json`, `metrics_summary.json`).
- Implemented `scripts/evaluate_detector.py` computing separate detection (`Precision`, `Recall`, `F1`, `mAP@50`, `mAP@50-95`), OCR (`CER`, `WER`, `Exact Plate Rate`, `Character Accuracy` per preprocessing variant), and end-to-end metrics.
- Added `docs/MODEL_TRAINING.md` and `docs/EVALUATION_REPORT.md`.

## [0.4.0] - 2026-12-03 (Phase 4 — Extended MVP Video Pipeline)
- Implemented transient `IoUFallbackTracker` and `TrackConsensusAggregator` in `src/tracking/vehicle_tracker.py`.
- Implemented OpenCV `video_processor.py` with configurable frame sampling and FourCC codec fallback.
- Integrated `process_video_bytes` into `RecognitionService` with duplicate DB suppression and full interactive `ui/video_page.py`.

## [0.3.0] - 2026-12-03 (Phase 3 — Database, Service & Streamlit MVP)
- Implemented SQLAlchemy 2.0 ORM (`Detection`, `Vehicle`, `ProcessingLog`, `ModelMetadata`) and `DetectionRepository`.
- Implemented `RecognitionService` image pipeline and Streamlit pages (`dashboard`, `image_page`, `history_page`, `settings_page`).

## [0.2.0] - 2026-12-03 (Phase 2 — Core Image CV & OCR Pipeline)
- Implemented explicit YOLO plate model loader, OpenCV image processor/cropper, single-load EasyOCR reader, position-aware postprocessor, and Indian CMVR format validator.

## [0.1.0] - 2026-12-03 (Phase 0 & Phase 1 — Research, Architecture & Environment)
- Completed Phase 0 research, architecture, dataset guide, and 5-commit phased roadmap.
- Configured Python 3.11 `.venv`, pinned `requirements.txt`, YAML configs, rotating logging, and magic-byte file security utilities.
