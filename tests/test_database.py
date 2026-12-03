"""Unit tests for SQLite/SQLAlchemy database models, repository, CSV export, and errors."""

from __future__ import annotations

import csv
import io
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from sqlalchemy import text

from src.database import DatabaseError, DatabaseManager, DetectionRepository
from src.validation import ReviewStatus, ValidationStatus


def _create_repo(db_path: str | Path = ":memory:") -> tuple[DatabaseManager, DetectionRepository]:
    manager = DatabaseManager(sqlite_path=db_path)
    manager.init_db()
    return manager, DetectionRepository(manager)


def test_save_detection_vehicle_tracking_and_duplicate_suppression(tmp_path: Path) -> None:
    """Persists detections, updates Vehicle counts, and suppresses duplicates in window."""
    db_file = tmp_path / "test_anpr.db"
    manager, repo = _create_repo(db_file)
    try:
        repo.register_model_metadata(
            model_name="vahanai_plate_detector",
            model_version="0.3.0",
            weights_path="yolo_plate_baseline.pt",
            weights_sha256="deadbeef1234",
        )
        # Idempotent second registration
        repo.register_model_metadata(
            model_name="vahanai_plate_detector",
            model_version="0.3.0",
            weights_path="yolo_plate_baseline.pt",
            weights_sha256="deadbeef1234",
        )

        t0 = datetime(2026, 12, 3, 10, 0, 0, tzinfo=timezone.utc)
        res1 = repo.save_detection(
            recognized_text="DL12AB1234",
            raw_ocr_text="DL 12 AB 1234",
            detection_confidence=0.95,
            ocr_confidence=0.90,
            heuristic_quality_score=0.94,
            validation_status=ValidationStatus.VALID_STANDARD.value,
            review_status=ReviewStatus.PENDING_REVIEW.value,
            source_type="image",
            source_filename="car1.jpg",
            processing_duration_ms=210.5,
            model_version="0.3.0",
            annotated_image_path="outputs/annotated/a1.jpg",
            batch_uuid="batch1",
            duplicate_window_seconds=30,
            observed_at=t0,
        )
        assert res1.is_duplicate is False

        # Same plate 10 seconds later -> suppressed inside 30s window
        res2 = repo.save_detection(
            recognized_text="DL12AB1234",
            raw_ocr_text="DL 12 AB 1234",
            detection_confidence=0.92,
            ocr_confidence=0.88,
            heuristic_quality_score=0.92,
            validation_status=ValidationStatus.VALID_STANDARD.value,
            review_status=ReviewStatus.PENDING_REVIEW.value,
            source_type="video",
            source_filename="clip1.mp4",
            processing_duration_ms=120.0,
            model_version="0.3.0",
            batch_uuid="batch2",
            duplicate_window_seconds=30,
            observed_at=t0 + timedelta(seconds=10),
        )
        assert res2.is_duplicate is True
        assert res2.detection.id == res1.detection.id

        # Same plate 45 seconds later -> new detection stored & vehicle count incremented
        res3 = repo.save_detection(
            recognized_text="DL12AB1234",
            raw_ocr_text="DL12AB1234",
            detection_confidence=0.91,
            ocr_confidence=0.89,
            heuristic_quality_score=0.92,
            validation_status=ValidationStatus.VALID_STANDARD.value,
            review_status=ReviewStatus.PENDING_REVIEW.value,
            source_type="image",
            source_filename="car1_later.jpg",
            processing_duration_ms=190.0,
            model_version="0.3.0",
            annotated_image_path="outputs/annotated/a2.jpg",
            batch_uuid="batch3",
            duplicate_window_seconds=30,
            observed_at=t0 + timedelta(seconds=45),
        )
        assert res3.is_duplicate is False
        assert res3.detection.id != res1.detection.id

        metrics = repo.get_dashboard_metrics()
        assert metrics.total_detected_plates == 2
        assert metrics.unique_recognized_numbers == 1
        assert metrics.successful_ocr_readings == 2
    finally:
        manager.dispose()


def test_manual_review_preserves_raw_ocr_and_csv_sanitizes() -> None:
    """Manual review preserves raw_ocr_text and CSV export neutralizes formula cells."""
    manager, repo = _create_repo(":memory:")
    try:
        saved = repo.save_detection(
            recognized_text="MH01BC5678",
            raw_ocr_text="MH 01 BC 567B",
            detection_confidence=0.89,
            ocr_confidence=0.52,
            heuristic_quality_score=0.644,
            validation_status=ValidationStatus.VALID_STANDARD.value,
            review_status=ReviewStatus.NEEDS_CORRECTION.value,
            source_type="image",
            source_filename="=evil_formula.jpg",
            processing_duration_ms=150.0,
            model_version="0.3.0",
        )

        updated = repo.update_review_status(
            detection_uuid=saved.detection.detection_uuid,
            review_status=ReviewStatus.VERIFIED,
            manual_correction="MH01BC5678",
        )
        assert updated is not None
        assert updated.review_status == ReviewStatus.VERIFIED.value
        assert updated.corrected_text_manual == "MH01BC5678"
        # Critical rule: original raw_ocr_text is never overwritten
        assert updated.raw_ocr_text == "MH 01 BC 567B"

        rows = repo.search_detections(plate_query="MH01")
        assert len(rows) == 1

        csv_text = repo.export_detections_csv(rows)
        parsed = list(csv.reader(io.StringIO(csv_text)))
        assert len(parsed) == 2
        source_col_idx = parsed[0].index("source_filename")
        assert parsed[1][source_col_idx] == "'=evil_formula.jpg"
    finally:
        manager.dispose()


def test_search_filters_retention_and_database_errors() -> None:
    """Tests date/confidence filters, retention purge, and explicit DatabaseError."""
    manager, repo = _create_repo(":memory:")
    try:
        old_ts = datetime.now(timezone.utc) - timedelta(days=45)
        new_ts = datetime.now(timezone.utc) - timedelta(days=1)

        repo.save_detection(
            recognized_text="KA03CD5678",
            raw_ocr_text="KA03CD5678",
            detection_confidence=0.90,
            ocr_confidence=0.85,
            heuristic_quality_score=0.90,
            validation_status=ValidationStatus.VALID_STANDARD.value,
            review_status=ReviewStatus.PENDING_REVIEW.value,
            source_type="image",
            source_filename="old.jpg",
            processing_duration_ms=100.0,
            model_version="0.3.0",
            observed_at=old_ts,
        )
        repo.save_detection(
            recognized_text="UP16AB1234",
            raw_ocr_text="UP16AB1234",
            detection_confidence=0.45,
            ocr_confidence=0.40,
            heuristic_quality_score=0.54,
            validation_status=ValidationStatus.VALID_STANDARD.value,
            review_status=ReviewStatus.NEEDS_CORRECTION.value,
            source_type="image",
            source_filename="recent.jpg",
            processing_duration_ms=105.0,
            model_version="0.3.0",
            observed_at=new_ts,
        )

        high_conf = repo.search_detections(min_det_confidence=0.80, min_ocr_confidence=0.80)
        assert [d.recognized_text for d in high_conf] == ["KA03CD5678"]

        needs_corr = repo.search_detections(
            review_statuses=[ReviewStatus.NEEDS_CORRECTION.value]
        )
        assert [d.recognized_text for d in needs_corr] == ["UP16AB1234"]

        purged = repo.purge_expired_records(retention_days=30)
        assert purged == 1
        assert len(repo.search_detections()) == 1

        with pytest.raises(DatabaseError):
            with manager.session_scope() as session:
                session.execute(text("SELECT * FROM non_existent_table"))
    finally:
        manager.dispose()
