"""Parameterized repository operations for detections, vehicles, logs, and metrics."""

from __future__ import annotations

import csv
import io
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Sequence

from sqlalchemy import Select, delete, func, select

from src.database.connection import DatabaseManager
from src.database.models import Detection, ModelMetadata, ProcessingLog, Vehicle, utc_now
from src.validation.plate_validator import ReviewStatus, ValidationStatus


def _ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _escape_csv_cell(value: object) -> str:
    """Neutralize leading spreadsheet formula characters (`=`, `+`, `-`, `@`)."""
    text = "" if value is None else str(value)
    if text and text[0] in ("=", "+", "-", "@", "\t", "\r"):
        return f"'{text}"
    return text


@dataclass(frozen=True)
class SavedDetectionResult:
    """Outcome of storing a single plate observation."""

    detection: Detection
    is_duplicate: bool


@dataclass(frozen=True)
class DashboardMetrics:
    """Real SQLite summary metrics for the Streamlit Home Dashboard."""

    total_processed_images: int
    total_detected_plates: int
    unique_recognized_numbers: int
    successful_ocr_readings: int
    low_confidence_detections: int
    validation_breakdown: dict[str, int]
    daily_counts: list[tuple[str, int]]
    recent_detections: list[Detection]


class DetectionRepository:
    """Repository providing parameterized CRUD, search, dedup, CSV export, and retention."""

    def __init__(self, db_manager: DatabaseManager) -> None:
        self._db = db_manager

    def close(self) -> None:
        """Dispose underlying SQLAlchemy database engine."""
        self._db.dispose()

    def register_model_metadata(
        self,
        model_name: str,
        model_version: str,
        weights_path: str,
        weights_sha256: str | None = None,
        training_dataset: str | None = None,
    ) -> ModelMetadata:
        """Record active model provenance idempotently by name, version, and SHA-256."""
        with self._db.session_scope() as session:
            existing = session.execute(
                select(ModelMetadata).where(
                    ModelMetadata.model_name == model_name,
                    ModelMetadata.model_version == model_version,
                    ModelMetadata.weights_sha256 == weights_sha256,
                )
            ).scalar_one_or_none()
            if existing is not None:
                return existing

            record = ModelMetadata(
                model_name=model_name,
                model_version=model_version,
                weights_path=weights_path,
                weights_sha256=weights_sha256,
                training_dataset=training_dataset,
            )
            session.add(record)
            session.flush()
            session.refresh(record)
            return record

    def log_processing_stage(
        self,
        processing_stage: str,
        status: str,
        error_message: str | None = None,
        detection_id: int | None = None,
        batch_uuid: str | None = None,
    ) -> ProcessingLog:
        """Persist a stage-level processing or error log row."""
        with self._db.session_scope() as session:
            entry = ProcessingLog(
                detection_id=detection_id,
                batch_uuid=batch_uuid,
                processing_stage=processing_stage,
                status=status,
                error_message=error_message,
            )
            session.add(entry)
            session.flush()
            session.refresh(entry)
            return entry

    def save_detection(
        self,
        *,
        recognized_text: str | None,
        raw_ocr_text: str,
        detection_confidence: float,
        ocr_confidence: float,
        heuristic_quality_score: float,
        validation_status: str,
        review_status: str,
        source_type: str,
        source_filename: str,
        processing_duration_ms: float,
        model_version: str,
        annotated_image_path: str | None = None,
        crop_image_path: str | None = None,
        frame_timestamp_sec: float | None = None,
        batch_uuid: str | None = None,
        duplicate_window_seconds: int = 0,
        observed_at: datetime | None = None,
    ) -> SavedDetectionResult:
        """Persist a detection, maintain unique vehicles, and suppress recent duplicates."""
        now = _ensure_utc(observed_at) if observed_at else utc_now()
        clean_text = recognized_text.strip() if recognized_text else None

        with self._db.session_scope() as session:
            if clean_text and duplicate_window_seconds > 0:
                cutoff = now - timedelta(seconds=duplicate_window_seconds)
                recent = session.execute(
                    select(Detection)
                    .where(
                        Detection.recognized_text == clean_text,
                        Detection.timestamp >= cutoff,
                    )
                    .order_by(Detection.timestamp.desc())
                    .limit(1)
                ).scalar_one_or_none()

                if recent is not None:
                    vehicle = session.execute(
                        select(Vehicle).where(
                            Vehicle.normalized_registration_number == clean_text
                        )
                    ).scalar_one_or_none()
                    if vehicle is not None:
                        vehicle.last_seen_at = now
                    session.add(
                        ProcessingLog(
                            detection_id=recent.id,
                            batch_uuid=batch_uuid,
                            processing_stage="duplicate_check",
                            status="suppressed",
                            error_message=(
                                f"Suppressed duplicate entry for '{clean_text}' within "
                                f"{duplicate_window_seconds}s window."
                            ),
                            timestamp=now,
                        )
                    )
                    session.flush()
                    return SavedDetectionResult(detection=recent, is_duplicate=True)

            detection = Detection(
                detection_uuid=uuid.uuid4().hex,
                recognized_text=clean_text,
                raw_ocr_text=raw_ocr_text,
                detection_confidence=float(detection_confidence),
                ocr_confidence=float(ocr_confidence),
                heuristic_quality_score=float(heuristic_quality_score),
                validation_status=validation_status,
                review_status=review_status,
                source_type=source_type,
                source_filename=source_filename,
                frame_timestamp_sec=frame_timestamp_sec,
                processing_duration_ms=float(processing_duration_ms),
                annotated_image_path=annotated_image_path,
                crop_image_path=crop_image_path,
                model_version=model_version,
                timestamp=now,
            )
            session.add(detection)
            session.flush()

            if clean_text:
                vehicle = session.execute(
                    select(Vehicle).where(
                        Vehicle.normalized_registration_number == clean_text
                    )
                ).scalar_one_or_none()
                if vehicle is None:
                    session.add(
                        Vehicle(
                            normalized_registration_number=clean_text,
                            first_seen_at=now,
                            last_seen_at=now,
                            total_observations=1,
                        )
                    )
                else:
                    vehicle.last_seen_at = now
                    vehicle.total_observations += 1

            session.add(
                ProcessingLog(
                    detection_id=detection.id,
                    batch_uuid=batch_uuid,
                    processing_stage="persistence",
                    status="success",
                    timestamp=now,
                )
            )
            session.flush()
            session.refresh(detection)
            return SavedDetectionResult(detection=detection, is_duplicate=False)

    def update_review_status(
        self,
        detection_uuid: str,
        review_status: ReviewStatus | str,
        manual_correction: str | None = None,
    ) -> Detection | None:
        """Update human review status and optional manual correction non-destructively.

        Never overwrites `raw_ocr_text`.
        """
        status_value = (
            review_status.value
            if isinstance(review_status, ReviewStatus)
            else str(review_status)
        )
        with self._db.session_scope() as session:
            record = session.execute(
                select(Detection).where(Detection.detection_uuid == detection_uuid)
            ).scalar_one_or_none()
            if record is None:
                return None

            record.review_status = status_value
            if manual_correction is not None:
                cleaned = manual_correction.strip().upper()
                record.corrected_text_manual = cleaned or None

            session.add(
                ProcessingLog(
                    detection_id=record.id,
                    processing_stage="manual_review",
                    status="updated",
                    error_message=f"Review status set to '{status_value}'.",
                )
            )
            session.flush()
            session.refresh(record)
            return record

    def _build_search_query(
        self,
        plate_query: str = "",
        start_date: datetime | None = None,
        end_date: datetime | None = None,
        min_det_confidence: float = 0.0,
        min_ocr_confidence: float = 0.0,
        validation_statuses: Sequence[str] | None = None,
        review_statuses: Sequence[str] | None = None,
        sort_desc: bool = True,
    ) -> Select[tuple[Detection]]:
        stmt = select(Detection)

        if plate_query.strip():
            pattern = f"%{plate_query.strip().upper()}%"
            stmt = stmt.where(
                Detection.recognized_text.ilike(pattern)
                | Detection.raw_ocr_text.ilike(pattern)
                | Detection.corrected_text_manual.ilike(pattern)
            )
        if start_date is not None:
            stmt = stmt.where(Detection.timestamp >= _ensure_utc(start_date))
        if end_date is not None:
            stmt = stmt.where(Detection.timestamp <= _ensure_utc(end_date))
        if min_det_confidence > 0.0:
            stmt = stmt.where(Detection.detection_confidence >= min_det_confidence)
        if min_ocr_confidence > 0.0:
            stmt = stmt.where(Detection.ocr_confidence >= min_ocr_confidence)
        if validation_statuses:
            stmt = stmt.where(Detection.validation_status.in_(list(validation_statuses)))
        if review_statuses:
            stmt = stmt.where(Detection.review_status.in_(list(review_statuses)))

        order_col = Detection.timestamp.desc() if sort_desc else Detection.timestamp.asc()
        return stmt.order_by(order_col, Detection.id.desc())

    def search_detections(
        self,
        plate_query: str = "",
        start_date: datetime | None = None,
        end_date: datetime | None = None,
        min_det_confidence: float = 0.0,
        min_ocr_confidence: float = 0.0,
        validation_statuses: Sequence[str] | None = None,
        review_statuses: Sequence[str] | None = None,
        sort_desc: bool = True,
        limit: int = 200,
    ) -> list[Detection]:
        """Query detection history with parameterized filters and sorting."""
        stmt = self._build_search_query(
            plate_query=plate_query,
            start_date=start_date,
            end_date=end_date,
            min_det_confidence=min_det_confidence,
            min_ocr_confidence=min_ocr_confidence,
            validation_statuses=validation_statuses,
            review_statuses=review_statuses,
            sort_desc=sort_desc,
        ).limit(max(1, int(limit)))

        with self._db.session_scope() as session:
            return list(session.execute(stmt).scalars().all())

    def export_detections_csv(
        self,
        detections: Sequence[Detection] | None = None,
        **search_kwargs,  # noqa: ANN003
    ) -> str:
        """Serialize filtered or provided Detection rows to safe CSV text."""
        rows = (
            list(detections)
            if detections is not None
            else self.search_detections(**search_kwargs)
        )
        buffer = io.StringIO()
        writer = csv.writer(buffer)
        writer.writerow(
            [
                "id",
                "detection_uuid",
                "recognized_text",
                "raw_ocr_text",
                "corrected_text_manual",
                "detection_confidence",
                "ocr_confidence",
                "heuristic_quality_score",
                "validation_status",
                "review_status",
                "source_type",
                "source_filename",
                "frame_timestamp_sec",
                "processing_duration_ms",
                "model_version",
                "timestamp",
            ]
        )
        for row in rows:
            writer.writerow(
                [
                    row.id,
                    _escape_csv_cell(row.detection_uuid),
                    _escape_csv_cell(row.recognized_text),
                    _escape_csv_cell(row.raw_ocr_text),
                    _escape_csv_cell(row.corrected_text_manual),
                    f"{row.detection_confidence:.4f}",
                    f"{row.ocr_confidence:.4f}",
                    f"{row.heuristic_quality_score:.4f}",
                    _escape_csv_cell(row.validation_status),
                    _escape_csv_cell(row.review_status),
                    _escape_csv_cell(row.source_type),
                    _escape_csv_cell(row.source_filename),
                    "" if row.frame_timestamp_sec is None else f"{row.frame_timestamp_sec:.2f}",
                    f"{row.processing_duration_ms:.2f}",
                    _escape_csv_cell(row.model_version),
                    row.timestamp.isoformat() if row.timestamp else "",
                ]
            )
        return buffer.getvalue()

    def get_dashboard_metrics(
        self,
        recent_limit: int = 10,
        low_confidence_threshold: float = 0.60,
    ) -> DashboardMetrics:
        """Aggregate real database statistics for the Home Dashboard."""
        with self._db.session_scope() as session:
            total_plates = int(
                session.execute(select(func.count(Detection.id))).scalar_one() or 0
            )

            # Distinct image batches from logs (covers zero-plate images too) fallback to detections
            logged_batches = int(
                session.execute(
                    select(func.count(func.distinct(ProcessingLog.batch_uuid))).where(
                        ProcessingLog.processing_stage.in_(
                            ["image_pipeline", "image_complete", "no_plates_detected"]
                        ),
                        ProcessingLog.batch_uuid.is_not(None),
                    )
                ).scalar_one()
                or 0
            )
            distinct_image_files = int(
                session.execute(
                    select(func.count(func.distinct(Detection.annotated_image_path))).where(
                        Detection.source_type == "image",
                        Detection.annotated_image_path.is_not(None),
                    )
                ).scalar_one()
                or 0
            )
            total_images = max(logged_batches, distinct_image_files)

            unique_vehicles = int(
                session.execute(select(func.count(Vehicle.id))).scalar_one() or 0
            )

            successful_ocr = int(
                session.execute(
                    select(func.count(Detection.id)).where(
                        Detection.recognized_text.is_not(None),
                        Detection.recognized_text != "",
                        Detection.validation_status != ValidationStatus.EMPTY_OCR.value,
                    )
                ).scalar_one()
                or 0
            )

            low_conf = int(
                session.execute(
                    select(func.count(Detection.id)).where(
                        (Detection.review_status == ReviewStatus.NEEDS_CORRECTION.value)
                        | (Detection.ocr_confidence < low_confidence_threshold)
                        | (Detection.detection_confidence < low_confidence_threshold)
                    )
                ).scalar_one()
                or 0
            )

            breakdown_rows = session.execute(
                select(Detection.validation_status, func.count(Detection.id)).group_by(
                    Detection.validation_status
                )
            ).all()
            breakdown = {str(status): int(cnt) for status, cnt in breakdown_rows}

            day_expr = func.date(Detection.timestamp)
            daily_rows = session.execute(
                select(day_expr, func.count(Detection.id))
                .group_by(day_expr)
                .order_by(day_expr.asc())
            ).all()
            daily_counts = [(str(day), int(cnt)) for day, cnt in daily_rows if day is not None]

            recent = list(
                session.execute(
                    select(Detection)
                    .order_by(Detection.timestamp.desc(), Detection.id.desc())
                    .limit(max(1, int(recent_limit)))
                )
                .scalars()
                .all()
            )

        return DashboardMetrics(
            total_processed_images=total_images,
            total_detected_plates=total_plates,
            unique_recognized_numbers=unique_vehicles,
            successful_ocr_readings=successful_ocr,
            low_confidence_detections=low_conf,
            validation_breakdown=breakdown,
            daily_counts=daily_counts,
            recent_detections=recent,
        )

    def purge_expired_records(
        self,
        retention_days: int,
        now: datetime | None = None,
    ) -> int:
        """Delete detection records and standalone logs older than `retention_days`."""
        if retention_days <= 0:
            raise ValueError("retention_days must be greater than 0")

        ref_now = _ensure_utc(now) if now else utc_now()
        cutoff = ref_now - timedelta(days=retention_days)

        with self._db.session_scope() as session:
            det_res = session.execute(
                delete(Detection).where(Detection.timestamp < cutoff)
            )
            session.execute(
                delete(ProcessingLog).where(
                    ProcessingLog.detection_id.is_(None),
                    ProcessingLog.timestamp < cutoff,
                )
            )
            return int(det_res.rowcount or 0)
