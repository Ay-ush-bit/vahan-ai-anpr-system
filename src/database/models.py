"""SQLAlchemy 2.0 ORM models for VahanAI detections, vehicles, logs, and model metadata."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from sqlalchemy import DateTime, Float, ForeignKey, Index, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utc_now() -> datetime:
    """Return timezone-aware UTC timestamp."""
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    """Declarative base for all ORM tables."""


class Detection(Base):
    """Persisted license plate detection and OCR recognition record."""

    __tablename__ = "detections"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    detection_uuid: Mapped[str] = mapped_column(
        String(64), unique=True, nullable=False, index=True
    )
    recognized_text: Mapped[Optional[str]] = mapped_column(
        String(32), nullable=True, index=True
    )
    raw_ocr_text: Mapped[str] = mapped_column(String(128), nullable=False, default="")
    corrected_text_manual: Mapped[Optional[str]] = mapped_column(
        String(32), nullable=True
    )
    detection_confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    ocr_confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    heuristic_quality_score: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    validation_status: Mapped[str] = mapped_column(
        String(40), nullable=False, index=True
    )
    review_status: Mapped[str] = mapped_column(
        String(32), nullable=False, default="Pending Review", index=True
    )
    source_type: Mapped[str] = mapped_column(String(16), nullable=False)
    source_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    frame_timestamp_sec: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    processing_duration_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    annotated_image_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    crop_image_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)
    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now, index=True
    )

    processing_logs: Mapped[list["ProcessingLog"]] = relationship(
        back_populates="detection",
        cascade="all, delete-orphan",
    )

    __table_args__ = (
        Index("ix_detections_text_ts", "recognized_text", "timestamp"),
        Index("ix_detections_val_review", "validation_status", "review_status"),
    )


class Vehicle(Base):
    """Aggregated unique recognized registration numbers across observations."""

    __tablename__ = "vehicles"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    normalized_registration_number: Mapped[str] = mapped_column(
        String(32), unique=True, nullable=False, index=True
    )
    first_seen_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now
    )
    last_seen_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now, index=True
    )
    total_observations: Mapped[int] = mapped_column(Integer, nullable=False, default=1)


class ProcessingLog(Base):
    """Per-stage processing telemetry and error audit trail."""

    __tablename__ = "processing_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    detection_id: Mapped[Optional[int]] = mapped_column(
        ForeignKey("detections.id", ondelete="CASCADE"), nullable=True, index=True
    )
    batch_uuid: Mapped[Optional[str]] = mapped_column(
        String(64), nullable=True, index=True
    )
    processing_stage: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now, index=True
    )

    detection: Mapped[Optional["Detection"]] = relationship(
        back_populates="processing_logs"
    )


class ModelMetadata(Base):
    """Provenance record for detection models loaded by the application."""

    __tablename__ = "model_metadata"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_name: Mapped[str] = mapped_column(String(128), nullable=False, index=True)
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)
    weights_path: Mapped[str] = mapped_column(String(512), nullable=False)
    weights_sha256: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    training_dataset: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, default=utc_now, index=True
    )
