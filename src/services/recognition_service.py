"""End-to-end recognition service decoupling business logic from UI presentation."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Sequence

import cv2

from src.database import (
    DashboardMetrics,
    DatabaseError,
    DatabaseManager,
    Detection,
    DetectionRepository,
)
from src.detection import ModelLoadResult, ModelStatus, PlateDetector, load_plate_model
from src.ocr import (
    BaseOCRReader,
    EasyOCRReader,
    process_ocr_reading,
    select_best_ocr_candidate,
)
from src.processing import (
    ImageProcessingError,
    crop_plate,
    generate_preprocessing_variants,
    load_image_from_bytes,
)
from src.utils import (
    AppConfig,
    FileValidationError,
    ensure_runtime_directories,
    generate_uuid_filepath,
    get_logger,
    purge_expired_files,
    sanitize_display_filename,
)
from src.validation import PlateValidator, ReviewStatus

_logger = get_logger(__name__)


@dataclass(frozen=True)
class PlateRecognitionItem:
    """Detailed per-plate inference, OCR, validation, and database result."""

    detection_id: str
    detection_uuid: str
    bbox_xyxy: tuple[int, int, int, int]
    registration_number: str
    raw_ocr_text: str
    detection_confidence: float
    ocr_confidence: float
    heuristic_quality_score: float
    heuristic_formula_note: str
    validation_status: str
    validation_notes: str
    review_status: str
    is_low_confidence: bool
    ocr_variant_used: str
    corrections_applied: tuple[str, ...]
    is_duplicate: bool
    crop_image_path: str | None


@dataclass(frozen=True)
class ImageRecognitionResponse:
    """Structured output matching the Section 18 image ANPR contract."""

    status: str
    batch_uuid: str
    source_filename: str
    source_type: str
    processing_time_ms: float
    annotated_image_path: str | None
    plates: list[PlateRecognitionItem] = field(default_factory=list)
    message: str = ""

    def to_contract_dict(self) -> dict[str, object]:
        """Return primary plate payload conforming to the expected JSON contract."""
        primary = self.plates[0] if self.plates else None
        return {
            "status": self.status,
            "detection_id": primary.detection_id if primary else None,
            "registration_number": primary.registration_number if primary else "",
            "raw_ocr_text": primary.raw_ocr_text if primary else "",
            "detection_confidence": primary.detection_confidence if primary else 0.0,
            "ocr_confidence": primary.ocr_confidence if primary else 0.0,
            "validation_status": primary.validation_status if primary else "empty_ocr",
            "processing_time_ms": round(self.processing_time_ms, 2),
            "source_type": self.source_type,
        }


class RecognitionService:
    """Coordinates detection, image enhancement, OCR, validation, and persistence."""

    def __init__(
        self,
        config: AppConfig,
        detector: PlateDetector,
        ocr_reader: BaseOCRReader,
        validator: PlateValidator,
        repository: DetectionRepository,
    ) -> None:
        self._config = config
        self._detector = detector
        self._ocr_reader = ocr_reader
        self._validator = validator
        self._repository = repository

        if self._detector.is_ready and self._detector.load_result.weights_path is not None:
            try:
                self._repository.register_model_metadata(
                    model_name=self._detector.load_result.model_name,
                    model_version=self._detector.load_result.model_version,
                    weights_path=str(self._detector.load_result.weights_path.name),
                    weights_sha256=self._detector.load_result.weights_sha256,
                )
            except DatabaseError as exc:
                _logger.warning("Could not persist model metadata: %s", exc)

    @classmethod
    def from_config(cls, config: AppConfig) -> "RecognitionService":
        """Build a live RecognitionService wired from AppConfig."""
        ensure_runtime_directories(config)

        db_path = Path(config.settings.database.sqlite_path)
        resolved_db = db_path if db_path.is_absolute() else (config.project_root / db_path)
        db_manager = DatabaseManager(
            sqlite_path=resolved_db,
            echo_sql=config.settings.database.echo_sql,
        )
        db_manager.init_db()
        repository = DetectionRepository(db_manager)

        load_result = load_plate_model(config.model, project_root=config.project_root)
        detector = PlateDetector(load_result=load_result, model_config=config.model)

        ocr_storage = config.project_root / "models" / ".easyocr"
        ocr_reader = EasyOCRReader(
            settings=config.settings.ocr,
            device=config.model.device,
            model_storage_directory=ocr_storage,
            eager_load=False,
        )
        validator = PlateValidator(config.settings.validation)

        return cls(
            config=config,
            detector=detector,
            ocr_reader=ocr_reader,
            validator=validator,
            repository=repository,
        )

    @property
    def config(self) -> AppConfig:
        return self._config

    @property
    def repository(self) -> DetectionRepository:
        return self._repository

    def get_model_status(self) -> ModelLoadResult:
        """Return explicit model load status without exposing raw host internals."""
        return self._detector.load_result

    def reload_detector(self, weights_override: str | None = None, device: str | None = None) -> ModelLoadResult:
        """Reload detector weights/device cleanly when settings change."""
        model_cfg = self._config.model
        if weights_override or device:
            from dataclasses import replace

            model_cfg = replace(
                model_cfg,
                weights_path=weights_override or model_cfg.weights_path,
                device=device or model_cfg.device,
            )
            self._config = replace(self._config, model=model_cfg)

        load_result = load_plate_model(model_cfg, project_root=self._config.project_root)
        self._detector = PlateDetector(load_result=load_result, model_config=model_cfg)
        if load_result.is_ready and load_result.weights_path is not None:
            self._repository.register_model_metadata(
                model_name=load_result.model_name,
                model_version=load_result.model_version,
                weights_path=load_result.weights_path.name,
                weights_sha256=load_result.weights_sha256,
            )
        return load_result

    def process_image_bytes(
        self,
        data: bytes,
        filename: str,
        conf_threshold: float | None = None,
        ocr_threshold: float | None = None,
        duplicate_window_seconds: int = 0,
    ) -> ImageRecognitionResponse:
        """Execute full ANPR pipeline on uploaded image bytes and persist results."""
        start = time.perf_counter()
        batch_uuid = uuid.uuid4().hex
        safe_name = sanitize_display_filename(filename)

        # 1. Media & magic-byte validation + OpenCV decode
        try:
            loaded = load_image_from_bytes(
                data=data,
                filename=safe_name,
                max_size_mb=self._config.settings.security.max_image_size_mb,
                max_width=self._config.settings.security.max_image_width,
                max_height=self._config.settings.security.max_image_height,
                allowed_extensions=self._config.settings.security.allowed_image_extensions,
            )
        except (FileValidationError, ImageProcessingError) as exc:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            _logger.warning("Rejected image '%s': %s", safe_name, exc)
            self._safe_log_stage("media_validation", "failed", str(exc), batch_uuid)
            return ImageRecognitionResponse(
                status="validation_error",
                batch_uuid=batch_uuid,
                source_filename=safe_name,
                source_type="image",
                processing_time_ms=round(elapsed_ms, 2),
                annotated_image_path=None,
                message=str(exc),
            )

        # 2. Check explicit model readiness
        if not self._detector.is_ready:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            status_info = self._detector.load_result
            self._safe_log_stage(
                "model_check",
                status_info.status.value,
                "Detection model weights unavailable.",
                batch_uuid,
            )
            return ImageRecognitionResponse(
                status="model_unavailable",
                batch_uuid=batch_uuid,
                source_filename=safe_name,
                source_type="image",
                processing_time_ms=round(elapsed_ms, 2),
                annotated_image_path=None,
                message=(
                    f"Plate detector unavailable ({status_info.status.value}). "
                    "Add custom license plate weights under models/ and reload."
                ),
            )

        # 3. YOLO plate detection
        batch_det = self._detector.detect_image(
            loaded.image,
            conf_threshold=conf_threshold,
            iou_threshold=self._config.model.iou_threshold,
        )
        if not batch_det.success:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            self._safe_log_stage(
                "detection",
                "error",
                batch_det.error_message or "Detection failed",
                batch_uuid,
            )
            return ImageRecognitionResponse(
                status="error",
                batch_uuid=batch_uuid,
                source_filename=safe_name,
                source_type="image",
                processing_time_ms=round(elapsed_ms, 2),
                annotated_image_path=None,
                message=batch_det.error_message or "Plate detection failed.",
            )

        if not batch_det.detections:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            self._safe_log_stage(
                "no_plates_detected",
                "completed",
                f"No plates detected in '{safe_name}'.",
                batch_uuid,
            )
            return ImageRecognitionResponse(
                status="no_plates_detected",
                batch_uuid=batch_uuid,
                source_filename=safe_name,
                source_type="image",
                processing_time_ms=round(elapsed_ms, 2),
                annotated_image_path=None,
                message="No license plate detected above the configured confidence threshold.",
            )

        # 4. Prepare storage paths using randomized UUIDs
        root = self._config.project_root
        crops_dir = root / self._config.settings.storage.crops_dir
        annotated_dir = root / self._config.settings.storage.annotated_dir
        debug_dir = root / self._config.settings.storage.debug_dir

        annotated_path = generate_uuid_filepath(annotated_dir, "jpg", prefix="annotated")
        min_det_conf = (
            conf_threshold
            if conf_threshold is not None
            else self._config.model.confidence_threshold
        )
        min_ocr_conf = (
            ocr_threshold
            if ocr_threshold is not None
            else self._config.settings.ocr.min_confidence
        )

        # 5. Process each detected plate: crop -> preprocess -> OCR -> validate -> persist
        items: list[PlateRecognitionItem] = []
        draw_labels: list[str] = []

        for idx, det in enumerate(batch_det.detections):
            crop = crop_plate(
                loaded.image,
                det.bbox_xyxy,
                padding_ratio=self._config.settings.processing.crop_padding_ratio,
            )
            crop_file = generate_uuid_filepath(crops_dir, "jpg", prefix=f"crop{idx}")
            cv2.imwrite(str(crop_file), crop)
            rel_crop_path = crop_file.relative_to(root).as_posix()

            variants = generate_preprocessing_variants(
                crop,
                settings=self._config.settings.processing,
                enabled_variants=self._config.settings.ocr.candidate_variants,
                debug_output_dir=debug_dir,
                debug_prefix=f"{batch_uuid[:8]}_{idx}",
            )

            candidates = []
            for variant in variants:
                reading = self._ocr_reader.read_text(
                    variant.image, variant_name=variant.name
                )
                candidates.append(
                    process_ocr_reading(
                        reading,
                        enable_position_aware_correction=(
                            self._config.settings.ocr.enable_position_aware_correction
                        ),
                    )
                )

            best_ocr = select_best_ocr_candidate(
                candidates,
                validator_fn=lambda txt: self._validator.validate(txt).is_valid_format,
            )
            validation = self._validator.validate(best_ocr.corrected_text)
            conf_eval = self._validator.evaluate_confidence(
                detection_confidence=det.confidence,
                ocr_confidence=best_ocr.ocr_confidence,
                validation=validation,
                min_det_confidence=min_det_conf,
                min_ocr_confidence=min_ocr_conf,
            )

            elapsed_so_far = (time.perf_counter() - start) * 1000.0
            rel_annotated_path = annotated_path.relative_to(root).as_posix()

            saved = self._repository.save_detection(
                recognized_text=validation.normalized_text or None,
                raw_ocr_text=best_ocr.raw_ocr_text,
                detection_confidence=conf_eval.detection_confidence,
                ocr_confidence=conf_eval.ocr_confidence,
                heuristic_quality_score=conf_eval.heuristic_quality_score,
                validation_status=validation.validation_status.value,
                review_status=conf_eval.recommended_review_status.value,
                source_type="image",
                source_filename=safe_name,
                processing_duration_ms=round(elapsed_so_far, 2),
                model_version=batch_det.model_version,
                annotated_image_path=rel_annotated_path,
                crop_image_path=rel_crop_path,
                batch_uuid=batch_uuid,
                duplicate_window_seconds=duplicate_window_seconds,
            )

            display_text = validation.normalized_text or "UNREADABLE"
            draw_labels.append(f"{display_text} ({det.confidence:.2f})")
            items.append(
                PlateRecognitionItem(
                    detection_id=f"DET-{saved.detection.id:04d}",
                    detection_uuid=saved.detection.detection_uuid,
                    bbox_xyxy=det.bbox_xyxy,
                    registration_number=validation.normalized_text,
                    raw_ocr_text=best_ocr.raw_ocr_text,
                    detection_confidence=conf_eval.detection_confidence,
                    ocr_confidence=conf_eval.ocr_confidence,
                    heuristic_quality_score=conf_eval.heuristic_quality_score,
                    heuristic_formula_note=conf_eval.heuristic_formula_note,
                    validation_status=validation.validation_status.value,
                    validation_notes=validation.notes,
                    review_status=saved.detection.review_status,
                    is_low_confidence=conf_eval.is_low_confidence,
                    ocr_variant_used=best_ocr.variant_name,
                    corrections_applied=best_ocr.corrections_applied,
                    is_duplicate=saved.is_duplicate,
                    crop_image_path=rel_crop_path,
                )
            )

        annotated_img = PlateDetector.draw_detections(
            loaded.image, batch_det.detections, labels=draw_labels
        )
        cv2.imwrite(str(annotated_path), annotated_img)

        total_ms = round((time.perf_counter() - start) * 1000.0, 2)
        self._safe_log_stage(
            "image_pipeline",
            "success",
            f"Processed '{safe_name}' with {len(items)} plate(s).",
            batch_uuid,
        )

        return ImageRecognitionResponse(
            status="success",
            batch_uuid=batch_uuid,
            source_filename=safe_name,
            source_type="image",
            processing_time_ms=total_ms,
            annotated_image_path=annotated_path.relative_to(root).as_posix(),
            plates=items,
            message=f"Detected {len(items)} plate(s).",
        )

    def _safe_log_stage(
        self,
        stage: str,
        status: str,
        message: str | None,
        batch_uuid: str,
    ) -> None:
        try:
            self._repository.log_processing_stage(
                processing_stage=stage,
                status=status,
                error_message=message,
                batch_uuid=batch_uuid,
            )
        except DatabaseError as exc:
            _logger.warning("Failed to persist stage log '%s': %s", stage, exc)

    def get_dashboard_metrics(self, recent_limit: int = 10) -> DashboardMetrics:
        """Fetch real SQLite dashboard KPIs and chart breakdowns."""
        return self._repository.get_dashboard_metrics(
            recent_limit=recent_limit,
            low_confidence_threshold=self._config.settings.validation.low_confidence_review_threshold,
        )

    def search_history(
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
        """Search persisted detection history."""
        return self._repository.search_detections(
            plate_query=plate_query,
            start_date=start_date,
            end_date=end_date,
            min_det_confidence=min_det_confidence,
            min_ocr_confidence=min_ocr_confidence,
            validation_statuses=validation_statuses,
            review_statuses=review_statuses,
            sort_desc=sort_desc,
            limit=limit,
        )

    def export_history_csv(self, detections: Sequence[Detection]) -> str:
        """Serialize filtered Detection records into safe CSV text."""
        return self._repository.export_detections_csv(detections=detections)

    def update_review_status(
        self,
        detection_uuid: str,
        review_status: ReviewStatus | str,
        manual_correction: str | None = None,
    ) -> Detection | None:
        """Update human review status without overwriting original raw OCR."""
        return self._repository.update_review_status(
            detection_uuid=detection_uuid,
            review_status=review_status,
            manual_correction=manual_correction,
        )

    def run_retention_cleanup(self, retention_days: int | None = None) -> dict[str, int]:
        """Purge expired DB rows and expired stored media artifacts."""
        days = retention_days or self._config.settings.security.retention_days
        deleted_rows = self._repository.purge_expired_records(retention_days=days)

        root = self._config.project_root
        storage = self._config.settings.storage
        deleted_files = 0
        for rel_dir in (
            storage.annotated_dir,
            storage.crops_dir,
            storage.processed_videos_dir,
            storage.debug_dir,
            storage.temp_dir,
        ):
            deleted_files += purge_expired_files(root / rel_dir, retention_days=days)

        return {"deleted_db_records": deleted_rows, "deleted_files": deleted_files}
