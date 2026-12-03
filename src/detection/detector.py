"""YOLOv8 plate detection and tracking inference wrapper."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Sequence

import cv2
import numpy as np

from src.detection.model_loader import ModelLoadResult, ModelStatus
from src.utils.config_loader import ModelConfig
from src.utils.logger import get_logger

_logger = get_logger(__name__)


@dataclass(frozen=True)
class PlateDetection:
    """Single detected license plate bounding box and metadata."""

    bbox_xyxy: tuple[int, int, int, int]
    confidence: float
    class_id: int
    class_name: str
    track_id: int | None = None


@dataclass(frozen=True)
class DetectionBatchResult:
    """Structured output returned by PlateDetector for one image or video frame."""

    detections: list[PlateDetection]
    model_status: ModelStatus
    model_version: str
    device_used: str
    inference_time_ms: float
    error_message: str | None = None

    @property
    def success(self) -> bool:
        return self.model_status == ModelStatus.READY and self.error_message is None


def _to_float_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    if hasattr(value, "tolist"):
        return list(value.tolist())
    return list(value)


def _clip_bbox(
    coords: Sequence[float],
    width: int,
    height: int,
) -> tuple[int, int, int, int] | None:
    x1 = max(0, min(width - 1, int(round(coords[0]))))
    y1 = max(0, min(height - 1, int(round(coords[1]))))
    x2 = max(0, min(width, int(round(coords[2]))))
    y2 = max(0, min(height, int(round(coords[3]))))
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


class PlateDetector:
    """Stateful wrapper around loaded YOLO plate weights for image and frame inference."""

    def __init__(self, load_result: ModelLoadResult, model_config: ModelConfig) -> None:
        self._load_result = load_result
        self._config = model_config

    @property
    def status(self) -> ModelStatus:
        return self._load_result.status

    @property
    def is_ready(self) -> bool:
        return self._load_result.is_ready

    @property
    def load_result(self) -> ModelLoadResult:
        return self._load_result

    def _validate_frame(self, image: np.ndarray) -> tuple[int, int]:
        if not isinstance(image, np.ndarray) or image.size == 0:
            raise ValueError("Input image must be a non-empty NumPy array.")
        if image.ndim not in (2, 3):
            raise ValueError(f"Expected 2D or 3D image array, got shape {image.shape}.")
        height, width = image.shape[:2]
        if height <= 0 or width <= 0:
            raise ValueError(f"Invalid image dimensions: {width}x{height}.")
        return width, height

    def _parse_results(
        self,
        raw_results: Any,
        width: int,
        height: int,
    ) -> list[PlateDetection]:
        if not raw_results:
            return []

        first = raw_results[0]
        boxes = getattr(first, "boxes", None)
        if boxes is None:
            return []

        xyxy_rows = _to_float_list(getattr(boxes, "xyxy", None))
        confs = _to_float_list(getattr(boxes, "conf", None))
        clses = _to_float_list(getattr(boxes, "cls", None))
        track_ids = _to_float_list(getattr(boxes, "id", None))
        names_map = getattr(first, "names", None) or getattr(self._load_result.model, "names", {}) or {}

        detections: list[PlateDetection] = []
        for idx, coords in enumerate(xyxy_rows):
            if len(coords) < 4:
                continue
            clipped = _clip_bbox(coords, width=width, height=height)
            if clipped is None:
                continue

            conf = float(confs[idx]) if idx < len(confs) else 0.0
            cls_id = int(clses[idx]) if idx < len(clses) else 0
            cls_name = (
                str(names_map.get(cls_id, "license_plate"))
                if isinstance(names_map, dict)
                else "license_plate"
            )
            tid = int(track_ids[idx]) if idx < len(track_ids) and track_ids[idx] is not None else None

            detections.append(
                PlateDetection(
                    bbox_xyxy=clipped,
                    confidence=round(conf, 4),
                    class_id=cls_id,
                    class_name=cls_name,
                    track_id=tid,
                )
            )

        detections.sort(key=lambda item: item.confidence, reverse=True)
        return detections[: self._config.max_detections]

    def detect_image(
        self,
        image: np.ndarray,
        conf_threshold: float | None = None,
        iou_threshold: float | None = None,
    ) -> DetectionBatchResult:
        """Run single-image license plate detection."""
        if not self.is_ready:
            return DetectionBatchResult(
                detections=[],
                model_status=self._load_result.status,
                model_version=self._load_result.model_version,
                device_used=self._load_result.device,
                inference_time_ms=0.0,
                error_message=self._load_result.message,
            )

        try:
            width, height = self._validate_frame(image)
        except ValueError as exc:
            return DetectionBatchResult(
                detections=[],
                model_status=self._load_result.status,
                model_version=self._load_result.model_version,
                device_used=self._load_result.device,
                inference_time_ms=0.0,
                error_message=str(exc),
            )

        conf = conf_threshold if conf_threshold is not None else self._config.confidence_threshold
        iou = iou_threshold if iou_threshold is not None else self._config.iou_threshold

        start = time.perf_counter()
        try:
            raw_results = self._load_result.model.predict(
                source=image,
                conf=conf,
                iou=iou,
                imgsz=self._config.imgsz,
                max_det=self._config.max_detections,
                device=self._load_result.device,
                verbose=False,
            )
            detections = self._parse_results(raw_results, width=width, height=height)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return DetectionBatchResult(
                detections=detections,
                model_status=self._load_result.status,
                model_version=self._load_result.model_version,
                device_used=self._load_result.device,
                inference_time_ms=round(elapsed_ms, 2),
            )
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            _logger.exception("YOLO image inference failed: %s", exc)
            return DetectionBatchResult(
                detections=[],
                model_status=self._load_result.status,
                model_version=self._load_result.model_version,
                device_used=self._load_result.device,
                inference_time_ms=round(elapsed_ms, 2),
                error_message=f"Detection inference error: {exc}",
            )

    def track_frame(
        self,
        frame: np.ndarray,
        tracker_config: str = "bytetrack.yaml",
        conf_threshold: float | None = None,
        iou_threshold: float | None = None,
        persist: bool = True,
    ) -> DetectionBatchResult:
        """Run YOLO detection + ByteTrack association on a sequential video frame."""
        if not self.is_ready:
            return DetectionBatchResult(
                detections=[],
                model_status=self._load_result.status,
                model_version=self._load_result.model_version,
                device_used=self._load_result.device,
                inference_time_ms=0.0,
                error_message=self._load_result.message,
            )

        try:
            width, height = self._validate_frame(frame)
        except ValueError as exc:
            return DetectionBatchResult(
                detections=[],
                model_status=self._load_result.status,
                model_version=self._load_result.model_version,
                device_used=self._load_result.device,
                inference_time_ms=0.0,
                error_message=str(exc),
            )

        conf = conf_threshold if conf_threshold is not None else self._config.confidence_threshold
        iou = iou_threshold if iou_threshold is not None else self._config.iou_threshold

        start = time.perf_counter()
        try:
            raw_results = self._load_result.model.track(
                source=frame,
                tracker=tracker_config,
                persist=persist,
                conf=conf,
                iou=iou,
                imgsz=self._config.imgsz,
                max_det=self._config.max_detections,
                device=self._load_result.device,
                verbose=False,
            )
            detections = self._parse_results(raw_results, width=width, height=height)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return DetectionBatchResult(
                detections=detections,
                model_status=self._load_result.status,
                model_version=self._load_result.model_version,
                device_used=self._load_result.device,
                inference_time_ms=round(elapsed_ms, 2),
            )
        except Exception as exc:
            _logger.warning(
                "ByteTrack tracking failed (%s); falling back to stateless detection.",
                exc,
            )
            return self.detect_image(
                frame,
                conf_threshold=conf_threshold,
                iou_threshold=iou_threshold,
            )

    @staticmethod
    def draw_detections(
        image: np.ndarray,
        detections: Sequence[PlateDetection],
        labels: Sequence[str] | None = None,
    ) -> np.ndarray:
        """Render bounding boxes and optional text labels onto a copy of `image`."""
        annotated = image.copy()
        if annotated.ndim == 2:
            annotated = cv2.cvtColor(annotated, cv2.COLOR_GRAY2BGR)

        for idx, det in enumerate(detections):
            x1, y1, x2, y2 = det.bbox_xyxy
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (16, 185, 129), 2)

            if labels is not None and idx < len(labels) and labels[idx]:
                label_text = labels[idx]
            elif det.track_id is not None:
                label_text = f"ID {det.track_id} ({det.confidence:.2f})"
            else:
                label_text = f"Plate ({det.confidence:.2f})"

            (tw, th), baseline = cv2.getTextSize(
                label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2
            )
            top = max(0, y1 - th - baseline - 6)
            cv2.rectangle(
                annotated,
                (x1, top),
                (x1 + tw + 8, top + th + baseline + 6),
                (16, 185, 129),
                -1,
            )
            cv2.putText(
                annotated,
                label_text,
                (x1 + 4, top + th + 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (15, 23, 42),
                2,
                cv2.LINE_AA,
            )
        return annotated
