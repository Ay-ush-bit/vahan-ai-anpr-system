"""YOLO license plate detection module with explicit weight status."""

from src.detection.detector import DetectionBatchResult, PlateDetection, PlateDetector
from src.detection.model_loader import (
    ModelLoadResult,
    ModelStatus,
    compute_file_sha256,
    load_plate_model,
    resolve_execution_device,
)

__all__ = [
    "DetectionBatchResult",
    "ModelLoadResult",
    "ModelStatus",
    "PlateDetection",
    "PlateDetector",
    "compute_file_sha256",
    "load_plate_model",
    "resolve_execution_device",
]
