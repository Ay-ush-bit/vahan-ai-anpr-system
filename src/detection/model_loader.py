"""Explicit YOLO license plate model loader with CPU/GPU resolution."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable

import torch

from src.utils.config_loader import ModelConfig
from src.utils.logger import get_logger

_logger = get_logger(__name__)

_GENERIC_COCO_STEMS = {
    "yolov8n",
    "yolov8s",
    "yolov8m",
    "yolov8l",
    "yolov8x",
    "yolo11n",
    "yolo11s",
    "yolo11m",
    "yolo11l",
    "yolo11x",
}


class ModelStatus(str, Enum):
    """Explicit operational state of the detection model."""

    READY = "ready"
    WEIGHTS_MISSING = "weights_missing"
    GENERIC_MODEL_REJECTED = "generic_model_rejected"
    LOAD_ERROR = "load_error"


@dataclass(frozen=True)
class ModelLoadResult:
    """Result returned by `load_plate_model`, exposing explicit status."""

    status: ModelStatus
    model: Any | None
    model_name: str
    model_version: str
    weights_path: Path | None
    weights_sha256: str | None
    device: str
    message: str

    @property
    def is_ready(self) -> bool:
        return self.status == ModelStatus.READY and self.model is not None


def compute_file_sha256(file_path: Path) -> str:
    """Compute SHA-256 checksum of a weights file for model provenance."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_execution_device(requested_device: str = "auto") -> str:
    """Resolve PyTorch execution device (`cuda:0` when available, otherwise `cpu`)."""
    req = requested_device.strip().lower()
    cuda_available = bool(torch.cuda.is_available())

    if req in {"", "auto"}:
        return "cuda:0" if cuda_available else "cpu"
    if req.startswith("cuda"):
        if cuda_available:
            return req
        _logger.warning("Requested CUDA device '%s' is unavailable; falling back to CPU.", req)
        return "cpu"
    if req == "cpu":
        return "cpu"

    _logger.warning("Unrecognized device '%s'; falling back to CPU.", req)
    return "cpu"


def _resolve_candidate_weights(
    model_config: ModelConfig,
    project_root: Path,
) -> Path | None:
    candidates = [model_config.weights_path]
    if model_config.fallback_weights_path:
        candidates.append(model_config.fallback_weights_path)

    for rel_or_abs in candidates:
        candidate = Path(rel_or_abs)
        resolved = candidate if candidate.is_absolute() else (project_root / candidate)
        if resolved.is_file():
            return resolved
    return None


def _looks_like_generic_coco_model(model: Any, weights_path: Path) -> bool:
    """Detect whether a loaded checkpoint is an unmodified 80-class COCO detector."""
    if weights_path.stem.lower() in _GENERIC_COCO_STEMS:
        return True

    names = getattr(model, "names", None)
    if isinstance(names, dict) and len(names) == 80:
        values = {str(v).lower() for v in names.values()}
        if {"person", "car", "motorcycle"}.issubset(values) and not any(
            "plate" in v for v in values
        ):
            return True
    return False


def _default_yolo_factory(weights_path: str) -> Any:
    from ultralytics import YOLO

    return YOLO(weights_path)


def load_plate_model(
    model_config: ModelConfig,
    project_root: str | Path,
    model_factory: Callable[[str], Any] | None = None,
) -> ModelLoadResult:
    """Load configured YOLO license plate weights with explicit missing-weights handling.

    Never silently substitutes generic COCO vehicle weights when plate weights
    are absent or unrecognized.
    """
    root = Path(project_root).resolve()
    device = resolve_execution_device(model_config.device)
    weights_file = _resolve_candidate_weights(model_config, root)

    if weights_file is None:
        msg = (
            f"License plate model weights not found at '{model_config.weights_path}'. "
            "Place trained or baseline plate weights in models/ before running inference."
        )
        _logger.warning("Weights missing (expected '%s').", root / model_config.weights_path)
        return ModelLoadResult(
            status=ModelStatus.WEIGHTS_MISSING,
            model=None,
            model_name=model_config.model_name,
            model_version=model_config.model_version,
            weights_path=None,
            weights_sha256=None,
            device=device,
            message=msg,
        )

    if not model_config.allow_coco_fallback and weights_file.stem.lower() in _GENERIC_COCO_STEMS:
        msg = (
            f"Refused generic COCO checkpoint '{weights_file.name}' because "
            "allow_coco_fallback=false. Provide plate-specific detection weights."
        )
        _logger.error(msg)
        return ModelLoadResult(
            status=ModelStatus.GENERIC_MODEL_REJECTED,
            model=None,
            model_name=model_config.model_name,
            model_version=model_config.model_version,
            weights_path=weights_file,
            weights_sha256=None,
            device=device,
            message=msg,
        )

    factory = model_factory or _default_yolo_factory
    try:
        model = factory(str(weights_file))
        if not model_config.allow_coco_fallback and _looks_like_generic_coco_model(model, weights_file):
            msg = (
                f"Rejected model '{weights_file.name}': detected 80-class COCO taxonomy "
                "without a license plate class."
            )
            _logger.error(msg)
            return ModelLoadResult(
                status=ModelStatus.GENERIC_MODEL_REJECTED,
                model=None,
                model_name=model_config.model_name,
                model_version=model_config.model_version,
                weights_path=weights_file,
                weights_sha256=None,
                device=device,
                message=msg,
            )

        sha256 = compute_file_sha256(weights_file)
        _logger.info(
            "Loaded plate detector '%s' (%s) on device '%s' [sha256=%s]",
            weights_file.name,
            model_config.model_version,
            device,
            sha256[:12],
        )
        return ModelLoadResult(
            status=ModelStatus.READY,
            model=model,
            model_name=model_config.model_name,
            model_version=model_config.model_version,
            weights_path=weights_file,
            weights_sha256=sha256,
            device=device,
            message="Model loaded and ready for inference.",
        )
    except Exception as exc:
        msg = f"Failed to load plate detection model '{weights_file.name}': {exc}"
        _logger.exception(msg)
        return ModelLoadResult(
            status=ModelStatus.LOAD_ERROR,
            model=None,
            model_name=model_config.model_name,
            model_version=model_config.model_version,
            weights_path=weights_file,
            weights_sha256=None,
            device=device,
            message=msg,
        )
