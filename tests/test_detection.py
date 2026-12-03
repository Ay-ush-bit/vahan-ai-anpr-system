"""Unit tests for YOLO plate model loading and detection inference."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from src.detection import (
    ModelLoadResult,
    ModelStatus,
    PlateDetector,
    load_plate_model,
    resolve_execution_device,
)
from src.utils.config_loader import ModelConfig


def _sample_model_config(
    weights_path: str = "models/yolo_plate_best.pt",
    fallback_weights_path: str | None = "models/yolo_plate_baseline.pt",
    allow_coco_fallback: bool = False,
) -> ModelConfig:
    return ModelConfig(
        model_type="yolov8",
        model_name="test_plate_detector",
        model_version="0.2.0",
        weights_path=weights_path,
        fallback_weights_path=fallback_weights_path,
        allow_coco_fallback=allow_coco_fallback,
        confidence_threshold=0.35,
        iou_threshold=0.45,
        imgsz=640,
        max_detections=5,
        device="auto",
    )


def test_resolve_execution_device_cpu_and_cuda_fallback() -> None:
    """Resolves auto/cuda cleanly to CPU when CUDA is unavailable and CUDA when available."""
    with patch("src.detection.model_loader.torch.cuda.is_available", return_value=False):
        assert resolve_execution_device("auto") == "cpu"
        assert resolve_execution_device("cuda:0") == "cpu"
        assert resolve_execution_device("cpu") == "cpu"

    with patch("src.detection.model_loader.torch.cuda.is_available", return_value=True):
        assert resolve_execution_device("auto") == "cuda:0"
        assert resolve_execution_device("cuda:0") == "cuda:0"


def test_load_plate_model_missing_weights_explicit_status(tmp_path: Path) -> None:
    """Returns WEIGHTS_MISSING without falling back to COCO weights."""
    cfg = _sample_model_config()
    result = load_plate_model(cfg, project_root=tmp_path)

    assert result.status == ModelStatus.WEIGHTS_MISSING
    assert result.is_ready is False
    assert result.model is None
    assert "not found" in result.message.lower()


def test_load_plate_model_rejects_generic_coco_weights(tmp_path: Path) -> None:
    """Blocks generic COCO filenames and 80-class COCO taxonomies."""
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    coco_file = models_dir / "yolov8n.pt"
    coco_file.write_bytes(b"stub_weights")

    cfg = _sample_model_config(weights_path="models/yolov8n.pt", fallback_weights_path=None)
    result = load_plate_model(cfg, project_root=tmp_path)
    assert result.status == ModelStatus.GENERIC_MODEL_REJECTED
    assert result.is_ready is False

    # Also test 80-class COCO names inspection even with a custom filename
    renamed_file = models_dir / "custom_weights.pt"
    renamed_file.write_bytes(b"stub_weights")
    fake_names = {i: f"cls_{i}" for i in range(80)}
    fake_names[0] = "person"
    fake_names[2] = "car"
    fake_names[3] = "motorcycle"

    fake_model = SimpleNamespace(names=fake_names)
    cfg2 = _sample_model_config(weights_path="models/custom_weights.pt", fallback_weights_path=None)
    result2 = load_plate_model(cfg2, project_root=tmp_path, model_factory=lambda _: fake_model)
    assert result2.status == ModelStatus.GENERIC_MODEL_REJECTED


def test_load_plate_model_success_and_load_error(tmp_path: Path) -> None:
    """Loads custom plate weights with SHA-256 hash and handles load exceptions."""
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    weights = models_dir / "yolo_plate_best.pt"
    weights.write_bytes(b"plate_model_weights_content")

    cfg = _sample_model_config()
    fake_model = SimpleNamespace(names={0: "license_plate"})
    result = load_plate_model(cfg, project_root=tmp_path, model_factory=lambda _: fake_model)

    assert result.status == ModelStatus.READY
    assert result.is_ready is True
    assert result.weights_sha256 is not None and len(result.weights_sha256) == 64

    def _broken_factory(_: str) -> None:
        raise RuntimeError("corrupt checkpoint")

    err_result = load_plate_model(cfg, project_root=tmp_path, model_factory=_broken_factory)
    assert err_result.status == ModelStatus.LOAD_ERROR
    assert err_result.is_ready is False


@dataclass
class _FakeYOLO:
    names: dict[int, str]
    boxes_data: tuple[list[list[float]], list[float], list[int], list[int] | None]

    def predict(self, **kwargs):  # noqa: ANN003
        xyxy, conf, cls_ids, _ = self.boxes_data
        boxes = SimpleNamespace(
            xyxy=np.array(xyxy, dtype=np.float32),
            conf=np.array(conf, dtype=np.float32),
            cls=np.array(cls_ids, dtype=np.float32),
            id=None,
        )
        return [SimpleNamespace(boxes=boxes, names=self.names)]

    def track(self, **kwargs):  # noqa: ANN003
        xyxy, conf, cls_ids, track_ids = self.boxes_data
        boxes = SimpleNamespace(
            xyxy=np.array(xyxy, dtype=np.float32),
            conf=np.array(conf, dtype=np.float32),
            cls=np.array(cls_ids, dtype=np.float32),
            id=np.array(track_ids, dtype=np.float32) if track_ids is not None else None,
        )
        return [SimpleNamespace(boxes=boxes, names=self.names)]


def test_detector_extracts_clipped_sorted_boxes_and_draws() -> None:
    """Extracts sorted, clipped bounding boxes and draws annotations non-destructively."""
    cfg = _sample_model_config()
    fake_yolo = _FakeYOLO(
        names={0: "license_plate"},
        boxes_data=(
            [[-10.0, 20.0, 120.0, 70.0], [150.0, 80.0, 350.0, 160.0]],
            [0.62, 0.94],
            [0, 0],
            [3, 7],
        ),
    )
    load_res = ModelLoadResult(
        status=ModelStatus.READY,
        model=fake_yolo,
        model_name=cfg.model_name,
        model_version=cfg.model_version,
        weights_path=Path("models/yolo_plate_best.pt"),
        weights_sha256="abc123",
        device="cpu",
        message="Ready",
    )
    detector = PlateDetector(load_result=load_res, model_config=cfg)
    image = np.zeros((200, 300, 3), dtype=np.uint8)

    batch = detector.detect_image(image)
    assert batch.success is True
    assert len(batch.detections) == 2
    # Highest confidence first, clipped to image bounds (width=300, height=200)
    assert batch.detections[0].confidence == 0.94
    assert batch.detections[0].bbox_xyxy == (150, 80, 300, 160)
    assert batch.detections[1].bbox_xyxy == (0, 20, 120, 70)

    tracked = detector.track_frame(image)
    assert tracked.detections[0].track_id == 7

    annotated = detector.draw_detections(image, batch.detections, labels=["DL12AB1234", "MH01BC5678"])
    assert annotated.shape == image.shape
    assert np.array_equal(image, np.zeros((200, 300, 3), dtype=np.uint8))


def test_detector_handles_missing_weights_and_invalid_image() -> None:
    """Detector fails gracefully when model is not ready or frame is invalid."""
    cfg = _sample_model_config()
    missing = ModelLoadResult(
        status=ModelStatus.WEIGHTS_MISSING,
        model=None,
        model_name=cfg.model_name,
        model_version=cfg.model_version,
        weights_path=None,
        weights_sha256=None,
        device="cpu",
        message="Weights missing",
    )
    detector = PlateDetector(load_result=missing, model_config=cfg)
    res = detector.detect_image(np.zeros((100, 100, 3), dtype=np.uint8))
    assert res.success is False
    assert res.model_status == ModelStatus.WEIGHTS_MISSING

    ready = ModelLoadResult(
        status=ModelStatus.READY,
        model=SimpleNamespace(names={0: "license_plate"}),
        model_name=cfg.model_name,
        model_version=cfg.model_version,
        weights_path=Path("models/yolo_plate_best.pt"),
        weights_sha256="abc",
        device="cpu",
        message="Ready",
    )
    detector_ready = PlateDetector(load_result=ready, model_config=cfg)
    empty_res = detector_ready.detect_image(np.array([], dtype=np.uint8))
    assert empty_res.success is False
    assert empty_res.error_message is not None
