"""Unit tests for YOLO training script and detection/OCR/E2E evaluation metrics."""

from __future__ import annotations

import csv
import shutil
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
import yaml

from scripts.evaluate_detector import (
    compute_ocr_metrics,
    evaluate_detection_test_split,
    evaluate_end_to_end_samples,
    evaluate_ocr_csv,
    levenshtein_distance,
)
from scripts.train_detector import run_training
from src.detection import ModelLoadResult, ModelStatus, PlateDetector
from src.ocr import BaseOCRReader, OCRReading
from src.utils import load_app_config


def _setup_minimal_yolo_dataset(root: Path) -> Path:
    for split in ("train", "val", "test"):
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(hash(split) & 0xFFFF)
        img = rng.integers(0, 255, size=(120, 200, 3), dtype=np.uint8)
        cv2.imwrite(str(root / "images" / split / f"{split}_0.jpg"), img)
        (root / "labels" / split / f"{split}_0.txt").write_text(
            "0 0.5 0.5 0.4 0.2\n", encoding="utf-8"
        )

    data_yaml = root / "data.yaml"
    data_yaml.write_text(
        yaml.safe_dump(
            {
                "path": root.as_posix(),
                "train": "images/train",
                "val": "images/val",
                "test": "images/test",
                "names": {0: "license_plate"},
            }
        ),
        encoding="utf-8",
    )
    return data_yaml


def test_levenshtein_and_ocr_metrics() -> None:
    """Verifies CER, WER, Exact Plate Rate, and Character Accuracy math."""
    assert levenshtein_distance("DL12AB1234", "DL12AB1234") == 0
    assert levenshtein_distance("DL12AB1234", "DL1ZAB1234") == 1

    metrics = compute_ocr_metrics(
        [
            ("DL12AB1234", "DL12AB1234"),  # exact (0 edits / 10 chars)
            ("MH01BC5678", "MH01BC567B"),  # 1 char edit / 10 chars
        ],
        skipped_unlabeled=1,
        total_time_ms=40.0,
    )
    assert metrics.sample_count == 2
    assert metrics.skipped_unlabeled == 1
    assert metrics.cer == 0.05
    assert metrics.wer == 0.5
    assert metrics.exact_plate_recognition_rate == 0.5
    assert metrics.character_level_accuracy == 0.95
    assert metrics.avg_ocr_time_ms == 20.0


def test_run_training_guards_and_artifact_saving(tmp_path: Path) -> None:
    """Refuses missing/leaked datasets and saves best.pt, last.pt, and metrics on success."""
    with pytest.raises(FileNotFoundError):
        run_training(data_yaml=tmp_path / "missing.yaml")

    ds_root = tmp_path / "ds"
    data_yaml = _setup_minimal_yolo_dataset(ds_root)

    # Plant leakage between train and test and verify training aborts
    shutil.copy2(
        ds_root / "images" / "train" / "train_0.jpg",
        ds_root / "images" / "test" / "leak.jpg",
    )
    with pytest.raises(RuntimeError, match="leakage"):
        run_training(data_yaml=data_yaml)

    # Remove planted leak and verify training saves artifacts via fake YOLO trainer
    (ds_root / "images" / "test" / "leak.jpg").unlink()

    class _FakeTrainYOLO:
        def train(self, **kwargs):  # noqa: ANN003
            run_dir = Path(kwargs["project"]) / kwargs["name"] / "weights"
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "best.pt").write_bytes(b"best_weights")
            (run_dir / "last.pt").write_bytes(b"last_weights")
            return SimpleNamespace(
                results_dict={"metrics/precision(B)": 0.91, "metrics/recall(B)": 0.87}
            )

        def val(self, **kwargs):  # noqa: ANN003
            return SimpleNamespace(
                box=SimpleNamespace(mp=0.92, mr=0.88, map50=0.94, map=0.76)
            )

    outcome = run_training(
        data_yaml=data_yaml,
        base_model="yolov8n.pt",
        epochs=2,
        project_dir=tmp_path / "runs",
        run_name="unit_run",
        promote_to_models=True,
        promoted_path=tmp_path / "models" / "yolo_plate_best.pt",
        yolo_factory=lambda _: _FakeTrainYOLO(),
    )

    assert outcome.completed is True
    assert outcome.best_weights_path is not None and outcome.best_weights_path.is_file()
    assert outcome.last_weights_path is not None and outcome.last_weights_path.is_file()
    assert outcome.promoted_weights_path is not None and outcome.promoted_weights_path.is_file()
    assert outcome.training_config_path.is_file()
    assert outcome.metrics_summary_path.is_file()
    assert outcome.metrics["val_mAP50"] == 0.94
    assert outcome.metrics["val_f1"] > 0.89


def test_evaluate_detection_ocr_and_end_to_end(tmp_path: Path) -> None:
    """Evaluates test split detection, multi-variant OCR CSV, and E2E recognition."""
    repo_root = Path(__file__).resolve().parents[1]
    ds_root = tmp_path / "ds"
    data_yaml = _setup_minimal_yolo_dataset(ds_root)
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"weights")

    class _FakeEvalYOLO:
        names = {0: "license_plate"}

        def val(self, **kwargs):  # noqa: ANN003
            return SimpleNamespace(
                box=SimpleNamespace(mp=0.90, mr=0.85, map50=0.93, map=0.72)
            )

        def predict(self, **kwargs):  # noqa: ANN003
            boxes = SimpleNamespace(
                xyxy=np.array([[20.0, 20.0, 180.0, 80.0]], dtype=np.float32),
                conf=np.array([0.95], dtype=np.float32),
                cls=np.array([0.0], dtype=np.float32),
                id=None,
            )
            return [SimpleNamespace(boxes=boxes, names=self.names)]

    det_report = evaluate_detection_test_split(
        weights_path=weights,
        data_yaml_path=data_yaml,
        yolo_factory=lambda _: _FakeEvalYOLO(),
    )
    assert det_report["status"] == "evaluated"
    assert det_report["mAP50"] == 0.93
    assert det_report["f1_score"] > 0.87

    # OCR CSV evaluation
    ocr_dir = tmp_path / "ocr"
    (ocr_dir / "images").mkdir(parents=True)
    crop = np.full((50, 160, 3), 240, dtype=np.uint8)
    cv2.imwrite(str(ocr_dir / "images" / "p1.jpg"), crop)
    cv2.imwrite(str(ocr_dir / "images" / "p2.jpg"), crop)
    ocr_csv = ocr_dir / "annotations.csv"
    with ocr_csv.open("w", newline="", encoding="utf-8") as handle:
        w = csv.writer(handle)
        w.writerow(["image_name", "ground_truth", "plate_layout", "condition"])
        w.writerow(["p1.jpg", "DL12AB1234", "single_line", "day"])
        w.writerow(["p2.jpg", "", "single_line", "unlabeled"])

    class _MockOCR(BaseOCRReader):
        @property
        def engine_name(self) -> str:
            return "mock"

        def read_text(self, image: np.ndarray, variant_name: str = "original_crop") -> OCRReading:
            if variant_name == "gray_clahe":
                return OCRReading("DL 12 AB 1234", 0.92, (), variant_name, "mock")
            return OCRReading("DL 1Z AB 1234", 0.70, (), variant_name, "mock")

    ocr_report = evaluate_ocr_csv(ocr_csv, ocr_reader=_MockOCR(), config_root=repo_root)
    assert ocr_report["status"] == "evaluated"
    assert ocr_report["multi_variant_best"]["sample_count"] == 1
    assert ocr_report["multi_variant_best"]["skipped_unlabeled"] == 1
    assert ocr_report["multi_variant_best"]["exact_plate_recognition_rate"] == 1.0
    assert ocr_report["multi_variant_best"]["cer"] == 0.0

    # End-to-End evaluation
    e2e_img = np.full((120, 220, 3), 100, dtype=np.uint8)
    cv2.imwrite(str(ocr_dir / "images" / "car1.jpg"), e2e_img)
    e2e_csv = ocr_dir / "e2e.csv"
    with e2e_csv.open("w", newline="", encoding="utf-8") as handle:
        w = csv.writer(handle)
        w.writerow(["image_path", "ground_truth"])
        w.writerow(["images/car1.jpg", "DL12AB1234"])

    cfg = load_app_config(project_root=repo_root)
    detector = PlateDetector(
        load_result=ModelLoadResult(
            status=ModelStatus.READY,
            model=_FakeEvalYOLO(),
            model_name="test",
            model_version="0.5.0",
            weights_path=weights,
            weights_sha256="abc",
            device="cpu",
            message="Ready",
        ),
        model_config=cfg.model,
    )
    e2e_report = evaluate_end_to_end_samples(
        e2e_csv_path=e2e_csv,
        detector=detector,
        ocr_reader=_MockOCR(),
        config_root=repo_root,
    )
    assert e2e_report["status"] == "evaluated"
    assert e2e_report["exact_e2e_recognition_rate"] == 1.0
    assert e2e_report["failure_rate"] == 0.0
