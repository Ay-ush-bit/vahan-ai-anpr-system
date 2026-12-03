"""YOLOv8 license plate detector fine-tuning script with artifact & leakage guards.

Performs pre-flight split & data leakage checks before calling Ultralytics
training, saves best.pt, last.pt, training configuration, and real training/val
metrics, and refuses to report completion if weights were not actually produced.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable

import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / ".ultralytics"))

from scripts.prepare_dataset import audit_split_leakage
from src.detection.model_loader import resolve_execution_device
from src.utils.logger import get_logger

_logger = get_logger(__name__)


@dataclass(frozen=True)
class TrainingOutcome:
    """Artifacts and real metrics emitted after training finishes."""

    completed: bool
    run_dir: Path
    best_weights_path: Path | None
    last_weights_path: Path | None
    promoted_weights_path: Path | None
    training_config_path: Path
    metrics_summary_path: Path
    metrics: dict[str, float]
    message: str


def _default_yolo_loader(base_model: str) -> Any:
    from ultralytics import YOLO

    return YOLO(base_model)


def _validate_data_yaml(data_yaml_path: Path) -> tuple[Path, int, int]:
    if not data_yaml_path.is_file():
        raise FileNotFoundError(f"Dataset YAML not found: {data_yaml_path}")

    parsed = yaml.safe_load(data_yaml_path.read_text(encoding="utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError(f"Invalid YAML structure in {data_yaml_path}")

    base_root = Path(parsed.get("path", data_yaml_path.parent))
    if not base_root.is_absolute():
        base_root = (data_yaml_path.parent / base_root).resolve()

    train_rel = parsed.get("train")
    val_rel = parsed.get("val")
    if not train_rel or not val_rel:
        raise ValueError("data.yaml must define both 'train' and 'val' image paths.")

    train_dir = base_root / str(train_rel)
    val_dir = base_root / str(val_rel)
    if not train_dir.is_dir() or not val_dir.is_dir():
        raise FileNotFoundError(
            f"Missing train/val image directories: train={train_dir}, val={val_dir}"
        )

    exts = {".jpg", ".jpeg", ".png"}
    train_count = sum(1 for p in train_dir.iterdir() if p.is_file() and p.suffix.lower() in exts)
    val_count = sum(1 for p in val_dir.iterdir() if p.is_file() and p.suffix.lower() in exts)
    if train_count == 0 or val_count == 0:
        raise ValueError(
            f"Empty training/validation split detected (train={train_count}, val={val_count})."
        )
    return base_root, train_count, val_count


def _extract_ultralytics_metrics(results_obj: Any) -> dict[str, float]:
    """Extract numeric detection metrics from Ultralytics Train/Val results object."""
    metrics: dict[str, float] = {}
    results_dict = getattr(results_obj, "results_dict", None)
    if isinstance(results_dict, dict):
        for key, val in results_dict.items():
            try:
                metrics[str(key)] = round(float(val), 6)
            except (TypeError, ValueError):
                continue

    box_attr = getattr(results_obj, "box", None)
    if box_attr is not None:
        for attr_name, out_key in (
            ("mp", "val_precision"),
            ("mr", "val_recall"),
            ("map50", "val_mAP50"),
            ("map", "val_mAP50_95"),
        ):
            val = getattr(box_attr, attr_name, None)
            if val is not None:
                try:
                    metrics[out_key] = round(float(val), 6)
                except (TypeError, ValueError):
                    pass

    p = metrics.get("val_precision")
    r = metrics.get("val_recall")
    if p is not None and r is not None and (p + r) > 0:
        metrics["val_f1"] = round(2.0 * p * r / (p + r), 6)
    return metrics


def run_training(
    *,
    data_yaml: str | Path,
    base_model: str = "yolov8n.pt",
    epochs: int = 50,
    imgsz: int = 640,
    batch: int = 16,
    device: str = "auto",
    project_dir: str | Path = "runs/detect",
    run_name: str = "vahanai_plate_train",
    promote_to_models: bool = False,
    promoted_path: str | Path = "models/yolo_plate_best.pt",
    skip_leakage_check: bool = False,
    yolo_factory: Callable[[str], Any] | None = None,
) -> TrainingOutcome:
    """Fine-tune YOLOv8 on a prepared plate dataset and persist weights + metrics."""
    data_yaml_path = Path(data_yaml).resolve()
    dataset_root, train_count, val_count = _validate_data_yaml(data_yaml_path)

    if not skip_leakage_check:
        leaked, details = audit_split_leakage(dataset_root)
        if leaked:
            raise RuntimeError(
                "Aborted training due to train/val/test data leakage: "
                + "; ".join(details[:5])
            )

    resolved_device = resolve_execution_device(device)
    proj_path = Path(project_dir).resolve()
    proj_path.mkdir(parents=True, exist_ok=True)

    run_output_dir = proj_path / run_name
    run_output_dir.mkdir(parents=True, exist_ok=True)
    artifacts_dir = run_output_dir / "artifacts"
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    train_cfg = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "data_yaml": str(data_yaml_path),
        "train_images": train_count,
        "val_images": val_count,
        "base_model": base_model,
        "epochs": epochs,
        "imgsz": imgsz,
        "batch": batch,
        "requested_device": device,
        "resolved_device": resolved_device,
        "hardware": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "torch": torch.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "cpu_count": os.cpu_count(),
        },
    }
    config_file = artifacts_dir / "training_config.json"
    config_file.write_text(json.dumps(train_cfg, indent=2), encoding="utf-8")

    loader = yolo_factory or _default_yolo_loader
    model = loader(base_model)

    _logger.info(
        "Starting YOLO training: base=%s epochs=%d imgsz=%d batch=%d device=%s",
        base_model,
        epochs,
        imgsz,
        batch,
        resolved_device,
    )
    train_results = model.train(
        data=str(data_yaml_path),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=resolved_device,
        project=str(proj_path),
        name=run_name,
        exist_ok=True,
    )
    val_results = model.val(
        data=str(data_yaml_path),
        split="val",
        imgsz=imgsz,
        device=resolved_device,
    )

    weights_dir = run_output_dir / "weights"
    best_src = weights_dir / "best.pt"
    last_src = weights_dir / "last.pt"

    if not best_src.is_file():
        raise RuntimeError(
            f"Training finished without producing expected weights at '{best_src}'."
        )

    best_dst = artifacts_dir / "best.pt"
    shutil.copy2(best_src, best_dst)

    last_dst: Path | None = None
    if last_src.is_file():
        last_dst = artifacts_dir / "last.pt"
        shutil.copy2(last_src, last_dst)

    promoted_dst: Path | None = None
    if promote_to_models:
        promoted_dst = Path(promoted_path).resolve()
        promoted_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_src, promoted_dst)

    combined_metrics = _extract_ultralytics_metrics(train_results)
    combined_metrics.update(_extract_ultralytics_metrics(val_results))

    metrics_file = artifacts_dir / "metrics_summary.json"
    metrics_file.write_text(json.dumps(combined_metrics, indent=2), encoding="utf-8")

    return TrainingOutcome(
        completed=True,
        run_dir=run_output_dir,
        best_weights_path=best_dst,
        last_weights_path=last_dst,
        promoted_weights_path=promoted_dst,
        training_config_path=config_file,
        metrics_summary_path=metrics_file,
        metrics=combined_metrics,
        message="Training and validation completed successfully.",
    )


def _parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune YOLOv8 for Indian vehicle license plate detection."
    )
    parser.add_argument("--data", default="datasets/license_plates/data.yaml")
    parser.add_argument("--base-model", default="yolov8n.pt")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--project", default="runs/detect")
    parser.add_argument("--name", default="vahanai_plate_train")
    parser.add_argument("--promote-best", action="store_true")
    parser.add_argument("--promoted-path", default="models/yolo_plate_best.pt")
    parser.add_argument("--skip-leakage-check", action="store_true")
    return parser.parse_args(list(argv) if argv is not None else None)


def main() -> int:
    args = _parse_args()
    try:
        outcome = run_training(
            data_yaml=args.data,
            base_model=args.base_model,
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            project_dir=args.project,
            run_name=args.name,
            promote_to_models=args.promote_best,
            promoted_path=args.promoted_path,
            skip_leakage_check=args.skip_leakage_check,
        )
    except Exception as exc:
        print(f"Training aborted: {exc}")
        return 1

    print(
        json.dumps(
            {
                "completed": outcome.completed,
                "best_weights": str(outcome.best_weights_path),
                "last_weights": str(outcome.last_weights_path) if outcome.last_weights_path else None,
                "promoted_weights": str(outcome.promoted_weights_path) if outcome.promoted_weights_path else None,
                "metrics": outcome.metrics,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
