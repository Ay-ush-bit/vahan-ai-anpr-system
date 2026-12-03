"""Independent test-set evaluator for detection, OCR, and end-to-end ANPR metrics.

Evaluates strictly on held-out test splits and independent OCR crop CSVs:
- Detection: Precision, Recall, F1, mAP@50, mAP@50-95, latency & images/sec
- OCR: CER, WER, Exact Plate Recognition Rate, Character-level Accuracy
  (broken down across individual OpenCV preprocessing variants vs. multi-variant)
- End-to-End: Correct plate detection + exact recognition rate, avg time, IPS,
  video FPS (optional), failure rate
- Hardware & conditions specification recorded alongside all results
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import cv2
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

os.environ.setdefault("YOLO_CONFIG_DIR", str(PROJECT_ROOT / ".ultralytics"))

from src.detection import ModelStatus, PlateDetector, load_plate_model
from src.ocr import (
    BaseOCRReader,
    EasyOCRReader,
    normalize_plate_text,
    process_ocr_reading,
    select_best_ocr_candidate,
)
from src.processing import generate_preprocessing_variants
from src.tracking import compute_iou_xyxy
from src.utils import load_app_config
from src.validation import PlateValidator


def levenshtein_distance(seq_a: Sequence[Any], seq_b: Sequence[Any]) -> int:
    """Compute Levenshtein edit distance between two character or token sequences."""
    len_a, len_b = len(seq_a), len(seq_b)
    if len_a == 0:
        return len_b
    if len_b == 0:
        return len_a

    prev = list(range(len_b + 1))
    for i, item_a in enumerate(seq_a, start=1):
        curr = [i]
        for j, item_b in enumerate(seq_b, start=1):
            cost = 0 if item_a == item_b else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


@dataclass(frozen=True)
class OCREvalMetrics:
    """Quantitative OCR evaluation summary."""

    sample_count: int
    skipped_unlabeled: int
    cer: float
    wer: float
    exact_plate_recognition_rate: float
    character_level_accuracy: float
    avg_ocr_time_ms: float


def compute_ocr_metrics(
    pairs: Sequence[tuple[str, str]],
    *,
    skipped_unlabeled: int = 0,
    total_time_ms: float = 0.0,
) -> OCREvalMetrics:
    """Compute CER, WER, Exact Plate Rate, and Character Accuracy from (gt, pred) pairs."""
    if not pairs:
        return OCREvalMetrics(
            sample_count=0,
            skipped_unlabeled=skipped_unlabeled,
            cer=0.0,
            wer=0.0,
            exact_plate_recognition_rate=0.0,
            character_level_accuracy=0.0,
            avg_ocr_time_ms=0.0,
        )

    total_char_edits = 0
    total_ref_chars = 0
    total_word_edits = 0
    total_ref_words = 0
    exact_matches = 0

    for gt_raw, pred_raw in pairs:
        gt_norm = normalize_plate_text(gt_raw)
        pred_norm = normalize_plate_text(pred_raw)

        total_char_edits += levenshtein_distance(gt_norm, pred_norm)
        total_ref_chars += max(1, len(gt_norm))

        gt_tokens = gt_raw.upper().split() or [gt_norm]
        pred_tokens = pred_raw.upper().split() or ([pred_norm] if pred_norm else [])
        total_word_edits += levenshtein_distance(gt_tokens, pred_tokens)
        total_ref_words += max(1, len(gt_tokens))

        if gt_norm == pred_norm and gt_norm != "":
            exact_matches += 1

    cer = float(total_char_edits) / float(max(1, total_ref_chars))
    wer = float(total_word_edits) / float(max(1, total_ref_words))
    exact_rate = float(exact_matches) / float(len(pairs))
    char_acc = max(0.0, 1.0 - cer)
    avg_ms = total_time_ms / float(len(pairs))

    return OCREvalMetrics(
        sample_count=len(pairs),
        skipped_unlabeled=skipped_unlabeled,
        cer=round(cer, 4),
        wer=round(wer, 4),
        exact_plate_recognition_rate=round(exact_rate, 4),
        character_level_accuracy=round(char_acc, 4),
        avg_ocr_time_ms=round(avg_ms, 2),
    )


def evaluate_detection_test_split(
    weights_path: Path,
    data_yaml_path: Path,
    *,
    imgsz: int = 640,
    device: str = "cpu",
    yolo_factory: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    """Evaluate YOLO plate weights strictly on the `test` split in `data.yaml`."""
    if not weights_path.is_file():
        return {"status": "skipped_missing_weights", "weights_path": str(weights_path)}
    if not data_yaml_path.is_file():
        return {"status": "skipped_missing_data_yaml", "data_yaml": str(data_yaml_path)}

    parsed = yaml.safe_load(data_yaml_path.read_text(encoding="utf-8")) or {}
    base_root = Path(parsed.get("path", data_yaml_path.parent))
    if not base_root.is_absolute():
        base_root = (data_yaml_path.parent / base_root).resolve()

    test_rel = parsed.get("test")
    if not test_rel:
        return {"status": "skipped_no_test_split", "reason": "data.yaml has no 'test' key"}
    test_dir = base_root / str(test_rel)
    if not test_dir.is_dir():
        return {"status": "skipped_missing_test_dir", "test_dir": str(test_dir)}

    test_images = [
        p
        for p in sorted(test_dir.iterdir())
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ]
    if not test_images:
        return {"status": "skipped_empty_test_dir", "test_dir": str(test_dir)}

    if yolo_factory is not None:
        model = yolo_factory(str(weights_path))
    else:
        from ultralytics import YOLO

        model = YOLO(str(weights_path))

    start = time.perf_counter()
    val_res = model.val(
        data=str(data_yaml_path),
        split="test",
        imgsz=imgsz,
        device=device,
        verbose=False,
    )
    elapsed_sec = max(1e-6, time.perf_counter() - start)

    box = getattr(val_res, "box", None)
    precision = round(float(getattr(box, "mp", 0.0) or 0.0), 4)
    recall = round(float(getattr(box, "mr", 0.0) or 0.0), 4)
    f1 = (
        round(2.0 * precision * recall / (precision + recall), 4)
        if (precision + recall) > 0
        else 0.0
    )
    map50 = round(float(getattr(box, "map50", 0.0) or 0.0), 4)
    map50_95 = round(float(getattr(box, "map", 0.0) or 0.0), 4)

    return {
        "status": "evaluated",
        "split": "test",
        "test_image_count": len(test_images),
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "mAP50": map50,
        "mAP50_95": map50_95,
        "eval_duration_sec": round(elapsed_sec, 2),
        "images_per_sec": round(float(len(test_images)) / elapsed_sec, 2),
    }


def evaluate_ocr_csv(
    ocr_csv_path: Path,
    ocr_reader: BaseOCRReader,
    config_root: Path,
) -> dict[str, Any]:
    """Evaluate EasyOCR & preprocessing variants against verified `annotations.csv`."""
    if not ocr_csv_path.is_file():
        return {"status": "skipped_missing_ocr_csv", "ocr_csv": str(ocr_csv_path)}

    cfg = load_app_config(project_root=config_root)
    validator = PlateValidator(cfg.settings.validation)
    images_dir = ocr_csv_path.parent / "images"

    with ocr_csv_path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    skipped_unlabeled = 0
    variant_pairs: dict[str, list[tuple[str, str]]] = {}
    multi_variant_pairs: list[tuple[str, str]] = []
    total_ms = 0.0

    for row in rows:
        img_name = (row.get("image_name") or "").strip()
        gt_raw = (row.get("ground_truth") or "").strip()
        if not img_name or not gt_raw:
            skipped_unlabeled += 1
            continue

        img_path = images_dir / img_name
        if not img_path.is_file():
            skipped_unlabeled += 1
            continue

        crop = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if crop is None or crop.size == 0:
            skipped_unlabeled += 1
            continue

        t0 = time.perf_counter()
        variants = generate_preprocessing_variants(
            crop,
            settings=cfg.settings.processing,
            enabled_variants=cfg.settings.ocr.candidate_variants,
        )

        candidates = []
        for variant in variants:
            reading = ocr_reader.read_text(variant.image, variant_name=variant.name)
            candidate = process_ocr_reading(
                reading,
                enable_position_aware_correction=cfg.settings.ocr.enable_position_aware_correction,
            )
            candidates.append(candidate)
            variant_pairs.setdefault(variant.name, []).append(
                (gt_raw, candidate.corrected_text)
            )

        best = select_best_ocr_candidate(
            candidates,
            validator_fn=lambda txt: validator.validate(txt).is_valid_format,
        )
        total_ms += (time.perf_counter() - t0) * 1000.0
        multi_variant_pairs.append((gt_raw, best.corrected_text))

    if not multi_variant_pairs:
        return {
            "status": "skipped_no_labeled_samples",
            "skipped_unlabeled": skipped_unlabeled,
        }

    overall = compute_ocr_metrics(
        multi_variant_pairs,
        skipped_unlabeled=skipped_unlabeled,
        total_time_ms=total_ms,
    )
    per_variant = {
        vname: compute_ocr_metrics(vpairs).__dict__
        for vname, vpairs in variant_pairs.items()
    }

    return {
        "status": "evaluated",
        "multi_variant_best": overall.__dict__,
        "per_preprocessing_variant": per_variant,
    }


def evaluate_end_to_end_samples(
    e2e_csv_path: Path,
    detector: PlateDetector,
    ocr_reader: BaseOCRReader,
    config_root: Path,
) -> dict[str, Any]:
    """Evaluate full image pipeline (detection + OCR + validation) on ground-truth samples."""
    if not e2e_csv_path.is_file():
        return {"status": "skipped_missing_e2e_csv", "e2e_csv": str(e2e_csv_path)}
    if not detector.is_ready:
        return {"status": "skipped_detector_not_ready", "model_status": detector.status.value}

    cfg = load_app_config(project_root=config_root)
    validator = PlateValidator(cfg.settings.validation)

    with e2e_csv_path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    total = 0
    exact_e2e_hits = 0
    failures = 0
    total_ms = 0.0

    for row in rows:
        rel_img = (row.get("image_path") or "").strip()
        gt_plate = normalize_plate_text(row.get("ground_truth") or "")
        if not rel_img or not gt_plate:
            continue

        img_path = (e2e_csv_path.parent / rel_img).resolve()
        if not img_path.is_file():
            continue

        img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if img is None:
            failures += 1
            total += 1
            continue

        total += 1
        t0 = time.perf_counter()
        det_res = detector.detect_image(img)
        if not det_res.success or not det_res.detections:
            failures += 1
            total_ms += (time.perf_counter() - t0) * 1000.0
            continue

        matched_exact = False
        for det in det_res.detections:
            x1, y1, x2, y2 = det.bbox_xyxy
            # Optional IoU verification if ground-truth bbox columns exist
            if all(k in row and row[k] for k in ("x1", "y1", "x2", "y2")):
                gt_box = (int(row["x1"]), int(row["y1"]), int(row["x2"]), int(row["y2"]))
                if compute_iou_xyxy(det.bbox_xyxy, gt_box) < 0.50:
                    continue

            crop = img[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            variants = generate_preprocessing_variants(
                crop,
                settings=cfg.settings.processing,
                enabled_variants=cfg.settings.ocr.candidate_variants,
            )
            candidates = [
                process_ocr_reading(
                    ocr_reader.read_text(v.image, variant_name=v.name),
                    enable_position_aware_correction=cfg.settings.ocr.enable_position_aware_correction,
                )
                for v in variants
            ]
            best = select_best_ocr_candidate(
                candidates,
                validator_fn=lambda txt: validator.validate(txt).is_valid_format,
            )
            if best.corrected_text == gt_plate:
                matched_exact = True
                break

        total_ms += (time.perf_counter() - t0) * 1000.0
        if matched_exact:
            exact_e2e_hits += 1
        else:
            failures += 1

    if total == 0:
        return {"status": "skipped_no_valid_e2e_rows"}

    avg_ms = total_ms / float(total)
    ips = 1000.0 / avg_ms if avg_ms > 0 else 0.0
    return {
        "status": "evaluated",
        "sample_count": total,
        "exact_e2e_recognition_rate": round(float(exact_e2e_hits) / float(total), 4),
        "failure_rate": round(float(failures) / float(total), 4),
        "avg_processing_time_ms": round(avg_ms, 2),
        "images_per_sec": round(ips, 2),
    }


def collect_hardware_profile(device_used: str) -> dict[str, Any]:
    """Record reproducible hardware and software evaluation environment."""
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "cpu_logical_cores": os.cpu_count(),
        "torch_version": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device_name": (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        ),
        "evaluation_device": device_used,
    }


def _parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate plate detector and OCR pipeline on independent test data."
    )
    parser.add_argument("--weights", default="models/yolo_plate_best.pt")
    parser.add_argument("--data", default="datasets/license_plates/data.yaml")
    parser.add_argument("--ocr-csv", default="datasets/ocr/annotations.csv")
    parser.add_argument("--e2e-csv", default="datasets/ocr/e2e_annotations.csv")
    parser.add_argument("--output", default="outputs/evaluation_report.json")
    return parser.parse_args(list(argv) if argv is not None else None)


def main() -> int:
    args = _parse_args()
    cfg = load_app_config(project_root=PROJECT_ROOT)

    from dataclasses import replace

    eval_model_cfg = replace(cfg.model, weights_path=args.weights)
    load_res = load_plate_model(eval_model_cfg, project_root=PROJECT_ROOT)
    detector = PlateDetector(load_result=load_res, model_config=eval_model_cfg)
    ocr_reader = EasyOCRReader(
        settings=cfg.settings.ocr,
        device=load_res.device,
        model_storage_directory=PROJECT_ROOT / "models" / ".easyocr",
    )

    weights_abs = (
        Path(args.weights)
        if Path(args.weights).is_absolute()
        else (PROJECT_ROOT / args.weights)
    )
    data_abs = (
        Path(args.data)
        if Path(args.data).is_absolute()
        else (PROJECT_ROOT / args.data)
    )
    ocr_abs = (
        Path(args.ocr_csv)
        if Path(args.ocr_csv).is_absolute()
        else (PROJECT_ROOT / args.ocr_csv)
    )
    e2e_abs = (
        Path(args.e2e_csv)
        if Path(args.e2e_csv).is_absolute()
        else (PROJECT_ROOT / args.e2e_csv)
    )

    det_report = (
        evaluate_detection_test_split(
            weights_path=weights_abs,
            data_yaml_path=data_abs,
            imgsz=cfg.model.imgsz,
            device=load_res.device,
        )
        if load_res.status == ModelStatus.READY
        else {"status": f"skipped_{load_res.status.value}", "message": load_res.message}
    )

    ocr_report = evaluate_ocr_csv(
        ocr_csv_path=ocr_abs,
        ocr_reader=ocr_reader,
        config_root=PROJECT_ROOT,
    )
    e2e_report = evaluate_end_to_end_samples(
        e2e_csv_path=e2e_abs,
        detector=detector,
        ocr_reader=ocr_reader,
        config_root=PROJECT_ROOT,
    )

    full_report = {
        "hardware_and_conditions": collect_hardware_profile(load_res.device),
        "weights_sha256": load_res.weights_sha256,
        "detection_evaluation": det_report,
        "ocr_evaluation": ocr_report,
        "end_to_end_evaluation": e2e_report,
    }

    out_path = (
        Path(args.output)
        if Path(args.output).is_absolute()
        else (PROJECT_ROOT / args.output)
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    print(json.dumps(full_report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
