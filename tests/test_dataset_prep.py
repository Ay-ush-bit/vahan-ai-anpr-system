"""Unit tests for dataset quality validation, VOC conversion, and anti-leakage checks."""

from __future__ import annotations

import csv
import shutil
from pathlib import Path

import cv2
import numpy as np

from scripts.prepare_dataset import (
    audit_split_leakage,
    convert_pascal_voc_xml_to_yolo,
    generate_ocr_annotations_template,
    prepare_detection_dataset,
)


def _write_distinct_vehicle_image(path: Path, seed: int, label_offset: int = 0) -> None:
    rng = np.random.default_rng(seed)
    img = rng.integers(20, 220, size=(120, 200, 3), dtype=np.uint8)
    # Draw distinct geometric patterns per image so dHashes are clearly separated
    cv2.rectangle(img, (20 + label_offset, 30), (140, 80), (255, 255, 255), -1)
    cv2.circle(img, (30 + seed * 12 % 140, 20 + seed * 7 % 70), 15, (0, 0, 0), -1)
    cv2.imwrite(str(path), img)


def test_prepare_dataset_quality_checks_and_zero_leakage(tmp_path: Path) -> None:
    """Audits corruption, duplicates, missing/bad labels, and leakage-free splitting."""
    raw = tmp_path / "raw"
    (raw / "images").mkdir(parents=True)
    (raw / "labels").mkdir(parents=True)

    # Create 6 distinct valid images + labels
    for idx in range(6):
        img_p = raw / "images" / f"car_{idx}.jpg"
        lbl_p = raw / "labels" / f"car_{idx}.txt"
        _write_distinct_vehicle_image(img_p, seed=idx + 1, label_offset=idx * 4)
        lbl_p.write_text("0 0.500000 0.500000 0.400000 0.250000\n", encoding="utf-8")

    # 1. Exact SHA-256 duplicate of car_0
    shutil.copy2(raw / "images" / "car_0.jpg", raw / "images" / "car_0_copy.jpg")
    (raw / "labels" / "car_0_copy.txt").write_text(
        "0 0.500000 0.500000 0.400000 0.250000\n", encoding="utf-8"
    )

    # 2. Corrupted image
    (raw / "images" / "corrupt.jpg").write_bytes(b"NOT_A_JPEG_FILE")
    (raw / "labels" / "corrupt.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    # 3. Missing label
    _write_distinct_vehicle_image(raw / "images" / "missing_lbl.jpg", seed=99)

    # 4. Invalid bounding box coordinates (> 1.0)
    _write_distinct_vehicle_image(raw / "images" / "bad_box.jpg", seed=77)
    (raw / "labels" / "bad_box.txt").write_text("0 1.4 0.5 0.4 0.2\n", encoding="utf-8")

    out_dir = tmp_path / "prepared"
    report = prepare_detection_dataset(
        source_dir=raw,
        output_dir=out_dir,
        val_ratio=0.17,
        test_ratio=0.17,
        seed=42,
    )

    assert report.total_images_scanned == 10
    assert report.corrupted_images == ["corrupt.jpg"]
    assert len(report.exact_duplicates_removed) == 1
    assert report.missing_annotations == ["missing_lbl.jpg"]
    assert len(report.invalid_annotations) == 1
    assert report.valid_samples == 6
    assert report.class_distribution == {0: 6}
    assert sum(report.split_counts.values()) == 6
    assert report.split_counts["train"] >= 1
    assert report.split_counts["val"] >= 1
    assert report.split_counts["test"] >= 1
    assert report.leakage_detected is False
    assert (out_dir / "data.yaml").is_file()
    assert (out_dir / "quality_report.json").is_file()

    # Generate OCR annotation template without fabricated labels
    ocr_csv = generate_ocr_annotations_template(out_dir, tmp_path / "ocr", split="test")
    with ocr_csv.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == report.split_counts["test"]
    assert all(r["ground_truth"] == "" for r in rows)

    # Intentionally plant leakage across train and test and verify audit catches it
    train_img = next((out_dir / "images" / "train").iterdir())
    shutil.copy2(train_img, out_dir / "images" / "test" / "leaked_copy.jpg")
    leaked, details = audit_split_leakage(out_dir)
    assert leaked is True
    assert len(details) >= 1


def test_convert_pascal_voc_xml_to_yolo(tmp_path: Path) -> None:
    """Converts Pascal VOC XML bounding box coordinates to normalized YOLO format."""
    xml_file = tmp_path / "sample.xml"
    xml_file.write_text(
        """<annotation>
  <size><width>400</width><height>200</height></size>
  <object>
    <name>number_plate</name>
    <bndbox><xmin>100</xmin><ymin>80</ymin><xmax>300</xmax><ymax>140</ymax></bndbox>
  </object>
</annotation>""",
        encoding="utf-8",
    )
    boxes, errs = convert_pascal_voc_xml_to_yolo(
        xml_file, img_width=400, img_height=200, target_labels={"number_plate"}
    )
    assert errs == []
    assert len(boxes) == 1
    cls_id, xc, yc, bw, bh = boxes[0]
    assert cls_id == 0
    assert xc == 0.5
    assert yc == 0.55
    assert bw == 0.5
    assert bh == 0.3
