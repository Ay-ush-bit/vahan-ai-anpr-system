"""Dataset quality audit, Pascal-VOC conversion, deduplication, and leakage-safe splitting.

Implements Section 5 data quality rules:
- Corrupted image detection
- Exact (SHA-256) and near-duplicate (perceptual dHash) detection
- Missing annotation detection
- Invalid YOLO bounding-box detection
- Class distribution & box geometry analysis
- Group-aware train/val/test separation preventing near-identical vehicle leakage
- Optional OCR crop template generation (without fabricating OCR labels)
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import shutil
import sys
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np
import yaml
from PIL import Image, UnidentifiedImageError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.logger import get_logger

_logger = get_logger(__name__)
_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


@dataclass(frozen=True)
class ImageSampleRecord:
    """Validated image/label pair with deduplication hashes."""

    image_path: Path
    label_path: Path | None
    sha256: str
    dhash_int: int
    width: int
    height: int
    boxes: tuple[tuple[int, float, float, float, float], ...]
    source_group: str = ""


@dataclass(frozen=True)
class DatasetQualityReport:
    """Summary of data quality checks and train/val/test split counts."""

    total_images_scanned: int
    corrupted_images: list[str]
    exact_duplicates_removed: list[str]
    missing_annotations: list[str]
    invalid_annotations: list[str]
    valid_samples: int
    near_duplicate_clusters: int
    class_distribution: dict[int, int]
    split_counts: dict[str, int]
    leakage_detected: bool
    leakage_details: list[str]


def compute_sha256_file(path: Path) -> str:
    """Compute exact SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_dhash(gray_or_bgr: np.ndarray, hash_size: int = 8) -> int:
    """Compute 64-bit difference hash (dHash) for near-duplicate image grouping."""
    gray = (
        cv2.cvtColor(gray_or_bgr, cv2.COLOR_BGR2GRAY)
        if gray_or_bgr.ndim == 3
        else gray_or_bgr
    )
    resized = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = resized[:, 1:] > resized[:, :-1]
    bits = 0
    for val in diff.flatten():
        bits = (bits << 1) | int(bool(val))
    return bits


def hamming_distance(hash_a: int, hash_b: int) -> int:
    """Compute Hamming distance between two integer perceptual hashes."""
    return (hash_a ^ hash_b).bit_count()


def verify_and_decode_image(image_path: Path) -> tuple[np.ndarray, int, int] | None:
    """Verify image integrity using Pillow + OpenCV; return None if corrupted."""
    try:
        with Image.open(image_path) as pil_img:
            pil_img.verify()
    except (UnidentifiedImageError, OSError, ValueError):
        return None

    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        return None
    h, w = img.shape[:2]
    if w <= 0 or h <= 0:
        return None
    return img, w, h


def parse_yolo_label_file(
    label_path: Path,
    allowed_class_ids: set[int] | None = None,
) -> tuple[list[tuple[int, float, float, float, float]], list[str]]:
    """Parse and validate normalized YOLO bounding boxes in `[0.0, 1.0]`."""
    errors: list[str] = []
    boxes: list[tuple[int, float, float, float, float]] = []

    text = label_path.read_text(encoding="utf-8").strip()
    if not text:
        return [], ["empty_label_file"]

    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        parts = raw_line.strip().split()
        if len(parts) != 5:
            errors.append(f"line_{line_no}: expected 5 fields, got {len(parts)}")
            continue
        try:
            cls_id = int(parts[0])
            xc = float(parts[1])
            yc = float(parts[2])
            bw = float(parts[3])
            bh = float(parts[4])
        except ValueError:
            errors.append(f"line_{line_no}: non-numeric coordinate")
            continue

        if cls_id < 0 or (allowed_class_ids is not None and cls_id not in allowed_class_ids):
            errors.append(f"line_{line_no}: invalid class_id {cls_id}")
            continue

        if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0):
            errors.append(f"line_{line_no}: center out of [0,1] bounds")
            continue
        if not (0.0 < bw <= 1.0 and 0.0 < bh <= 1.0):
            errors.append(f"line_{line_no}: non-positive or >1 box size")
            continue

        # Allow tiny rounding tolerance near image border
        if (xc - bw / 2.0) < -0.02 or (xc + bw / 2.0) > 1.02:
            errors.append(f"line_{line_no}: box horizontal bounds exceed image")
            continue
        if (yc - bh / 2.0) < -0.02 or (yc + bh / 2.0) > 1.02:
            errors.append(f"line_{line_no}: box vertical bounds exceed image")
            continue

        boxes.append((cls_id, xc, yc, bw, bh))

    if not boxes and not errors:
        errors.append("no_valid_boxes")
    return boxes, errors


def convert_pascal_voc_xml_to_yolo(
    xml_path: Path,
    img_width: int,
    img_height: int,
    target_labels: set[str] | None = None,
) -> tuple[list[tuple[int, float, float, float, float]], list[str]]:
    """Convert a Pascal VOC XML annotation into normalized single-class YOLO boxes."""
    errors: list[str] = []
    boxes: list[tuple[int, float, float, float, float]] = []

    try:
        tree = ET.parse(xml_path)
        root = tree.getroot()
    except ET.ParseError as exc:
        return [], [f"malformed_xml: {exc}"]

    allowed = {lbl.lower() for lbl in target_labels} if target_labels else None
    for obj in root.findall("object"):
        name_el = obj.find("name")
        label_name = (name_el.text or "").strip().lower() if name_el is not None else ""
        if allowed is not None and label_name not in allowed:
            continue

        bnd = obj.find("bndbox")
        if bnd is None:
            errors.append("missing_bndbox")
            continue

        try:
            xmin = float(bnd.findtext("xmin", default=""))
            ymin = float(bnd.findtext("ymin", default=""))
            xmax = float(bnd.findtext("xmax", default=""))
            ymax = float(bnd.findtext("ymax", default=""))
        except ValueError:
            errors.append("non_numeric_bndbox")
            continue

        if xmax <= xmin or ymax <= ymin:
            errors.append("degenerate_bndbox")
            continue

        xmin = max(0.0, min(float(img_width), xmin))
        ymin = max(0.0, min(float(img_height), ymin))
        xmax = max(0.0, min(float(img_width), xmax))
        ymax = max(0.0, min(float(img_height), ymax))

        bw = (xmax - xmin) / float(img_width)
        bh = (ymax - ymin) / float(img_height)
        xc = ((xmin + xmax) / 2.0) / float(img_width)
        yc = ((ymin + ymax) / 2.0) / float(img_height)

        if bw <= 0.0 or bh <= 0.0:
            errors.append("zero_area_bndbox")
            continue
        boxes.append((0, round(xc, 6), round(yc, 6), round(bw, 6), round(bh, 6)))

    if not boxes and not errors:
        errors.append("no_matching_objects_in_xml")
    return boxes, errors


def _discover_source_images(source_dir: Path) -> list[Path]:
    files: list[Path] = []
    for path in sorted(source_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in _IMAGE_EXTENSIONS:
            files.append(path)
    return files


def _find_matching_annotation(image_path: Path, source_dir: Path) -> tuple[Path | None, str]:
    """Locate matching YOLO .txt or Pascal VOC .xml annotation next to or parallel to `image_path`."""
    stem = image_path.stem

    # 1. Parallel labels/ directory (e.g., images/foo.jpg -> labels/foo.txt)
    if image_path.parent.name.lower() == "images":
        sibling_labels = image_path.parent.parent / "labels"
        txt_candidate = sibling_labels / f"{stem}.txt"
        if txt_candidate.is_file():
            return txt_candidate, "yolo"

    # 2. Same folder .txt or .xml
    for suffix, kind in ((".txt", "yolo"), (".xml", "voc")):
        cand = image_path.with_suffix(suffix)
        if cand.is_file():
            return cand, kind

    # 3. Search under source_dir/labels or source_dir/annotations
    for sub in ("labels", "annotations", "Annotations"):
        for suffix, kind in ((".txt", "yolo"), (".xml", "voc")):
            cand = source_dir / sub / f"{stem}{suffix}"
            if cand.is_file():
                return cand, kind

    return None, "missing"


def _cluster_near_duplicates(
    samples: Sequence[ImageSampleRecord],
    max_hamming_distance: int = 5,
) -> list[list[ImageSampleRecord]]:
    """Group exact/near-identical images together so splits never leak one vehicle."""
    n = len(samples)
    visited = [False] * n
    clusters: list[list[ImageSampleRecord]] = []

    for i in range(n):
        if visited[i]:
            continue
        visited[i] = True
        queue = [i]
        cluster = [samples[i]]
        while queue:
            cur = queue.pop()
            for j in range(n):
                if visited[j]:
                    continue
                same_group = (
                    bool(samples[cur].source_group)
                    and samples[cur].source_group == samples[j].source_group
                )
                near_hash = (
                    hamming_distance(samples[cur].dhash_int, samples[j].dhash_int)
                    <= max_hamming_distance
                )
                if same_group or near_hash:
                    visited[j] = True
                    queue.append(j)
                    cluster.append(samples[j])
        clusters.append(cluster)

    return clusters


def audit_split_leakage(
    dataset_root: Path,
    dhash_threshold: int = 4,
) -> tuple[bool, list[str]]:
    """Check prepared train/val/test splits for SHA-256 or near-duplicate dHash leakage."""
    split_hashes: dict[str, list[tuple[Path, str, int]]] = {}
    for split in ("train", "val", "test"):
        img_dir = dataset_root / "images" / split
        entries: list[tuple[Path, str, int]] = []
        if img_dir.is_dir():
            for p in sorted(img_dir.iterdir()):
                if p.is_file() and p.suffix.lower() in _IMAGE_EXTENSIONS:
                    decoded = verify_and_decode_image(p)
                    if decoded is None:
                        continue
                    img, _, _ = decoded
                    entries.append((p, compute_sha256_file(p), compute_dhash(img)))
        split_hashes[split] = entries

    leak_notes: list[str] = []
    splits = ("train", "val", "test")
    for idx, s1 in enumerate(splits):
        for s2 in splits[idx + 1 :]:
            sha_map_s2 = {sha: p for p, sha, _ in split_hashes[s2]}
            for p1, sha1, dh1 in split_hashes[s1]:
                if sha1 in sha_map_s2:
                    leak_notes.append(
                        f"Exact SHA-256 duplicate between {s1}/{p1.name} and {s2}/{sha_map_s2[sha1].name}"
                    )
                    continue
                for p2, _sha2, dh2 in split_hashes[s2]:
                    dist = hamming_distance(dh1, dh2)
                    if dist <= dhash_threshold:
                        leak_notes.append(
                            f"Near-duplicate (dHash dist={dist}) between {s1}/{p1.name} and {s2}/{p2.name}"
                        )
                        break

    return (len(leak_notes) > 0), leak_notes


def prepare_detection_dataset(
    source_dir: str | Path,
    output_dir: str | Path,
    *,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    near_dup_hamming: int = 5,
    voc_target_labels: set[str] | None = None,
) -> DatasetQualityReport:
    """Validate, deduplicate, convert, and group-split a YOLO plate dataset."""
    if not (0.0 < val_ratio < 0.5 and 0.0 < test_ratio < 0.5 and (val_ratio + test_ratio) < 0.9):
        raise ValueError("val_ratio and test_ratio must leave >= 10% for train.")

    src = Path(source_dir).resolve()
    out = Path(output_dir).resolve()
    if not src.is_dir():
        raise FileNotFoundError(f"Source dataset directory not found: {src}")

    discovered = _discover_source_images(src)
    corrupted: list[str] = []
    exact_dups: list[str] = []
    missing_ann: list[str] = []
    invalid_ann: list[str] = []
    valid_samples: list[ImageSampleRecord] = []
    seen_sha: set[str] = set()
    class_dist: Counter[int] = Counter()

    for img_path in discovered:
        decoded = verify_and_decode_image(img_path)
        if decoded is None:
            corrupted.append(img_path.name)
            continue

        img_mat, width, height = decoded
        sha = compute_sha256_file(img_path)
        if sha in seen_sha:
            exact_dups.append(img_path.name)
            continue
        seen_sha.add(sha)

        ann_path, ann_kind = _find_matching_annotation(img_path, src)
        if ann_path is None:
            missing_ann.append(img_path.name)
            continue

        if ann_kind == "yolo":
            boxes, errs = parse_yolo_label_file(ann_path, allowed_class_ids={0})
        else:
            boxes, errs = convert_pascal_voc_xml_to_yolo(
                ann_path,
                img_width=width,
                img_height=height,
                target_labels=voc_target_labels or {"number_plate", "license_plate", "plate"},
            )

        if errs or not boxes:
            invalid_ann.append(f"{img_path.name}: {', '.join(errs)}")
            continue

        for box in boxes:
            class_dist[box[0]] += 1

        dhash_val = compute_dhash(img_mat)
        valid_samples.append(
            ImageSampleRecord(
                image_path=img_path,
                label_path=ann_path,
                sha256=sha,
                dhash_int=dhash_val,
                width=width,
                height=height,
                boxes=tuple(boxes),
            )
        )

    clusters = _cluster_near_duplicates(valid_samples, max_hamming_distance=near_dup_hamming)
    rng = random.Random(seed)
    rng.shuffle(clusters)

    total_valid = len(valid_samples)
    target_test = int(round(total_valid * test_ratio))
    target_val = int(round(total_valid * val_ratio))

    splits: dict[str, list[ImageSampleRecord]] = {"train": [], "val": [], "test": []}
    # Assign whole clusters so near-identical vehicle shots stay together.
    # Ensure train receives at least one cluster first when total clusters >= 3.
    ordered_clusters = sorted(clusters, key=len, reverse=True)
    if ordered_clusters:
        splits["train"].extend(ordered_clusters[0])
        remaining = ordered_clusters[1:]
    else:
        remaining = []

    for cluster in remaining:
        if len(splits["test"]) < target_test and len(clusters) >= 3:
            splits["test"].extend(cluster)
        elif len(splits["val"]) < target_val and len(clusters) >= 2:
            splits["val"].extend(cluster)
        else:
            splits["train"].extend(cluster)

    for split_name in ("train", "val", "test"):
        (out / "images" / split_name).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split_name).mkdir(parents=True, exist_ok=True)

        for idx, sample in enumerate(splits[split_name]):
            dest_stem = f"{split_name}_{idx:05d}_{sample.sha256[:8]}"
            dest_img = out / "images" / split_name / f"{dest_stem}{sample.image_path.suffix.lower()}"
            dest_lbl = out / "labels" / split_name / f"{dest_stem}.txt"
            shutil.copy2(sample.image_path, dest_img)
            label_lines = [
                f"{b[0]} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f} {b[4]:.6f}"
                for b in sample.boxes
            ]
            dest_lbl.write_text("\n".join(label_lines) + "\n", encoding="utf-8")

    data_yaml = {
        "path": out.as_posix(),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {0: "license_plate"},
    }
    (out / "data.yaml").write_text(
        yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8"
    )

    leakage_detected, leakage_details = audit_split_leakage(
        out, dhash_threshold=max(0, near_dup_hamming - 1)
    )

    report = DatasetQualityReport(
        total_images_scanned=len(discovered),
        corrupted_images=corrupted,
        exact_duplicates_removed=exact_dups,
        missing_annotations=missing_ann,
        invalid_annotations=invalid_ann,
        valid_samples=total_valid,
        near_duplicate_clusters=len(clusters),
        class_distribution=dict(class_dist),
        split_counts={k: len(v) for k, v in splits.items()},
        leakage_detected=leakage_detected,
        leakage_details=leakage_details,
    )

    (out / "quality_report.json").write_text(
        json.dumps(report.__dict__, indent=2), encoding="utf-8"
    )
    return report


def generate_ocr_annotations_template(
    dataset_root: str | Path,
    ocr_output_dir: str | Path,
    split: str = "test",
    max_crops: int = 200,
) -> Path:
    """Crop plates from YOLO labels into `datasets/ocr/images/` with an empty-label CSV template.

    Never fabricates ground-truth plate text; `ground_truth` stays blank for manual labeling.
    """
    src_root = Path(dataset_root).resolve()
    ocr_root = Path(ocr_output_dir).resolve()
    img_dir = src_root / "images" / split
    lbl_dir = src_root / "labels" / split
    out_images = ocr_root / "images"
    out_images.mkdir(parents=True, exist_ok=True)
    csv_path = ocr_root / "annotations.csv"

    rows: list[list[str]] = []
    count = 0
    if img_dir.is_dir():
        for img_path in sorted(img_dir.iterdir()):
            if count >= max_crops:
                break
            if img_path.suffix.lower() not in _IMAGE_EXTENSIONS:
                continue
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.is_file():
                continue
            decoded = verify_and_decode_image(img_path)
            if decoded is None:
                continue
            img_mat, w, h = decoded
            boxes, errs = parse_yolo_label_file(lbl_path)
            if errs or not boxes:
                continue

            for box_idx, (_, xc, yc, bw, bh) in enumerate(boxes):
                if count >= max_crops:
                    break
                x1 = max(0, int(round((xc - bw / 2.0) * w)))
                y1 = max(0, int(round((yc - bh / 2.0) * h)))
                x2 = min(w, int(round((xc + bw / 2.0) * w)))
                y2 = min(h, int(round((yc + bh / 2.0) * h)))
                if x2 <= x1 or y2 <= y1:
                    continue
                crop = img_mat[y1:y2, x1:x2]
                crop_name = f"plate_{count + 1:04d}.jpg"
                cv2.imwrite(str(out_images / crop_name), crop)
                layout = "double_line" if (x2 - x1) / max(1, (y2 - y1)) < 2.2 else "single_line"
                rows.append([crop_name, "", layout, "unverified"])
                count += 1

    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image_name", "ground_truth", "plate_layout", "condition"])
        writer.writerows(rows)

    return csv_path


def _parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate, deduplicate, and split license plate datasets safely."
    )
    parser.add_argument(
        "--source",
        default="datasets/raw",
        help="Raw downloaded dataset directory containing images and YOLO/VOC labels.",
    )
    parser.add_argument(
        "--output",
        default="datasets/license_plates",
        help="Target YOLO dataset directory.",
    )
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--near-dup-hamming", type=int, default=5)
    parser.add_argument(
        "--build-ocr-template",
        action="store_true",
        help="Also generate unlabelled OCR crops and datasets/ocr/annotations.csv template from test split.",
    )
    parser.add_argument("--ocr-output", default="datasets/ocr")
    return parser.parse_args(list(argv) if argv is not None else None)


def main() -> int:
    args = _parse_args()
    try:
        report = prepare_detection_dataset(
            source_dir=args.source,
            output_dir=args.output,
            val_ratio=args.val_ratio,
            test_ratio=args.test_ratio,
            seed=args.seed,
            near_dup_hamming=args.near_dup_hamming,
        )
    except Exception as exc:
        print(f"Dataset preparation failed: {exc}")
        return 1

    print(json.dumps(report.__dict__, indent=2))
    if args.build_ocr_template:
        csv_path = generate_ocr_annotations_template(
            dataset_root=args.output,
            ocr_output_dir=args.ocr_output,
        )
        print(f"Generated OCR template at {csv_path}")

    return 1 if report.leakage_detected else 0


if __name__ == "__main__":
    raise SystemExit(main())
