"""Unit tests for OpenCV image loading, cropping, and preprocessing stages."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.processing import (
    ImageProcessingError,
    apply_adaptive_threshold,
    apply_bilateral_filter,
    apply_clahe,
    apply_gaussian_blur,
    correct_plate_perspective,
    crop_plate,
    generate_preprocessing_variants,
    load_image_from_bytes,
    load_image_from_path,
    resize_plate_crop,
    to_grayscale,
)
from src.utils.config_loader import ProcessingSettings
from src.utils.file_utils import FileValidationError


def _make_sample_settings(debug_save: bool = False) -> ProcessingSettings:
    return ProcessingSettings(
        crop_padding_ratio=0.10,
        min_plate_width_px=160,
        clahe_clip_limit=2.0,
        clahe_tile_grid_size=(8, 8),
        bilateral_d=5,
        bilateral_sigma_color=50.0,
        bilateral_sigma_space=50.0,
        enable_perspective_correction=True,
        enable_adaptive_threshold_candidate=True,
        debug_save_intermediates=debug_save,
    )


def _encode_png(image: np.ndarray) -> bytes:
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    return encoded.tobytes()


def test_load_image_from_bytes_and_path(tmp_path: Path) -> None:
    """Decodes valid images and rejects corrupted or oversized-dimension payloads."""
    img = np.full((120, 240, 3), 180, dtype=np.uint8)
    png_bytes = _encode_png(img)

    loaded = load_image_from_bytes(png_bytes, "vehicle.png")
    assert loaded.width == 240
    assert loaded.height == 120
    assert loaded.channels == 3

    img_path = tmp_path / "vehicle.png"
    img_path.write_bytes(png_bytes)
    loaded_file = load_image_from_path(img_path)
    assert loaded_file.width == 240

    # Dimension cap rejection
    with pytest.raises(ImageProcessingError):
        load_image_from_bytes(png_bytes, "vehicle.png", max_width=100)

    # Corrupted JPEG signature with invalid body
    with pytest.raises(ImageProcessingError):
        load_image_from_bytes(b"\xff\xd8\xffcorrupted_payload", "corrupt.jpg")

    # Wrong magic header
    with pytest.raises(FileValidationError):
        load_image_from_bytes(b"not_a_png", "fake.png")


def test_crop_plate_padding_and_clipping() -> None:
    """Crops bounding box with padding safely clipped inside image borders."""
    img = np.zeros((100, 200, 3), dtype=np.uint8)
    crop = crop_plate(img, (10, 10, 110, 60), padding_ratio=0.10)
    # 10% padding on w=100 -> +10px each side (x: 0..120), h=50 -> +5px each side (y: 5..65)
    assert crop.shape == (60, 120, 3)

    # Edge clipping at boundary
    edge_crop = crop_plate(img, (0, 0, 200, 100), padding_ratio=0.20)
    assert edge_crop.shape == (100, 200, 3)

    with pytest.raises(ImageProcessingError):
        crop_plate(img, (50, 50, 50, 80))


def test_enhancement_stages_and_resize() -> None:
    """Individual OpenCV filters preserve expected shapes and channel counts."""
    bgr = np.random.default_rng(42).integers(0, 255, size=(40, 80, 3), dtype=np.uint8)
    gray = to_grayscale(bgr)
    assert gray.shape == (40, 80)

    blurred = apply_gaussian_blur(gray, (4, 4))  # even kernel normalized to odd (5,5)
    assert blurred.shape == (40, 80)

    bilateral = apply_bilateral_filter(bgr, d=5)
    assert bilateral.shape == (40, 80, 3)

    clahe_gray = apply_clahe(gray)
    clahe_bgr = apply_clahe(bgr)
    assert clahe_gray.shape == (40, 80)
    assert clahe_bgr.shape == (40, 80, 3)

    thresh = apply_adaptive_threshold(gray, block_size=12)
    assert thresh.shape == (40, 80)
    assert set(np.unique(thresh)).issubset({0, 255})

    upscaled = resize_plate_crop(bgr, min_width_px=160)
    assert upscaled.shape[1] == 160
    assert upscaled.shape[0] == 80


def test_correct_plate_perspective_and_variants(tmp_path: Path) -> None:
    """Detects clean quadrilateral contours and writes debug variants only when enabled."""
    canvas = np.zeros((160, 320, 3), dtype=np.uint8)
    quad = np.array([[40, 30], [280, 40], [270, 125], [30, 115]], dtype=np.int32)
    cv2.fillConvexPoly(canvas, quad, (240, 240, 240))

    warped = correct_plate_perspective(canvas)
    assert warped is not None
    assert warped.shape[1] >= 180

    blank = np.zeros((100, 200, 3), dtype=np.uint8)
    assert correct_plate_perspective(blank) is None

    # Variants without debug write
    settings_no_debug = _make_sample_settings(debug_save=False)
    variants = generate_preprocessing_variants(
        canvas,
        settings=settings_no_debug,
        debug_output_dir=tmp_path / "debug",
        debug_prefix="plate0",
    )
    names = [v.name for v in variants]
    assert names[0] == "original_crop"
    assert "gray_clahe" in names
    assert "adaptive_threshold" in names
    assert not (tmp_path / "debug").exists()

    # Variants with debug write enabled
    settings_debug = _make_sample_settings(debug_save=True)
    generate_preprocessing_variants(
        canvas,
        settings=settings_debug,
        debug_output_dir=tmp_path / "debug",
        debug_prefix="plate0",
    )
    saved_files = list((tmp_path / "debug").glob("plate0_*.png"))
    assert len(saved_files) >= 5
