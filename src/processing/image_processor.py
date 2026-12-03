"""OpenCV image validation, cropping, and configurable plate enhancement stages."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

from src.utils.config_loader import ProcessingSettings
from src.utils.file_utils import ValidatedMediaInfo, sanitize_display_filename, validate_image_bytes
from src.utils.logger import get_logger

_logger = get_logger(__name__)


class ImageProcessingError(ValueError):
    """Raised when image decoding, dimension validation, or cropping fails."""


@dataclass(frozen=True)
class LoadedImageResult:
    """Validated BGR OpenCV image loaded from bytes or disk."""

    image: np.ndarray
    width: int
    height: int
    channels: int
    media_info: ValidatedMediaInfo


@dataclass(frozen=True)
class CropVariant:
    """Single preprocessed crop candidate alongside its variant identifier."""

    name: str
    image: np.ndarray


def validate_loaded_matrix(
    image: np.ndarray,
    max_width: int = 4096,
    max_height: int = 4096,
) -> tuple[int, int, int]:
    """Validate an already-decoded OpenCV image array."""
    if not isinstance(image, np.ndarray) or image.size == 0:
        raise ImageProcessingError("Decoded image is empty.")
    if image.ndim not in (2, 3):
        raise ImageProcessingError(f"Unsupported image rank: {image.ndim}")

    height, width = image.shape[:2]
    channels = 1 if image.ndim == 2 else int(image.shape[2])
    if width <= 0 or height <= 0:
        raise ImageProcessingError(f"Invalid image dimensions: {width}x{height}")
    if width > max_width or height > max_height:
        raise ImageProcessingError(
            f"Image dimensions ({width}x{height}) exceed limit ({max_width}x{max_height})."
        )
    return width, height, channels


def load_image_from_bytes(
    data: bytes,
    filename: str,
    max_size_mb: float = 10.0,
    max_width: int = 4096,
    max_height: int = 4096,
    allowed_extensions: Sequence[str] = ("jpg", "jpeg", "png"),
) -> LoadedImageResult:
    """Validate raw image bytes, decode with OpenCV, and enforce dimension caps."""
    media_info = validate_image_bytes(
        data=data,
        filename=filename,
        max_size_mb=max_size_mb,
        allowed_extensions=allowed_extensions,
    )
    arr = np.frombuffer(data, dtype=np.uint8)
    decoded = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if decoded is None:
        raise ImageProcessingError("Failed to decode image payload; file may be corrupted.")

    width, height, channels = validate_loaded_matrix(
        decoded,
        max_width=max_width,
        max_height=max_height,
    )
    return LoadedImageResult(
        image=decoded,
        width=width,
        height=height,
        channels=channels,
        media_info=media_info,
    )


def load_image_from_path(
    image_path: str | Path,
    max_size_mb: float = 10.0,
    max_width: int = 4096,
    max_height: int = 4096,
    allowed_extensions: Sequence[str] = ("jpg", "jpeg", "png"),
) -> LoadedImageResult:
    """Read an image file from disk securely and decode with validation."""
    path = Path(image_path)
    if not path.is_file():
        raise ImageProcessingError(f"Image file not found: {path.name}")
    payload = path.read_bytes()
    return load_image_from_bytes(
        data=payload,
        filename=path.name,
        max_size_mb=max_size_mb,
        max_width=max_width,
        max_height=max_height,
        allowed_extensions=allowed_extensions,
    )


def crop_plate(
    image: np.ndarray,
    bbox_xyxy: tuple[int, int, int, int],
    padding_ratio: float = 0.08,
) -> np.ndarray:
    """Extract a padded license plate crop safely clipped to image boundaries."""
    width, height, _ = validate_loaded_matrix(image, max_width=16384, max_height=16384)
    x1, y1, x2, y2 = bbox_xyxy
    if x2 <= x1 or y2 <= y1:
        raise ImageProcessingError(f"Invalid bounding box coordinates: {bbox_xyxy}")

    box_w = x2 - x1
    box_h = y2 - y1
    pad_x = int(round(box_w * max(0.0, padding_ratio)))
    pad_y = int(round(box_h * max(0.0, padding_ratio)))

    cx1 = max(0, x1 - pad_x)
    cy1 = max(0, y1 - pad_y)
    cx2 = min(width, x2 + pad_x)
    cy2 = min(height, y2 + pad_y)
    if cx2 <= cx1 or cy2 <= cy1:
        raise ImageProcessingError(f"Cropped region is empty for box {bbox_xyxy}")

    return image[cy1:cy2, cx1:cx2].copy()


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert BGR/BGRA image to single-channel grayscale (returns copy if already 2D)."""
    if image.ndim == 2:
        return image.copy()
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def apply_gaussian_blur(
    image: np.ndarray,
    kernel_size: tuple[int, int] = (3, 3),
) -> np.ndarray:
    """Apply mild Gaussian denoising while ensuring odd positive kernel dimensions."""
    kx = max(1, kernel_size[0] | 1)
    ky = max(1, kernel_size[1] | 1)
    return cv2.GaussianBlur(image, (kx, ky), 0)


def apply_bilateral_filter(
    image: np.ndarray,
    d: int = 9,
    sigma_color: float = 75.0,
    sigma_space: float = 75.0,
) -> np.ndarray:
    """Apply edge-preserving bilateral filtering to suppress sensor noise."""
    return cv2.bilateralFilter(image, d=d, sigmaColor=sigma_color, sigmaSpace=sigma_space)


def apply_clahe(
    image: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Enhance local contrast via CLAHE (supports grayscale and 3-channel BGR)."""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    if image.ndim == 2:
        return clahe.apply(image)

    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    enhanced_l = clahe.apply(l_chan)
    merged = cv2.merge((enhanced_l, a_chan, b_chan))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)


def apply_adaptive_threshold(
    gray_image: np.ndarray,
    block_size: int = 15,
    c_const: int = 4,
) -> np.ndarray:
    """Apply Gaussian adaptive thresholding for uneven plate illumination."""
    gray = to_grayscale(gray_image)
    valid_block = max(3, block_size | 1)
    return cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        valid_block,
        c_const,
    )


def resize_plate_crop(image: np.ndarray, min_width_px: int = 160) -> np.ndarray:
    """Upscale narrow crops to `min_width_px` using bicubic interpolation."""
    height, width = image.shape[:2]
    if width <= 0 or height <= 0:
        raise ImageProcessingError("Cannot resize empty crop.")
    if width >= min_width_px:
        return image.copy()

    scale = float(min_width_px) / float(width)
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_CUBIC)


def _order_quad_points(points: np.ndarray) -> np.ndarray:
    """Order 4 corner coordinates as [top-left, top-right, bottom-right, bottom-left]."""
    pts = points.reshape(4, 2).astype(np.float32)
    sums = pts.sum(axis=1)
    diffs = np.diff(pts, axis=1).reshape(-1)
    return np.array(
        [
            pts[np.argmin(sums)],
            pts[np.argmin(diffs)],
            pts[np.argmax(sums)],
            pts[np.argmax(diffs)],
        ],
        dtype=np.float32,
    )


def correct_plate_perspective(
    crop: np.ndarray,
    min_area_ratio: float = 0.25,
) -> np.ndarray | None:
    """Detect a dominant 4-corner plate contour and warp to a rectified view.

    Returns `None` when no clean quadrilateral contour is found so callers never
    replace the original crop with an arbitrarily warped distortion.
    """
    height, width = crop.shape[:2]
    crop_area = float(width * height)
    if crop_area <= 0 or width < 24 or height < 12:
        return None

    gray = to_grayscale(crop)
    blurred = apply_gaussian_blur(gray, (5, 5))
    edges = cv2.Canny(blurred, 50, 150)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < crop_area * min_area_ratio:
            continue
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.03 * perimeter, True)
        if len(approx) != 4:
            continue

        ordered = _order_quad_points(approx)
        tl, tr, br, bl = ordered
        top_w = float(np.linalg.norm(tr - tl))
        bot_w = float(np.linalg.norm(br - bl))
        left_h = float(np.linalg.norm(bl - tl))
        right_h = float(np.linalg.norm(br - tr))

        dst_w = int(round(max(top_w, bot_w)))
        dst_h = int(round(max(left_h, right_h)))
        if dst_w < 20 or dst_h < 10:
            continue

        aspect = float(dst_w) / float(dst_h)
        if not (0.9 <= aspect <= 8.0):
            continue

        dst_pts = np.array(
            [[0, 0], [dst_w - 1, 0], [dst_w - 1, dst_h - 1], [0, dst_h - 1]],
            dtype=np.float32,
        )
        matrix = cv2.getPerspectiveTransform(ordered, dst_pts)
        return cv2.warpPerspective(crop, matrix, (dst_w, dst_h))

    return None


def generate_preprocessing_variants(
    crop: np.ndarray,
    settings: ProcessingSettings,
    enabled_variants: Sequence[str] | None = None,
    debug_output_dir: Path | None = None,
    debug_prefix: str = "plate",
) -> list[CropVariant]:
    """Build configurable preprocessing candidates while always preserving original crop."""
    validate_loaded_matrix(crop, max_width=8192, max_height=8192)
    requested = list(
        enabled_variants
        if enabled_variants is not None
        else (
            "original_crop",
            "upscaled_bicubic",
            "gray_clahe",
            "bilateral_clahe",
            "adaptive_threshold",
        )
    )

    upscaled = resize_plate_crop(crop, min_width_px=settings.min_plate_width_px)
    gray_upscaled = to_grayscale(upscaled)
    bilateral = apply_bilateral_filter(
        upscaled,
        d=settings.bilateral_d,
        sigma_color=settings.bilateral_sigma_color,
        sigma_space=settings.bilateral_sigma_space,
    )
    bilateral_gray = to_grayscale(bilateral)

    builders: dict[str, np.ndarray | None] = {
        "original_crop": crop.copy(),
        "upscaled_bicubic": upscaled,
        "gray_clahe": apply_clahe(
            gray_upscaled,
            clip_limit=settings.clahe_clip_limit,
            tile_grid_size=settings.clahe_tile_grid_size,
        ),
        "bilateral_clahe": apply_clahe(
            bilateral_gray,
            clip_limit=settings.clahe_clip_limit,
            tile_grid_size=settings.clahe_tile_grid_size,
        ),
        "gaussian_clahe": apply_clahe(
            apply_gaussian_blur(gray_upscaled, (3, 3)),
            clip_limit=settings.clahe_clip_limit,
            tile_grid_size=settings.clahe_tile_grid_size,
        ),
    }

    if settings.enable_adaptive_threshold_candidate:
        builders["adaptive_threshold"] = apply_adaptive_threshold(bilateral_gray)

    variants: list[CropVariant] = []
    seen_names: set[str] = set()

    # Always include original_crop first so aggressive enhancement is never unchecked.
    if "original_crop" not in requested:
        requested.insert(0, "original_crop")

    for name in requested:
        if name in seen_names:
            continue
        candidate = builders.get(name)
        if candidate is not None:
            variants.append(CropVariant(name=name, image=candidate))
            seen_names.add(name)

    if settings.enable_perspective_correction:
        rectified = correct_plate_perspective(upscaled)
        if rectified is not None:
            variants.append(CropVariant(name="deskewed", image=rectified))

    if settings.debug_save_intermediates and debug_output_dir is not None:
        debug_output_dir.mkdir(parents=True, exist_ok=True)
        safe_prefix = sanitize_display_filename(debug_prefix)
        for variant in variants:
            out_file = debug_output_dir / f"{safe_prefix}_{variant.name}.png"
            cv2.imwrite(str(out_file), variant.image)
        _logger.debug("Saved %d debug variants to %s", len(variants), debug_output_dir)

    return variants
