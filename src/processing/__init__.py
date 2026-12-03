"""Image and video processing modules for VahanAI."""

from src.processing.image_processor import (
    CropVariant,
    ImageProcessingError,
    LoadedImageResult,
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
from src.processing.video_processor import (
    VideoMetadata,
    VideoProcessingError,
    VideoRenderSummary,
    inspect_video_metadata,
    open_video_writer_with_fallback,
    process_video_file,
)

__all__ = [
    "CropVariant",
    "ImageProcessingError",
    "LoadedImageResult",
    "VideoMetadata",
    "VideoProcessingError",
    "VideoRenderSummary",
    "apply_adaptive_threshold",
    "apply_bilateral_filter",
    "apply_clahe",
    "apply_gaussian_blur",
    "correct_plate_perspective",
    "crop_plate",
    "generate_preprocessing_variants",
    "inspect_video_metadata",
    "load_image_from_bytes",
    "load_image_from_path",
    "open_video_writer_with_fallback",
    "process_video_file",
    "resize_plate_crop",
    "to_grayscale",
]
