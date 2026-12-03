"""OpenCV video validation, frame sampling, annotated video writing, and cleanup."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import cv2
import numpy as np

from src.detection.detector import PlateDetection, PlateDetector
from src.utils.file_utils import validate_video_file
from src.utils.logger import get_logger

_logger = get_logger(__name__)


class VideoProcessingError(ValueError):
    """Raised when a video stream cannot be opened, decoded, or written."""


@dataclass(frozen=True)
class VideoMetadata:
    """Validated video container metadata."""

    width: int
    height: int
    fps: float
    total_frames: int
    duration_sec: float
    extension: str


@dataclass(frozen=True)
class VideoRenderSummary:
    """Processing statistics returned after reading and annotating a video."""

    metadata: VideoMetadata
    output_path: Path
    codec_used: str
    frames_written: int
    sampled_frames: int
    processing_time_ms: float
    processing_fps: float


def inspect_video_metadata(
    video_path: str | Path,
    max_size_mb: float = 100.0,
    allowed_extensions: Sequence[str] = ("mp4", "avi", "mov"),
) -> VideoMetadata:
    """Validate container file and read resolution, FPS, and frame count safely."""
    path = Path(video_path)
    media_info = validate_video_file(
        file_path=path,
        max_size_mb=max_size_mb,
        allowed_extensions=allowed_extensions,
    )

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise VideoProcessingError("Unable to open video stream with OpenCV.")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        if width <= 0 or height <= 0:
            raise VideoProcessingError(
                f"Video reports invalid dimensions: {width}x{height}."
            )

        fps = raw_fps if 1.0 <= raw_fps <= 240.0 else 25.0
        duration_sec = (float(total_frames) / fps) if total_frames > 0 else 0.0

        return VideoMetadata(
            width=width,
            height=height,
            fps=round(fps, 3),
            total_frames=max(0, total_frames),
            duration_sec=round(duration_sec, 3),
            extension=media_info.extension,
        )
    finally:
        cap.release()


def open_video_writer_with_fallback(
    output_path: Path,
    fps: float,
    frame_size: tuple[int, int],
    codec_preference: Sequence[str] = ("avc1", "mp4v"),
) -> tuple[cv2.VideoWriter, str]:
    """Open an OpenCV VideoWriter trying preferred FourCC codecs in order."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    candidates = list(codec_preference)
    if "mp4v" not in candidates:
        candidates.append("mp4v")

    for codec in candidates:
        if len(codec) != 4:
            continue
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, frame_size)
        if writer.isOpened():
            _logger.info("Opened VideoWriter for '%s' using codec '%s'.", output_path.name, codec)
            return writer, codec
        writer.release()

    raise VideoProcessingError(
        f"Failed to initialize OpenCV VideoWriter for codecs {candidates}."
    )


def process_video_file(
    video_path: str | Path,
    output_video_path: str | Path,
    on_sampled_frame: Callable[
        [int, float, np.ndarray], tuple[list[PlateDetection], list[str]]
    ],
    frame_stride: int = 3,
    codec_preference: Sequence[str] = ("avc1", "mp4v"),
    max_size_mb: float = 100.0,
    allowed_extensions: Sequence[str] = ("mp4", "avi", "mov"),
    progress_callback: Callable[[float, int, int], None] | None = None,
) -> VideoRenderSummary:
    """Iterate frames with configurable stride, invoke callback, and write annotated video."""
    if frame_stride < 1:
        raise ValueError("frame_stride must be >= 1")

    in_path = Path(video_path)
    out_path = Path(output_video_path)
    metadata = inspect_video_metadata(
        video_path=in_path,
        max_size_mb=max_size_mb,
        allowed_extensions=allowed_extensions,
    )

    start = time.perf_counter()
    cap = cv2.VideoCapture(str(in_path))
    writer: cv2.VideoWriter | None = None

    frames_read = 0
    sampled_count = 0
    last_detections: list[PlateDetection] = []
    last_labels: list[str] = []
    stale_counter = 0
    max_stale_frames = frame_stride * 2
    codec_used = ""

    try:
        if not cap.isOpened():
            raise VideoProcessingError("Unable to open video file for decoding.")

        writer, codec_used = open_video_writer_with_fallback(
            output_path=out_path,
            fps=metadata.fps,
            frame_size=(metadata.width, metadata.height),
            codec_preference=codec_preference,
        )

        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            timestamp_sec = float(frames_read) / metadata.fps
            if frames_read % frame_stride == 0:
                detections, labels = on_sampled_frame(frames_read, timestamp_sec, frame)
                last_detections = detections
                last_labels = labels
                stale_counter = 0
                sampled_count += 1
            else:
                stale_counter += 1
                if stale_counter > max_stale_frames:
                    last_detections = []
                    last_labels = []

            if last_detections:
                annotated = PlateDetector.draw_detections(
                    frame, last_detections, labels=last_labels
                )
            else:
                annotated = frame

            writer.write(annotated)
            frames_read += 1

            if progress_callback is not None:
                total = max(frames_read, metadata.total_frames)
                ratio = min(1.0, float(frames_read) / float(total))
                progress_callback(ratio, frames_read, total)

        if frames_read == 0:
            raise VideoProcessingError("Video contains zero readable frames.")

    finally:
        cap.release()
        if writer is not None:
            writer.release()

    elapsed_ms = max(1.0, (time.perf_counter() - start) * 1000.0)
    processing_fps = float(frames_read) / (elapsed_ms / 1000.0)
    actual_duration = round(float(frames_read) / metadata.fps, 3)

    final_meta = VideoMetadata(
        width=metadata.width,
        height=metadata.height,
        fps=metadata.fps,
        total_frames=frames_read,
        duration_sec=actual_duration,
        extension=metadata.extension,
    )

    return VideoRenderSummary(
        metadata=final_meta,
        output_path=out_path,
        codec_used=codec_used,
        frames_written=frames_read,
        sampled_frames=sampled_count,
        processing_time_ms=round(elapsed_ms, 2),
        processing_fps=round(processing_fps, 2),
    )
