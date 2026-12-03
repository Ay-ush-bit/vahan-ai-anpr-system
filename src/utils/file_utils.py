"""Security-focused file validation, path containment, and retention cleanup utilities."""

from __future__ import annotations

import re
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

_JPEG_MAGIC = b"\xff\xd8\xff"
_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"
_QT_MOV_ATOMS = {b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip", b"pnot"}
_SAFE_FILENAME_CHARS = re.compile(r"[^A-Za-z0-9._-]+")


class FileValidationError(ValueError):
    """Raised when an uploaded media file fails type, magic-byte, or size checks."""


class PathSecurityError(ValueError):
    """Raised when a path attempts directory traversal outside its permitted base directory."""


@dataclass(frozen=True)
class ValidatedMediaInfo:
    """Metadata returned after passing media validation checks."""

    sanitized_name: str
    extension: str
    size_bytes: int
    media_type: str


def sanitize_display_filename(filename: str, max_length: int = 120) -> str:
    """Strip directory parts and unsafe characters from a user-supplied filename."""
    base = Path(filename.replace("\\", "/")).name.strip()
    cleaned = _SAFE_FILENAME_CHARS.sub("_", base).strip("._")
    if not cleaned:
        cleaned = "uploaded_media"
    if len(cleaned) > max_length:
        stem = Path(cleaned).stem[: max(1, max_length - 10)]
        suffix = Path(cleaned).suffix[:10]
        cleaned = f"{stem}{suffix}"
    return cleaned


def resolve_safe_path(base_dir: str | Path, target: str | Path) -> Path:
    """Resolve `target` inside `base_dir` and reject directory traversal attempts."""
    resolved_base = Path(base_dir).resolve()
    candidate_input = Path(target)
    if candidate_input.is_absolute():
        resolved_target = candidate_input.resolve()
    else:
        resolved_target = (resolved_base / candidate_input).resolve()

    if not resolved_target.is_relative_to(resolved_base):
        raise PathSecurityError(
            f"Blocked path traversal attempt outside '{resolved_base.name}'"
        )
    return resolved_target


def generate_uuid_filepath(
    base_dir: str | Path,
    extension: str,
    prefix: str = "",
) -> Path:
    """Generate a randomized UUID4 file path safely constrained within `base_dir`."""
    clean_ext = extension.lower().lstrip(".")
    if not clean_ext.isalnum():
        raise FileValidationError(f"Invalid file extension: '{extension}'")

    safe_prefix = sanitize_display_filename(prefix) if prefix else ""
    stem = f"{safe_prefix}_{uuid.uuid4().hex}" if safe_prefix else uuid.uuid4().hex
    target_dir = Path(base_dir).resolve()
    target_dir.mkdir(parents=True, exist_ok=True)
    return resolve_safe_path(target_dir, f"{stem}.{clean_ext}")


def _extract_extension(filename: str) -> str:
    ext = Path(filename.replace("\\", "/")).suffix.lower().lstrip(".")
    if not ext:
        raise FileValidationError("File must have a valid extension.")
    return ext


def _check_size_bounds(size_bytes: int, max_size_mb: float) -> None:
    if size_bytes <= 0:
        raise FileValidationError("Uploaded file is empty.")
    max_bytes = int(max_size_mb * 1024 * 1024)
    if size_bytes > max_bytes:
        raise FileValidationError(
            f"File exceeds maximum allowed size of {max_size_mb:.1f} MB."
        )


def validate_image_bytes(
    data: bytes,
    filename: str,
    max_size_mb: float = 10.0,
    allowed_extensions: Sequence[str] = ("jpg", "jpeg", "png"),
) -> ValidatedMediaInfo:
    """Validate an uploaded image payload via extension, size limit, and magic bytes."""
    ext = _extract_extension(filename)
    allowed = {e.lower().lstrip(".") for e in allowed_extensions}
    if ext not in allowed:
        raise FileValidationError(
            f"Unsupported image extension '.{ext}'. Allowed: {sorted(allowed)}"
        )

    _check_size_bounds(len(data), max_size_mb)

    if ext in {"jpg", "jpeg"}:
        if not data.startswith(_JPEG_MAGIC):
            raise FileValidationError("File content does not match JPEG signature.")
    elif ext == "png":
        if not data.startswith(_PNG_MAGIC):
            raise FileValidationError("File content does not match PNG signature.")

    return ValidatedMediaInfo(
        sanitized_name=sanitize_display_filename(filename),
        extension=ext,
        size_bytes=len(data),
        media_type="image",
    )


def validate_video_header(
    header_bytes: bytes,
    total_size_bytes: int,
    filename: str,
    max_size_mb: float = 100.0,
    allowed_extensions: Sequence[str] = ("mp4", "avi", "mov"),
) -> ValidatedMediaInfo:
    """Validate a video upload using extension, total size, and container magic bytes."""
    ext = _extract_extension(filename)
    allowed = {e.lower().lstrip(".") for e in allowed_extensions}
    if ext not in allowed:
        raise FileValidationError(
            f"Unsupported video extension '.{ext}'. Allowed: {sorted(allowed)}"
        )

    _check_size_bounds(total_size_bytes, max_size_mb)

    if len(header_bytes) < 12:
        raise FileValidationError("Video file header is too small to verify format.")

    if ext == "avi":
        if not (header_bytes[:4] == b"RIFF" and header_bytes[8:12] == b"AVI "):
            raise FileValidationError("File content does not match AVI RIFF signature.")
    elif ext == "mp4":
        if header_bytes[4:8] != b"ftyp":
            raise FileValidationError("File content does not match MP4 container signature.")
    elif ext == "mov":
        if header_bytes[4:8] not in _QT_MOV_ATOMS:
            raise FileValidationError("File content does not match MOV QuickTime signature.")

    return ValidatedMediaInfo(
        sanitized_name=sanitize_display_filename(filename),
        extension=ext,
        size_bytes=total_size_bytes,
        media_type="video",
    )


def validate_video_file(
    file_path: str | Path,
    max_size_mb: float = 100.0,
    allowed_extensions: Sequence[str] = ("mp4", "avi", "mov"),
) -> ValidatedMediaInfo:
    """Validate an existing video file on disk via size and header magic bytes."""
    path = Path(file_path)
    if not path.is_file():
        raise FileValidationError("Video file does not exist.")
    total_size = path.stat().st_size
    with path.open("rb") as handle:
        header = handle.read(32)
    return validate_video_header(
        header_bytes=header,
        total_size_bytes=total_size,
        filename=path.name,
        max_size_mb=max_size_mb,
        allowed_extensions=allowed_extensions,
    )


def cleanup_file_safely(file_path: str | Path | None) -> bool:
    """Remove a temporary file if it exists, returning True if deleted."""
    if file_path is None:
        return False
    path = Path(file_path)
    try:
        if path.is_file():
            path.unlink()
            return True
    except OSError:
        return False
    return False


def purge_expired_files(
    directory: str | Path,
    retention_days: int,
    ignore_names: set[str] | None = None,
) -> int:
    """Delete files inside `directory` older than `retention_days` days."""
    if retention_days <= 0:
        raise ValueError("retention_days must be greater than 0")

    target_dir = Path(directory)
    if not target_dir.is_dir():
        return 0

    ignored = ignore_names or {".gitkeep"}
    cutoff_timestamp = time.time() - (retention_days * 86400)
    deleted_count = 0

    for item in target_dir.iterdir():
        if item.is_file() and item.name not in ignored:
            try:
                if item.stat().st_mtime < cutoff_timestamp:
                    item.unlink()
                    deleted_count += 1
            except OSError:
                continue

    return deleted_count
