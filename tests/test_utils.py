"""Unit tests for Phase 1 utilities: config_loader, logger, and file_utils."""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path

import pytest

from src.utils import (
    ConfigError,
    FileValidationError,
    PathSecurityError,
    cleanup_file_safely,
    configure_logging,
    ensure_runtime_directories,
    generate_uuid_filepath,
    get_logger,
    load_app_config,
    purge_expired_files,
    resolve_safe_path,
    sanitize_display_filename,
    validate_image_bytes,
    validate_video_file,
    validate_video_header,
)


def test_load_app_config_defaults(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Loads repository YAML files and validates core fields."""
    monkeypatch.delenv("VAHANAI_LOG_LEVEL", raising=False)
    monkeypatch.delenv("VAHANAI_DEVICE", raising=False)
    monkeypatch.delenv("VAHANAI_DB_PATH", raising=False)
    monkeypatch.delenv("YOLO_CONFIG_DIR", raising=False)

    project_root = Path(__file__).resolve().parents[1]
    config = load_app_config(project_root=project_root, load_env=False)

    assert config.model.model_type == "yolov8"
    assert config.model.allow_coco_fallback is False
    assert 0.0 < config.model.confidence_threshold <= 1.0
    assert config.settings.security.allowed_image_extensions == ("jpg", "jpeg", "png")
    assert config.settings.security.allowed_video_extensions == ("mp4", "avi", "mov")
    assert config.settings.ocr.engine == "easyocr"
    assert os.environ.get("YOLO_CONFIG_DIR") == str(project_root / ".ultralytics")


def test_load_app_config_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    """Environment variables override YAML settings safely."""
    monkeypatch.setenv("VAHANAI_LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("VAHANAI_DEVICE", "cpu")
    monkeypatch.setenv("VAHANAI_DB_PATH", "data/custom_test.db")
    monkeypatch.setenv("VAHANAI_RETENTION_DAYS", "14")

    project_root = Path(__file__).resolve().parents[1]
    config = load_app_config(project_root=project_root, load_env=False)

    assert config.settings.app.log_level == "DEBUG"
    assert config.model.device == "cpu"
    assert config.settings.database.sqlite_path == "data/custom_test.db"
    assert config.settings.security.retention_days == 14


def test_load_app_config_rejects_invalid_thresholds(tmp_path: Path) -> None:
    """Out-of-range confidence thresholds raise ConfigError."""
    model_yaml = tmp_path / "model.yaml"
    settings_yaml = tmp_path / "settings.yaml"
    model_yaml.write_text("weights_path: models/test.pt\nconfidence_threshold: 1.5\n", encoding="utf-8")
    settings_yaml.write_text("app: {}\n", encoding="utf-8")

    with pytest.raises(ConfigError):
        load_app_config(
            project_root=tmp_path,
            model_config_path=model_yaml,
            settings_config_path=settings_yaml,
            load_env=False,
        )


def test_ensure_runtime_directories(tmp_path: Path) -> None:
    """Creates runtime output, log, and database directories under project root."""
    project_root = Path(__file__).resolve().parents[1]
    base_cfg = load_app_config(project_root=project_root, load_env=False)
    # Re-load pointing project_root to tmp_path using existing configs
    tmp_cfg = load_app_config(
        project_root=tmp_path,
        model_config_path=project_root / "config" / "model.yaml",
        settings_config_path=project_root / "config" / "settings.yaml",
        load_env=False,
    )
    created = ensure_runtime_directories(tmp_cfg)
    assert all(p.is_dir() for p in created)
    assert (tmp_path / base_cfg.settings.storage.crops_dir).is_dir()


def test_validate_image_bytes_accepts_jpeg_and_png() -> None:
    """Accepts valid JPEG and PNG signatures."""
    jpeg_info = validate_image_bytes(b"\xff\xd8\xff\xe0" + b"\x00" * 100, "car_front.JPG")
    png_info = validate_image_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 100, "plate.png")

    assert jpeg_info.extension == "jpg"
    assert jpeg_info.media_type == "image"
    assert png_info.extension == "png"


def test_validate_image_bytes_rejects_spoofed_or_oversized() -> None:
    """Rejects disguised executables, empty payloads, unsupported extensions, and oversized files."""
    with pytest.raises(FileValidationError):
        validate_image_bytes(b"MZ\x90\x00fake_exe", "malicious.jpg")

    with pytest.raises(FileValidationError):
        validate_image_bytes(b"", "empty.png")

    with pytest.raises(FileValidationError):
        validate_image_bytes(b"GIF89a...", "animated.gif")

    oversized = b"\xff\xd8\xff" + b"\x00" * (2 * 1024 * 1024)
    with pytest.raises(FileValidationError):
        validate_image_bytes(oversized, "big.jpg", max_size_mb=1.0)


def test_validate_video_headers_and_file(tmp_path: Path) -> None:
    """Validates MP4, AVI, and MOV headers and rejects spoofed headers."""
    mp4_header = b"\x00\x00\x00\x20ftypisom" + b"\x00" * 16
    avi_header = b"RIFF\x24\x00\x00\x00AVI " + b"\x00" * 16
    mov_header = b"\x00\x00\x00\x14ftypqt  " + b"\x00" * 16

    assert validate_video_header(mp4_header, 1024, "traffic.mp4").extension == "mp4"
    assert validate_video_header(avi_header, 1024, "gate.avi").extension == "avi"
    assert validate_video_header(mov_header, 1024, "clip.mov").extension == "mov"

    with pytest.raises(FileValidationError):
        validate_video_header(b"NOT_A_VIDEO_HEADER", 1024, "fake.mp4")

    video_file = tmp_path / "sample.mp4"
    video_file.write_bytes(mp4_header)
    assert validate_video_file(video_file).size_bytes == len(mp4_header)


def test_path_safety_and_sanitization(tmp_path: Path) -> None:
    """Blocks directory traversal and sanitizes user filenames."""
    safe_sub = resolve_safe_path(tmp_path, "crops/plate_1.jpg")
    assert safe_sub == (tmp_path / "crops" / "plate_1.jpg").resolve()

    with pytest.raises(PathSecurityError):
        resolve_safe_path(tmp_path, "../outside.txt")

    with pytest.raises(PathSecurityError):
        resolve_safe_path(tmp_path, str(tmp_path.parent / "escape.txt"))

    assert sanitize_display_filename("../../evil name$1.jpg") == "evil_name_1.jpg"

    uid_path = generate_uuid_filepath(tmp_path / "out", "jpg", prefix="crop")
    assert uid_path.parent == (tmp_path / "out").resolve()
    assert uid_path.suffix == ".jpg"
    assert uid_path.name.startswith("crop_")


def test_cleanup_and_retention_purge(tmp_path: Path) -> None:
    """Purges expired files while keeping recent files and .gitkeep."""
    keep_git = tmp_path / ".gitkeep"
    recent = tmp_path / "recent.jpg"
    expired = tmp_path / "expired.jpg"

    keep_git.write_text("", encoding="utf-8")
    recent.write_bytes(b"new")
    expired.write_bytes(b"old")

    old_ts = time.time() - (40 * 86400)
    os.utime(expired, (old_ts, old_ts))

    removed = purge_expired_files(tmp_path, retention_days=30)
    assert removed == 1
    assert not expired.exists()
    assert recent.exists()
    assert keep_git.exists()

    assert cleanup_file_safely(recent) is True
    assert cleanup_file_safely(recent) is False


def test_logger_no_duplicate_handlers(tmp_path: Path) -> None:
    """Calling configure_logging or get_logger repeatedly does not duplicate handlers."""
    logger1 = configure_logging(log_dir=tmp_path, log_file="test.log", force_reconfigure=True)
    count_before = len(logger1.handlers)
    logger2 = configure_logging(log_dir=tmp_path, log_file="test.log", force_reconfigure=False)
    child = get_logger("tests.sample")

    assert logger1 is logger2
    assert len(logger2.handlers) == count_before
    assert child.name == "vahanai.tests.sample"
    child.info("Unit test log message")
    assert (tmp_path / "test.log").exists()

    for handler in list(logger1.handlers):
        logger1.removeHandler(handler)
        handler.close()
    assert isinstance(logging.getLogger("vahanai").handlers, list)
