"""External YAML and environment configuration loader with validation."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv


class ConfigError(ValueError):
    """Raised when required configuration files or parameters are invalid."""


@dataclass(frozen=True)
class ModelConfig:
    """YOLO detection model configuration loaded from config/model.yaml."""

    model_type: str
    model_name: str
    model_version: str
    weights_path: str
    fallback_weights_path: str | None
    allow_coco_fallback: bool
    confidence_threshold: float
    iou_threshold: float
    imgsz: int
    max_detections: int
    device: str


@dataclass(frozen=True)
class AppSection:
    """General application metadata and logging configuration."""

    name: str
    environment: str
    log_level: str
    log_dir: str
    log_file: str
    log_max_bytes: int
    log_backup_count: int


@dataclass(frozen=True)
class SecuritySettings:
    """Upload validation, dimension caps, and retention settings."""

    allowed_image_extensions: tuple[str, ...]
    allowed_video_extensions: tuple[str, ...]
    max_image_size_mb: float
    max_video_size_mb: float
    max_image_width: int
    max_image_height: int
    retention_days: int
    delete_uploaded_temp_files: bool


@dataclass(frozen=True)
class ProcessingSettings:
    """Image cropping and OpenCV preprocessing stage parameters."""

    crop_padding_ratio: float
    min_plate_width_px: int
    clahe_clip_limit: float
    clahe_tile_grid_size: tuple[int, int]
    bilateral_d: int
    bilateral_sigma_color: float
    bilateral_sigma_space: float
    enable_perspective_correction: bool
    enable_adaptive_threshold_candidate: bool
    debug_save_intermediates: bool


@dataclass(frozen=True)
class OCRSettings:
    """OCR engine and postprocessing configuration."""

    engine: str
    languages: tuple[str, ...]
    allowlist: str
    min_confidence: float
    enable_position_aware_correction: bool
    candidate_variants: tuple[str, ...]


@dataclass(frozen=True)
class ValidationSettings:
    """Indian registration format validation and review threshold settings."""

    strict_state_code_check: bool
    enable_bh_series: bool
    enable_diplomatic: bool
    enable_defence_candidate: bool
    low_confidence_review_threshold: float


@dataclass(frozen=True)
class VideoSettings:
    """Video frame sampling, tracking, and output codec configuration."""

    frame_stride: int
    tracker_type: str
    tracker_config: str
    duplicate_window_seconds: int
    output_codec_preference: tuple[str, ...]


@dataclass(frozen=True)
class DatabaseSettings:
    """SQLite/SQLAlchemy database settings."""

    sqlite_path: str
    echo_sql: bool


@dataclass(frozen=True)
class StorageSettings:
    """Output and temporary staging directories."""

    annotated_dir: str
    crops_dir: str
    processed_videos_dir: str
    debug_dir: str
    temp_dir: str


@dataclass(frozen=True)
class SettingsConfig:
    """Root application settings loaded from config/settings.yaml."""

    app: AppSection
    security: SecuritySettings
    processing: ProcessingSettings
    ocr: OCRSettings
    validation: ValidationSettings
    video: VideoSettings
    database: DatabaseSettings
    storage: StorageSettings


@dataclass(frozen=True)
class AppConfig:
    """Top-level validated application configuration."""

    project_root: Path
    model: ModelConfig
    settings: SettingsConfig
    extra: dict[str, Any] = field(default_factory=dict)


def _read_yaml_dict(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ConfigError(f"Configuration file not found: {path}")
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle)
    except yaml.YAMLError as exc:
        raise ConfigError(f"Malformed YAML in {path}: {exc}") from exc

    if not isinstance(data, dict):
        raise ConfigError(f"Expected YAML mapping at root of {path}")
    return data


def _require_range(name: str, value: float, low: float, high: float) -> float:
    if not (low <= value <= high):
        raise ConfigError(f"Config '{name}' must be between {low} and {high}, got {value}")
    return float(value)


def _require_positive(name: str, value: float | int) -> float | int:
    if value <= 0:
        raise ConfigError(f"Config '{name}' must be > 0, got {value}")
    return value


def _require_section(data: dict[str, Any], section: str) -> dict[str, Any]:
    value = data.get(section)
    if not isinstance(value, dict):
        raise ConfigError(f"Missing or invalid configuration section '{section}'")
    return value


def _parse_model_config(raw: dict[str, Any]) -> ModelConfig:
    conf = _require_range(
        "model.confidence_threshold", float(raw.get("confidence_threshold", 0.35)), 0.01, 1.0
    )
    iou = _require_range("model.iou_threshold", float(raw.get("iou_threshold", 0.45)), 0.01, 1.0)
    imgsz = int(_require_positive("model.imgsz", int(raw.get("imgsz", 640))))
    max_det = int(_require_positive("model.max_detections", int(raw.get("max_detections", 10))))
    device = os.getenv("VAHANAI_DEVICE", str(raw.get("device", "auto"))).strip() or "auto"

    weights_path = str(raw.get("weights_path", "")).strip()
    if not weights_path:
        raise ConfigError("Config 'model.weights_path' cannot be empty")

    fallback_raw = raw.get("fallback_weights_path")
    fallback_path = str(fallback_raw).strip() if fallback_raw else None

    return ModelConfig(
        model_type=str(raw.get("model_type", "yolov8")).strip(),
        model_name=str(raw.get("model_name", "vahanai_plate_detector")).strip(),
        model_version=str(raw.get("model_version", "0.1.0")).strip(),
        weights_path=weights_path,
        fallback_weights_path=fallback_path,
        allow_coco_fallback=bool(raw.get("allow_coco_fallback", False)),
        confidence_threshold=conf,
        iou_threshold=iou,
        imgsz=imgsz,
        max_detections=max_det,
        device=device,
    )


def _parse_settings_config(raw: dict[str, Any]) -> SettingsConfig:
    app_raw = _require_section(raw, "app")
    sec_raw = _require_section(raw, "security")
    proc_raw = _require_section(raw, "processing")
    ocr_raw = _require_section(raw, "ocr")
    val_raw = _require_section(raw, "validation")
    vid_raw = _require_section(raw, "video")
    db_raw = _require_section(raw, "database")
    stg_raw = _require_section(raw, "storage")

    log_level = os.getenv("VAHANAI_LOG_LEVEL", str(app_raw.get("log_level", "INFO"))).upper()
    environment = os.getenv("VAHANAI_ENV", str(app_raw.get("environment", "development")))
    db_path = os.getenv("VAHANAI_DB_PATH", str(db_raw.get("sqlite_path", "data/vahanai.db")))
    retention_days = int(
        os.getenv("VAHANAI_RETENTION_DAYS", str(sec_raw.get("retention_days", 30)))
    )
    _require_positive("security.retention_days", retention_days)

    tile_grid = proc_raw.get("clahe_tile_grid_size", [8, 8])
    if not isinstance(tile_grid, list) or len(tile_grid) != 2:
        raise ConfigError("Config 'processing.clahe_tile_grid_size' must be a 2-element list")

    allowlist = str(ocr_raw.get("allowlist", "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")).strip()
    if not allowlist:
        raise ConfigError("Config 'ocr.allowlist' cannot be empty")

    return SettingsConfig(
        app=AppSection(
            name=str(app_raw.get("name", "VahanAI")),
            environment=environment,
            log_level=log_level,
            log_dir=str(app_raw.get("log_dir", "logs")),
            log_file=str(app_raw.get("log_file", "vahanai.log")),
            log_max_bytes=int(_require_positive("app.log_max_bytes", int(app_raw.get("log_max_bytes", 5242880)))),
            log_backup_count=int(_require_positive("app.log_backup_count", int(app_raw.get("log_backup_count", 3)))),
        ),
        security=SecuritySettings(
            allowed_image_extensions=tuple(
                ext.lower().lstrip(".") for ext in sec_raw.get("allowed_image_extensions", ["jpg", "jpeg", "png"])
            ),
            allowed_video_extensions=tuple(
                ext.lower().lstrip(".") for ext in sec_raw.get("allowed_video_extensions", ["mp4", "avi", "mov"])
            ),
            max_image_size_mb=float(_require_positive("security.max_image_size_mb", float(sec_raw.get("max_image_size_mb", 10)))),
            max_video_size_mb=float(_require_positive("security.max_video_size_mb", float(sec_raw.get("max_video_size_mb", 100)))),
            max_image_width=int(_require_positive("security.max_image_width", int(sec_raw.get("max_image_width", 4096)))),
            max_image_height=int(_require_positive("security.max_image_height", int(sec_raw.get("max_image_height", 4096)))),
            retention_days=retention_days,
            delete_uploaded_temp_files=bool(sec_raw.get("delete_uploaded_temp_files", True)),
        ),
        processing=ProcessingSettings(
            crop_padding_ratio=_require_range(
                "processing.crop_padding_ratio", float(proc_raw.get("crop_padding_ratio", 0.08)), 0.0, 0.5
            ),
            min_plate_width_px=int(_require_positive("processing.min_plate_width_px", int(proc_raw.get("min_plate_width_px", 160)))),
            clahe_clip_limit=float(_require_positive("processing.clahe_clip_limit", float(proc_raw.get("clahe_clip_limit", 2.0)))),
            clahe_tile_grid_size=(int(tile_grid[0]), int(tile_grid[1])),
            bilateral_d=int(_require_positive("processing.bilateral_d", int(proc_raw.get("bilateral_d", 9)))),
            bilateral_sigma_color=float(_require_positive("processing.bilateral_sigma_color", float(proc_raw.get("bilateral_sigma_color", 75)))),
            bilateral_sigma_space=float(_require_positive("processing.bilateral_sigma_space", float(proc_raw.get("bilateral_sigma_space", 75)))),
            enable_perspective_correction=bool(proc_raw.get("enable_perspective_correction", True)),
            enable_adaptive_threshold_candidate=bool(proc_raw.get("enable_adaptive_threshold_candidate", True)),
            debug_save_intermediates=bool(proc_raw.get("debug_save_intermediates", False)),
        ),
        ocr=OCRSettings(
            engine=str(ocr_raw.get("engine", "easyocr")).strip().lower(),
            languages=tuple(str(lang) for lang in ocr_raw.get("languages", ["en"])),
            allowlist=allowlist,
            min_confidence=_require_range("ocr.min_confidence", float(ocr_raw.get("min_confidence", 0.45)), 0.0, 1.0),
            enable_position_aware_correction=bool(ocr_raw.get("enable_position_aware_correction", True)),
            candidate_variants=tuple(str(v) for v in ocr_raw.get("candidate_variants", ["original_crop"])),
        ),
        validation=ValidationSettings(
            strict_state_code_check=bool(val_raw.get("strict_state_code_check", True)),
            enable_bh_series=bool(val_raw.get("enable_bh_series", True)),
            enable_diplomatic=bool(val_raw.get("enable_diplomatic", True)),
            enable_defence_candidate=bool(val_raw.get("enable_defence_candidate", True)),
            low_confidence_review_threshold=_require_range(
                "validation.low_confidence_review_threshold",
                float(val_raw.get("low_confidence_review_threshold", 0.60)),
                0.0,
                1.0,
            ),
        ),
        video=VideoSettings(
            frame_stride=int(_require_positive("video.frame_stride", int(vid_raw.get("frame_stride", 3)))),
            tracker_type=str(vid_raw.get("tracker_type", "bytetrack")).strip().lower(),
            tracker_config=str(vid_raw.get("tracker_config", "bytetrack.yaml")).strip(),
            duplicate_window_seconds=int(_require_positive("video.duplicate_window_seconds", int(vid_raw.get("duplicate_window_seconds", 30)))),
            output_codec_preference=tuple(str(c) for c in vid_raw.get("output_codec_preference", ["avc1", "mp4v"])),
        ),
        database=DatabaseSettings(
            sqlite_path=db_path,
            echo_sql=bool(db_raw.get("echo_sql", False)),
        ),
        storage=StorageSettings(
            annotated_dir=str(stg_raw.get("annotated_dir", "outputs/annotated")),
            crops_dir=str(stg_raw.get("crops_dir", "outputs/crops")),
            processed_videos_dir=str(stg_raw.get("processed_videos_dir", "outputs/processed_videos")),
            debug_dir=str(stg_raw.get("debug_dir", "outputs/debug")),
            temp_dir=str(stg_raw.get("temp_dir", "outputs/temp")),
        ),
    )


def load_app_config(
    project_root: str | Path | None = None,
    model_config_path: str | Path | None = None,
    settings_config_path: str | Path | None = None,
    load_env: bool = True,
) -> AppConfig:
    """Load .env, config/model.yaml, and config/settings.yaml into validated dataclasses."""
    root = Path(project_root).resolve() if project_root else Path(__file__).resolve().parents[2]

    if load_env:
        env_file = root / ".env"
        if env_file.exists():
            load_dotenv(dotenv_path=env_file, override=False)

    os.environ.setdefault("YOLO_CONFIG_DIR", str(root / ".ultralytics"))

    model_rel = model_config_path or os.getenv("VAHANAI_MODEL_CONFIG", "config/model.yaml")
    settings_rel = settings_config_path or os.getenv("VAHANAI_SETTINGS_CONFIG", "config/settings.yaml")

    model_path = Path(model_rel) if Path(model_rel).is_absolute() else root / model_rel
    settings_path = Path(settings_rel) if Path(settings_rel).is_absolute() else root / settings_rel

    raw_model = _read_yaml_dict(model_path)
    raw_settings = _read_yaml_dict(settings_path)

    return AppConfig(
        project_root=root,
        model=_parse_model_config(raw_model),
        settings=_parse_settings_config(raw_settings),
    )


def ensure_runtime_directories(config: AppConfig) -> list[Path]:
    """Create local storage, database parent, and log directories if they do not exist."""
    root = config.project_root
    storage = config.settings.storage
    targets = [
        root / config.settings.app.log_dir,
        (root / config.settings.database.sqlite_path).parent,
        root / storage.annotated_dir,
        root / storage.crops_dir,
        root / storage.processed_videos_dir,
        root / storage.debug_dir,
        root / storage.temp_dir,
    ]
    created: list[Path] = []
    for target in targets:
        target.mkdir(parents=True, exist_ok=True)
        created.append(target)
    return created
