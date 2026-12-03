"""Streamlit resource caching and session-state helpers (no business logic)."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.services import RecognitionService
from src.utils import configure_logging, load_app_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]


@st.cache_resource(show_spinner="Initializing VahanAI engine...")
def get_recognition_service() -> RecognitionService:
    """Load configuration, logging, SQLite DB, detector, and OCR once per server lifecycle."""
    config = load_app_config(project_root=PROJECT_ROOT)
    configure_logging(
        log_dir=PROJECT_ROOT / config.settings.app.log_dir,
        log_file=config.settings.app.log_file,
        level=config.settings.app.log_level,
        max_bytes=config.settings.app.log_max_bytes,
        backup_count=config.settings.app.log_backup_count,
    )
    return RecognitionService.from_config(config)


def init_session_defaults(service: RecognitionService) -> None:
    """Seed Streamlit session state defaults from loaded YAML configuration."""
    cfg = service.config
    if "det_conf_threshold" not in st.session_state:
        st.session_state["det_conf_threshold"] = cfg.model.confidence_threshold
    if "ocr_conf_threshold" not in st.session_state:
        st.session_state["ocr_conf_threshold"] = cfg.settings.ocr.min_confidence
    if "frame_stride" not in st.session_state:
        st.session_state["frame_stride"] = cfg.settings.video.frame_stride
    if "duplicate_window_seconds" not in st.session_state:
        st.session_state["duplicate_window_seconds"] = 0
