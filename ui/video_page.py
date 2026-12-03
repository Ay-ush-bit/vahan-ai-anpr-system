"""Video Recognition page (Phase 4 preview shell until video module ships)."""

from __future__ import annotations

import streamlit as st

from src.services import RecognitionService


def render_video_page(service: RecognitionService) -> None:
    """Display video processing configuration and Phase 4 readiness notice."""
    st.title("Video Number Plate Recognition")

    video_cfg = service.config.settings.video
    sec_cfg = service.config.settings.security

    st.info(
        "**Phase 4 Feature Notice:** Multi-frame video recognition, ByteTrack tracking, "
        "multi-frame OCR consensus voting, and annotated video generation will be enabled "
        "in **Phase 4**."
    )
    st.markdown(
        f"""
        **Configured Video Parameters (`config/settings.yaml`):**
        - Supported Formats: `{', '.join(ext.upper() for ext in sec_cfg.allowed_video_extensions)}`
        - Max Upload Size: `{sec_cfg.max_video_size_mb:.0f} MB`
        - Frame Sampling Interval: Every `{st.session_state.get('frame_stride', video_cfg.frame_stride)}` frame(s)
        - Tracker Backend: `{video_cfg.tracker_type}` (`{video_cfg.tracker_config}`)
        - Duplicate DB Suppression Window: `{video_cfg.duplicate_window_seconds}s`
        """
    )
