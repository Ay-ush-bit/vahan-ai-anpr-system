"""VahanAI Streamlit Web Dashboard entrypoint."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ui.dashboard import render_home_dashboard
from ui.history_page import render_history_page
from ui.image_page import render_image_page
from ui.resources import get_recognition_service, init_session_defaults
from ui.settings_page import render_settings_page
from ui.video_page import render_video_page


def main() -> None:
    """Configure Streamlit shell, load cached service once, and route active page."""
    st.set_page_config(
        page_title="VahanAI — Indian ANPR System",
        page_icon="🚗",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    service = get_recognition_service()
    init_session_defaults(service)

    st.sidebar.title("VahanAI ANPR")
    st.sidebar.caption("Indian Vehicle Plate Recognition")

    page = st.sidebar.radio(
        "Navigation",
        options=[
            "Home Dashboard",
            "Image Recognition",
            "Video Recognition",
            "Detection History",
            "Settings",
        ],
    )

    model_info = service.get_model_status()
    st.sidebar.divider()
    st.sidebar.write(f"**Model:** `{model_info.status.value}`")
    st.sidebar.write(f"**Device:** `{model_info.device}`")

    if page == "Home Dashboard":
        render_home_dashboard(service)
    elif page == "Image Recognition":
        render_image_page(service)
    elif page == "Video Recognition":
        render_video_page(service)
    elif page == "Detection History":
        render_history_page(service)
    elif page == "Settings":
        render_settings_page(service)


if __name__ == "__main__":
    main()
