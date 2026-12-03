"""Runtime settings, model selection, device status, and retention management page."""

from __future__ import annotations

import streamlit as st

from src.services import RecognitionService


def render_settings_page(service: RecognitionService) -> None:
    """Render runtime threshold controls, model status, retention purge, and compliance info."""
    st.title("System Settings")

    cfg = service.config
    model_info = service.get_model_status()

    st.subheader("1. Recognition & Video Thresholds (Session)")
    c1, c2 = st.columns(2)
    det_thresh = c1.slider(
        "Detection Confidence Threshold",
        min_value=0.05,
        max_value=0.95,
        value=float(st.session_state.get("det_conf_threshold", cfg.model.confidence_threshold)),
        step=0.05,
    )
    ocr_thresh = c2.slider(
        "OCR Confidence Threshold",
        min_value=0.05,
        max_value=0.95,
        value=float(st.session_state.get("ocr_conf_threshold", cfg.settings.ocr.min_confidence)),
        step=0.05,
    )

    c3, c4 = st.columns(2)
    frame_stride = c3.number_input(
        "Video Frame Sampling Interval (process every Nth frame)",
        min_value=1,
        max_value=30,
        value=int(st.session_state.get("frame_stride", cfg.settings.video.frame_stride)),
        step=1,
    )
    dup_window = c4.number_input(
        "Duplicate Plate Suppression Window (seconds, 0 = record every image)",
        min_value=0,
        max_value=3600,
        value=int(st.session_state.get("duplicate_window_seconds", 0)),
        step=5,
    )

    if st.button("Apply Session Thresholds", type="primary"):
        st.session_state["det_conf_threshold"] = float(det_thresh)
        st.session_state["ocr_conf_threshold"] = float(ocr_thresh)
        st.session_state["frame_stride"] = int(frame_stride)
        st.session_state["duplicate_window_seconds"] = int(dup_window)
        st.success("Session inference thresholds updated.")

    st.divider()
    st.subheader("2. Model & Execution Device")

    models_dir = cfg.project_root / "models"
    available_weights = (
        sorted(f"models/{p.name}" for p in models_dir.glob("*.pt"))
        if models_dir.is_dir()
        else []
    )
    current_weight_display = (
        model_info.weights_path.name if model_info.weights_path else "(none loaded)"
    )

    st.write(f"- **Current Status:** `{model_info.status.value}` — {model_info.message}")
    st.write(f"- **Active Weights:** `{current_weight_display}`")
    st.write(f"- **Execution Device:** `{model_info.device}` (configured: `{cfg.model.device}`)")
    st.write(f"- **COCO Fallback Blocked:** `{not cfg.model.allow_coco_fallback}`")

    m1, m2 = st.columns(2)
    selected_weight = m1.selectbox(
        "Available Plate Weight Files in models/",
        options=available_weights or [cfg.model.weights_path],
    )
    selected_device = m2.selectbox(
        "Target Processing Device",
        options=["auto", "cpu", "cuda:0"],
        index=["auto", "cpu", "cuda:0"].index(
            cfg.model.device if cfg.model.device in {"auto", "cpu", "cuda:0"} else "auto"
        ),
    )

    if st.button("Reload Plate Detector"):
        reloaded = service.reload_detector(
            weights_override=selected_weight,
            device=selected_device,
        )
        if reloaded.is_ready:
            st.success(f"Loaded `{reloaded.weights_path.name}` on `{reloaded.device}`.")
        else:
            st.warning(f"Reload status `{reloaded.status.value}`: {reloaded.message}")

    st.divider()
    st.subheader("3. Data Retention & Privacy Controls")
    retention_days = st.number_input(
        "Retention Period (Days)",
        min_value=1,
        max_value=3650,
        value=int(cfg.settings.security.retention_days),
        step=1,
    )
    if st.button("Run Retention Cleanup Now"):
        summary = service.run_retention_cleanup(retention_days=int(retention_days))
        st.success(
            f"Purged {summary['deleted_db_records']} expired DB record(s) and "
            f"{summary['deleted_files']} expired media file(s)."
        )

    st.info(
        "**Compliance & Privacy Notice:** Process only authorized images and videos. "
        "VahanAI performs structural Indian registration format validation only and does not "
        "perform owner identification or personal data lookups. It is not certified for "
        "law-enforcement or production security deployment without independent validation."
    )
