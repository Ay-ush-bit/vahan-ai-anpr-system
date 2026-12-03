"""Video Recognition page for MP4/AVI/MOV upload, tracking consensus, and export."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.detection import ModelStatus
from src.services import RecognitionService, VideoRecognitionResponse
from src.utils import PathSecurityError, resolve_safe_path


def _render_video_results(
    service: RecognitionService,
    response: VideoRecognitionResponse,
) -> None:
    root = service.config.project_root

    if response.status == "validation_error":
        st.error(f"Video validation failed: {response.message}")
        return
    if response.status == "model_unavailable":
        st.warning(response.message)
        return
    if response.status == "error":
        st.error(response.message)
        return

    st.success(response.message)

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Processing Time", f"{response.processing_time_ms:.0f} ms")
    s2.metric("Sampled / Total Frames", f"{response.sampled_frames} / {response.total_frames}")
    s3.metric("Throughput (FPS)", f"{response.processing_fps:.2f}")
    s4.metric("Output Codec", response.codec_used or "N/A")

    if response.annotated_video_path:
        try:
            vid_abs = resolve_safe_path(root, response.annotated_video_path)
            if vid_abs.is_file():
                video_bytes = vid_abs.read_bytes()
                st.subheader("Annotated Video Output")
                st.video(video_bytes)
                if response.codec_used == "mp4v":
                    st.caption(
                        "Note: Video was encoded with OpenCV `mp4v` fallback. "
                        "If your browser cannot play `mp4v` inline, use the download button below."
                    )
                st.download_button(
                    label="Download Annotated Video",
                    data=video_bytes,
                    file_name=f"annotated_{response.source_filename.rsplit('.', 1)[0]}.mp4",
                    mime="video/mp4",
                )
        except PathSecurityError:
            st.warning("Annotated video path could not be displayed safely.")

    st.divider()
    st.subheader("Recognized Tracked Plates")
    if not response.detections:
        st.info("No license plates were detected across the sampled video frames.")
        return

    summary_rows = [
        {
            "Record ID": item.detection_id,
            "Transient Track": item.track_id,
            "Registration Number": item.registration_number or "UNREADABLE",
            "Best Raw OCR": item.raw_ocr_text or "—",
            "Det Conf": round(item.detection_confidence, 4),
            "OCR Conf": round(item.ocr_confidence, 4),
            "Validation": item.validation_status,
            "First Seen (s)": item.first_seen_sec,
            "Last Seen (s)": item.last_seen_sec,
            "Observations": item.frame_observations,
            "Duplicate Suppressed": item.is_duplicate,
        }
        for item in response.detections
    ]
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

    for idx, item in enumerate(response.detections):
        with st.expander(
            f"Track #{item.track_id} — {item.registration_number or 'UNREADABLE'} "
            f"({item.first_seen_sec:.1f}s – {item.last_seen_sec:.1f}s)"
        ):
            c_left, c_right = st.columns([1, 2])
            with c_left:
                if item.crop_image_path:
                    try:
                        crop_abs = resolve_safe_path(root, item.crop_image_path)
                        if crop_abs.is_file():
                            st.image(str(crop_abs), caption="Representative Crop", use_container_width=True)
                    except PathSecurityError:
                        st.caption("Crop unavailable.")
            with c_right:
                st.write(
                    f"**Detection ID:** `{item.detection_id}` | "
                    f"**Detection Conf:** `{item.detection_confidence:.2%}` | "
                    f"**OCR Conf:** `{item.ocr_confidence:.2%}`"
                )
                st.write(
                    f"**Validation:** `{item.validation_status}` | "
                    f"**Review Status:** `{item.review_status}` | "
                    f"**Heuristic Score:** `{item.heuristic_quality_score:.3f}`"
                )
                st.caption(item.heuristic_formula_note)
                if item.is_duplicate:
                    st.info("Observation suppressed in DB because plate was seen within the duplicate window.")


def render_video_page(service: RecognitionService) -> None:
    """Render the interactive Video Recognition upload, processing, and results view."""
    st.title("Video Number Plate Recognition")

    model_info = service.get_model_status()
    if model_info.status != ModelStatus.READY:
        st.warning(
            f"Plate detector is not ready (`{model_info.status.value}`). "
            f"{model_info.message}"
        )

    sec_cfg = service.config.settings.security
    vid_cfg = service.config.settings.video

    uploaded = st.file_uploader(
        f"Upload Vehicle Video ({', '.join(ext.upper() for ext in sec_cfg.allowed_video_extensions)}, "
        f"max {sec_cfg.max_video_size_mb:.0f} MB)",
        type=list(sec_cfg.allowed_video_extensions),
    )

    frame_stride = int(st.session_state.get("frame_stride", vid_cfg.frame_stride))
    det_thresh = float(st.session_state.get("det_conf_threshold", service.config.model.confidence_threshold))
    ocr_thresh = float(st.session_state.get("ocr_conf_threshold", service.config.settings.ocr.min_confidence))
    dup_window = int(
        st.session_state.get("duplicate_window_seconds")
        or vid_cfg.duplicate_window_seconds
    )

    st.caption(
        f"Settings — Frame Stride: every `{frame_stride}` frame(s) | "
        f"Tracker: `{vid_cfg.tracker_type}` (with IoU fallback) | "
        f"Duplicate Window: `{dup_window}s` | "
        f"Det Threshold: `{det_thresh:.2f}` | OCR Threshold: `{ocr_thresh:.2f}`"
    )

    if uploaded is None:
        st.info("Upload an authorized MP4, AVI, or MOV clip to run tracking and plate consensus.")
        return

    if st.button("Process Video", type="primary"):
        payload = uploaded.getvalue()
        progress_bar = st.progress(0.0, text="Starting video recognition...")

        def _on_progress(ratio: float, cur: int, total: int) -> None:
            progress_bar.progress(
                ratio,
                text=f"Processing frame {cur}/{total} ({ratio * 100:.0f}%)...",
            )

        response = service.process_video_bytes(
            data=payload,
            filename=uploaded.name,
            frame_stride=frame_stride,
            conf_threshold=det_thresh,
            ocr_threshold=ocr_thresh,
            duplicate_window_seconds=dup_window,
            progress_callback=_on_progress,
        )
        progress_bar.empty()
        st.session_state["last_video_response"] = response

    last_vid_resp = st.session_state.get("last_video_response")
    if isinstance(last_vid_resp, VideoRecognitionResponse):
        st.divider()
        _render_video_results(service, last_vid_resp)
