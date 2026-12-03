"""Image Recognition page for single-image upload, inference, and manual review."""

from __future__ import annotations

import streamlit as st

from src.database import DatabaseError
from src.detection import ModelStatus
from src.services import ImageRecognitionResponse, RecognitionService
from src.utils import PathSecurityError, resolve_safe_path
from src.validation import ReviewStatus


def _render_result_details(
    service: RecognitionService,
    response: ImageRecognitionResponse,
) -> None:
    root = service.config.project_root

    if response.status == "validation_error":
        st.error(f"Upload validation failed: {response.message}")
        return
    if response.status == "model_unavailable":
        st.warning(response.message)
        return
    if response.status == "error":
        st.error(response.message)
        return
    if response.status == "no_plates_detected":
        st.info(
            f"{response.message} (Processing time: {response.processing_time_ms:.1f} ms)"
        )
        return

    st.success(
        f"Completed in {response.processing_time_ms:.1f} ms — "
        f"{len(response.plates)} plate(s) processed."
    )

    if response.annotated_image_path:
        try:
            annotated_abs = resolve_safe_path(root, response.annotated_image_path)
            if annotated_abs.is_file():
                st.subheader("Annotated Detection Output")
                st.image(str(annotated_abs), use_container_width=True)
        except PathSecurityError:
            st.warning("Annotated image path could not be displayed safely.")

    for idx, plate in enumerate(response.plates):
        st.markdown(f"### Plate #{idx + 1} (`{plate.detection_id}`)")
        crop_col, info_col = st.columns([1, 2])

        with crop_col:
            if plate.crop_image_path:
                try:
                    crop_abs = resolve_safe_path(root, plate.crop_image_path)
                    if crop_abs.is_file():
                        st.image(str(crop_abs), caption="Cropped Plate Region", use_container_width=True)
                except PathSecurityError:
                    st.caption("Crop preview unavailable.")

        with info_col:
            m1, m2, m3 = st.columns(3)
            m1.metric("Recognized Plate", plate.registration_number or "UNREADABLE")
            m2.metric("Detection Confidence", f"{plate.detection_confidence:.2%}")
            m3.metric("OCR Confidence", f"{plate.ocr_confidence:.2%}")

            st.write(
                f"**Raw OCR Text:** `{plate.raw_ocr_text or '(empty)'}`  |  "
                f"**Validation Status:** `{plate.validation_status}`  |  "
                f"**Review Status:** `{plate.review_status}`"
            )
            st.write(
                f"**Best Preprocessing Variant:** `{plate.ocr_variant_used}`  |  "
                f"**Heuristic Quality Indicator:** `{plate.heuristic_quality_score:.3f}`"
            )
            st.caption(plate.heuristic_formula_note)

            if plate.corrections_applied:
                st.caption(f"Position-aware OCR adjustments: {', '.join(plate.corrections_applied)}")
            if plate.is_duplicate:
                st.info("Duplicate plate within suppression window — existing record reused.")
            if plate.is_low_confidence:
                st.warning(f"Flagged for review: {plate.validation_notes}")

            with st.expander("Update Manual Review Status (Non-Destructive)"):
                review_options = [status.value for status in ReviewStatus]
                default_idx = (
                    review_options.index(plate.review_status)
                    if plate.review_status in review_options
                    else 0
                )
                chosen_status = st.selectbox(
                    "Review Decision",
                    options=review_options,
                    index=default_idx,
                    key=f"rev_status_{plate.detection_uuid}_{idx}",
                )
                manual_text = st.text_input(
                    "Manual Registration Correction (optional, preserves raw OCR)",
                    value=plate.registration_number,
                    key=f"rev_text_{plate.detection_uuid}_{idx}",
                )
                if st.button("Save Review Decision", key=f"rev_btn_{plate.detection_uuid}_{idx}"):
                    try:
                        updated = service.update_review_status(
                            detection_uuid=plate.detection_uuid,
                            review_status=chosen_status,
                            manual_correction=manual_text,
                        )
                        if updated is not None:
                            st.success(f"Saved review status `{updated.review_status}`.")
                        else:
                            st.error("Detection record could not be updated.")
                    except DatabaseError:
                        st.error("Could not persist manual review decision due to a database error.")


def render_image_page(service: RecognitionService) -> None:
    """Render the Image Recognition upload, preview, inference, and review view."""
    st.title("Image Number Plate Recognition")

    model_info = service.get_model_status()
    if model_info.status != ModelStatus.READY:
        st.warning(
            f"Plate detector is not ready (`{model_info.status.value}`). "
            f"{model_info.message}"
        )

    sec = service.config.settings.security
    uploaded = st.file_uploader(
        f"Upload Vehicle Image ({', '.join(sec.allowed_image_extensions).upper()}, "
        f"max {sec.max_image_size_mb:.0f} MB)",
        type=list(sec.allowed_image_extensions),
    )

    if uploaded is None:
        st.info("Upload a JPG, JPEG, or PNG vehicle image to inspect plate detection and OCR.")
        return

    payload = uploaded.getvalue()
    preview_col, action_col = st.columns([2, 1])
    with preview_col:
        st.subheader("Original Image Preview")
        st.image(payload, caption=uploaded.name, use_container_width=True)
    with action_col:
        st.subheader("Active Inference Settings")
        det_thresh = float(st.session_state.get("det_conf_threshold", service.config.model.confidence_threshold))
        ocr_thresh = float(st.session_state.get("ocr_conf_threshold", service.config.settings.ocr.min_confidence))
        dup_window = int(st.session_state.get("duplicate_window_seconds", 0))
        st.write(f"- Detection Threshold: `{det_thresh:.2f}`")
        st.write(f"- OCR Threshold: `{ocr_thresh:.2f}`")
        st.write(f"- Duplicate Window: `{dup_window}s`")
        run_clicked = st.button("Run Plate Recognition", type="primary", use_container_width=True)

    if run_clicked:
        with st.spinner("Running YOLO plate detection and EasyOCR..."):
            response = service.process_image_bytes(
                data=payload,
                filename=uploaded.name,
                conf_threshold=det_thresh,
                ocr_threshold=ocr_thresh,
                duplicate_window_seconds=dup_window,
            )
            st.session_state["last_image_response"] = response

    last_resp = st.session_state.get("last_image_response")
    if isinstance(last_resp, ImageRecognitionResponse):
        st.divider()
        _render_result_details(service, last_resp)
