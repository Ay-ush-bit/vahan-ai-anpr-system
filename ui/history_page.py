"""Detection History search, filtering, non-destructive review, and CSV export page."""

from __future__ import annotations

from datetime import datetime, time, timezone

import pandas as pd
import streamlit as st

from src.database import DatabaseError
from src.services import RecognitionService
from src.validation import ReviewStatus, ValidationStatus


def render_history_page(service: RecognitionService) -> None:
    """Render searchable, filterable SQLite detection history and CSV export."""
    st.title("Detection History")

    with st.expander("Search & Filter Criteria", expanded=True):
        f1, f2, f3 = st.columns(3)
        plate_query = f1.text_input("Search Registration Number", placeholder="e.g. DL12AB1234")
        start_date_val = f2.date_input("From Date", value=None)
        end_date_val = f3.date_input("To Date", value=None)

        f4, f5, f6 = st.columns(3)
        min_det_conf = f4.slider("Min Detection Confidence", 0.0, 1.0, 0.0, 0.05)
        min_ocr_conf = f5.slider("Min OCR Confidence", 0.0, 1.0, 0.0, 0.05)
        sort_order = f6.selectbox("Sort by Timestamp", ["Newest First", "Oldest First"])

        f7, f8 = st.columns(2)
        val_options = [v.value for v in ValidationStatus]
        selected_val = f7.multiselect("Validation Status", options=val_options, default=[])
        rev_options = [r.value for r in ReviewStatus]
        selected_rev = f8.multiselect("Review Status", options=rev_options, default=[])

    start_dt = (
        datetime.combine(start_date_val, time.min, tzinfo=timezone.utc)
        if start_date_val
        else None
    )
    end_dt = (
        datetime.combine(end_date_val, time.max, tzinfo=timezone.utc)
        if end_date_val
        else None
    )

    try:
        records = service.search_history(
            plate_query=plate_query,
            start_date=start_dt,
            end_date=end_dt,
            min_det_confidence=min_det_conf,
            min_ocr_confidence=min_ocr_conf,
            validation_statuses=selected_val or None,
            review_statuses=selected_rev or None,
            sort_desc=(sort_order == "Newest First"),
            limit=250,
        )
    except DatabaseError:
        st.error("Unable to load detection history due to a local database error.")
        return

    st.write(f"Showing **{len(records)}** detection record(s).")

    if not records:
        st.info("No matching detection records found.")
        return

    df = pd.DataFrame(
        [
            {
                "Record ID": f"DET-{row.id:04d}",
                "Recognized Text": row.recognized_text or "—",
                "Raw OCR Text": row.raw_ocr_text or "—",
                "Manual Correction": row.corrected_text_manual or "—",
                "Det Conf": round(row.detection_confidence, 4),
                "OCR Conf": round(row.ocr_confidence, 4),
                "Validation": row.validation_status,
                "Review Status": row.review_status,
                "Source Type": row.source_type,
                "Source File": row.source_filename,
                "Timestamp (UTC)": row.timestamp.strftime("%Y-%m-%d %H:%M:%S")
                if row.timestamp
                else "",
            }
            for row in records
        ]
    )
    st.dataframe(df, use_container_width=True, hide_index=True)

    csv_payload = service.export_history_csv(records)
    st.download_button(
        label="Export Filtered Results (CSV)",
        data=csv_payload,
        file_name="vahanai_detection_history.csv",
        mime="text/csv",
    )

    st.divider()
    st.subheader("Manual Review Update")
    option_map = {
        f"DET-{row.id:04d} | {row.recognized_text or row.raw_ocr_text or 'UNREADABLE'} ({row.review_status})": row
        for row in records
    }
    selected_label = st.selectbox("Select Detection Record", options=list(option_map.keys()))
    chosen_row = option_map[selected_label]

    col_a, col_b = st.columns(2)
    rev_idx = rev_options.index(chosen_row.review_status) if chosen_row.review_status in rev_options else 0
    new_status = col_a.selectbox("New Review Status", options=rev_options, index=rev_idx)
    new_manual_text = col_b.text_input(
        "Manual Correction (preserves original raw OCR)",
        value=chosen_row.corrected_text_manual or chosen_row.recognized_text or "",
    )

    if st.button("Apply Review Update"):
        updated = service.update_review_status(
            detection_uuid=chosen_row.detection_uuid,
            review_status=new_status,
            manual_correction=new_manual_text,
        )
        if updated is not None:
            st.success(f"Updated DET-{updated.id:04d} to `{updated.review_status}`.")
        else:
            st.error("Failed to update selected detection record.")
