"""Home Dashboard view displaying real SQLite ANPR KPIs and Plotly analytics."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src.database import DatabaseError
from src.detection import ModelStatus
from src.services import RecognitionService


def render_home_dashboard(service: RecognitionService) -> None:
    """Render real-time KPIs, model status banner, Plotly charts, and recent activity."""
    st.title("VahanAI — Indian Vehicle ANPR Dashboard")
    st.caption(
        "Real-time detection, OCR extraction, and Indian CMVR structural validation metrics "
        "sourced directly from local SQLite records."
    )

    model_info = service.get_model_status()
    if model_info.status == ModelStatus.READY:
        weights_label = model_info.weights_path.name if model_info.weights_path else "configured"
        st.success(
            f"Plate Detector Ready — `{model_info.model_name}` (`{weights_label}`) "
            f"on `{model_info.device}`"
        )
    else:
        st.warning(
            f"Plate Detector Status: **{model_info.status.value}** — {model_info.message}"
        )

    try:
        metrics = service.get_dashboard_metrics(recent_limit=10)
    except DatabaseError:
        st.error("Unable to query local detection metrics right now.")
        return

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Processed Images", metrics.total_processed_images)
    col2.metric("Detected Plates", metrics.total_detected_plates)
    col3.metric("Unique Plates", metrics.unique_recognized_numbers)
    col4.metric("Successful OCR", metrics.successful_ocr_readings)
    col5.metric("Low-Confidence", metrics.low_confidence_detections)

    st.divider()

    chart_left, chart_right = st.columns(2)

    with chart_left:
        st.subheader("Validation Status Breakdown")
        if metrics.validation_breakdown:
            df_val = pd.DataFrame(
                [
                    {"Validation Status": status, "Count": count}
                    for status, count in metrics.validation_breakdown.items()
                ]
            )
            fig_val = px.bar(
                df_val,
                x="Validation Status",
                y="Count",
                color="Validation Status",
                text_auto=True,
            )
            fig_val.update_layout(showlegend=False, margin=dict(t=20, b=20, l=10, r=10))
            st.plotly_chart(fig_val, use_container_width=True)
        else:
            st.info("No detections recorded yet. Run an image recognition check to populate analytics.")

    with chart_right:
        st.subheader("Daily Detection Volume")
        if metrics.daily_counts:
            df_daily = pd.DataFrame(metrics.daily_counts, columns=["Date", "Detections"])
            fig_daily = px.line(
                df_daily,
                x="Date",
                y="Detections",
                markers=True,
            )
            fig_daily.update_layout(margin=dict(t=20, b=20, l=10, r=10))
            st.plotly_chart(fig_daily, use_container_width=True)
        else:
            st.info("No historical detection activity recorded yet.")

    st.subheader("Recent Detections")
    if metrics.recent_detections:
        recent_rows = [
            {
                "Record ID": f"DET-{row.id:04d}",
                "Recognized Plate": row.recognized_text or "—",
                "Raw OCR": row.raw_ocr_text or "—",
                "Det Conf": round(row.detection_confidence, 3),
                "OCR Conf": round(row.ocr_confidence, 3),
                "Validation": row.validation_status,
                "Review Status": row.review_status,
                "Source": row.source_filename,
                "Timestamp (UTC)": row.timestamp.strftime("%Y-%m-%d %H:%M:%S")
                if row.timestamp
                else "",
            }
            for row in metrics.recent_detections
        ]
        st.dataframe(pd.DataFrame(recent_rows), use_container_width=True, hide_index=True)
    else:
        st.info("Recent activity will appear here after your first detection.")
