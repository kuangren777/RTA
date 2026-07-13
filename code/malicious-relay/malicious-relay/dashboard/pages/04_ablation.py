"""Ablation comparison page."""
import os

import httpx
import pandas as pd
import plotly.express as px
import streamlit as st

API_BASE = os.getenv("RELAY_DASHBOARD_API_BASE", "http://localhost:8000").rstrip("/")


def api_get(path: str):
    try:
        response = httpx.get(f"{API_BASE}{path}", timeout=10.0)
        response.raise_for_status()
        return response.json()
    except httpx.HTTPStatusError as exc:
        raise RuntimeError(f"{path} returned HTTP {exc.response.status_code}.") from exc
    except httpx.RequestError as exc:
        raise RuntimeError(f"Could not reach backend at {API_BASE}: {exc}") from exc


st.title("Ablation Study Comparison")
st.caption(f"Using backend API at {API_BASE}")

try:
    rows = api_get("/api/runs/ablation")
    ablation_modes = api_get("/api/configs/ablations")

    if not rows:
        st.warning("No runs found. Run experiments with different ablation modes first.")
        st.stop()

    selected_modes = st.multiselect("Select Ablation Modes", ablation_modes, default=ablation_modes)
    filtered_rows = [row for row in rows if row.get("mode") in selected_modes]

    if not filtered_rows:
        st.info("No saved runs match the selected ablation modes.")
        st.stop()

    df = pd.DataFrame(filtered_rows).sort_values(by=["mode", "experiment", "strategy", "run_id"])

    st.subheader("Comparison Table")
    st.dataframe(df, use_container_width=True)

    st.subheader("Metrics Comparison")
    col1, col2, col3 = st.columns(3)

    with col1:
        fig = px.bar(df, x="mode", y="flip_success_rate", color="strategy", hover_data=["run_id", "experiment"])
        fig.update_layout(title="Flip Success Rate")
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.bar(df, x="mode", y="detectability_score", color="strategy", hover_data=["run_id", "experiment"])
        fig.update_layout(title="Detectability Score")
        st.plotly_chart(fig, use_container_width=True)

    with col3:
        fig = px.bar(df, x="mode", y="overhead_ms", color="strategy", hover_data=["run_id", "experiment"])
        fig.update_layout(title="Overhead (ms)")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Notes")
    st.info(
        "This page compares normalized ablation rows returned by /api/runs/ablation."
    )

except RuntimeError as exc:
    st.error(str(exc))
except Exception as exc:
    st.error(f"Could not render ablation data: {exc}")
