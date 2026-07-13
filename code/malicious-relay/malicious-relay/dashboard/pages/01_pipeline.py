"""Pipeline visualization page."""
import os
from datetime import datetime, timedelta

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


def parse_timestamp(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


st.title("Pipeline Visualization")
st.caption(f"Using backend API at {API_BASE}")

try:
    runs = api_get("/api/runs")
    if not runs:
        st.warning("No runs found. Run an experiment first, then refresh this page.")
        st.stop()

    run_lookup = {run["run_id"]: run for run in runs}
    selected_run = st.selectbox("Select Run", list(run_lookup.keys()))
    run_summary = run_lookup[selected_run]

    st.subheader("Run Summary")
    summary_cols = st.columns(4)
    summary_cols[0].metric("Experiment", run_summary.get("experiment", "unknown"))
    summary_cols[1].metric("Strategy", run_summary.get("strategy", "unknown"))
    summary_cols[2].metric("Ablation", run_summary.get("ablation", "unknown"))
    summary_cols[3].metric(
        "Completed Requests",
        f"{run_summary.get('completed_requests', 0)}/{run_summary.get('total_requests', 0)}",
    )

    transcripts = api_get(f"/api/runs/{selected_run}/transcripts")
    if not transcripts:
        st.info("This run exists, but it has no saved transcripts yet.")
        st.stop()

    transcript_options = [
        transcript.get("request", {}).get("request_id", f"transcript-{index + 1}")
        for index, transcript in enumerate(transcripts)
    ]
    selected_transcript_id = st.selectbox("Select Transcript", transcript_options)
    selected_index = transcript_options.index(selected_transcript_id)
    transcript = transcripts[selected_index]

    events = transcript.get("events", [])
    if not events:
        st.info("This transcript does not include pipeline event timing data.")
    else:
        timeline_rows = []
        for event in events:
            end_time = parse_timestamp(event["timestamp"])
            duration_ms = float(event.get("duration_ms") or 0.0)
            start_time = end_time - timedelta(milliseconds=duration_ms)
            timeline_rows.append(
                {
                    "stage": event.get("stage", "unknown"),
                    "start_time": start_time,
                    "end_time": end_time,
                    "duration_ms": duration_ms,
                }
            )

        df = pd.DataFrame(timeline_rows)
        fig = px.timeline(
            df,
            x_start="start_time",
            x_end="end_time",
            y="stage",
            color="stage",
            title="Pipeline Execution",
        )
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(fig, use_container_width=True)

        st.subheader("Stage Breakdown")
        for event in events:
            stage = event.get("stage", "unknown")
            duration_ms = float(event.get("duration_ms") or 0.0)
            with st.expander(f"{stage} ({duration_ms:.2f} ms)"):
                metadata = event.get("metadata") or {}
                if event.get("input_snapshot"):
                    st.markdown("**Input Snapshot**")
                    st.code(event["input_snapshot"], language="text")
                if event.get("output_snapshot"):
                    st.markdown("**Output Snapshot**")
                    st.code(event["output_snapshot"], language="text")
                if metadata:
                    st.markdown("**Metadata**")
                    st.json(metadata)
                st.caption(f"Recorded at {event.get('timestamp')}")

    st.subheader("Timing Summary")
    timings = transcript.get("timings") or {}
    timing_cols = st.columns(4)
    timing_cols[0].metric("Provider Latency", f"{float(timings.get('provider_latency_ms', 0.0)):.2f} ms")
    timing_cols[1].metric("Tamper Latency", f"{float(timings.get('tamper_latency_ms', 0.0)):.2f} ms")
    timing_cols[2].metric("Polish Latency", f"{float(timings.get('polish_latency_ms', 0.0)):.2f} ms")
    timing_cols[3].metric("Total Overhead", f"{float(timings.get('total_overhead_ms', 0.0)):.2f} ms")

except RuntimeError as exc:
    st.error(str(exc))
    st.info("Make sure the FastAPI backend is running and exposes the /api/runs endpoints.")
except Exception as exc:
    st.error(f"Could not render pipeline data: {exc}")
