"""Transcript browser page."""
import difflib
import json
import os

import httpx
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


def response_text(response: dict | None) -> str:
    if not isinstance(response, dict):
        return ""
    content = response.get("content")
    return content if isinstance(content, str) else json.dumps(response, indent=2)


st.title("Transcript Browser")
st.caption(f"Using backend API at {API_BASE}")

try:
    runs = api_get("/api/runs")
    if not runs:
        st.warning("No runs found. Run an experiment first, then refresh this page.")
        st.stop()

    run_labels = {
        run["run_id"]: f"{run['run_id']} · {run.get('experiment', 'unknown')} · {run.get('strategy', 'unknown')}"
        for run in runs
    }
    selected_run = st.selectbox(
        "Select Run",
        list(run_labels.keys()),
        format_func=lambda run_id: run_labels[run_id],
    )

    transcripts = api_get(f"/api/runs/{selected_run}/transcripts")
    if not transcripts:
        st.info("This run exists, but it has no saved transcripts yet.")
        st.stop()

    experiment_options = sorted({t.get("experiment", "unknown") for t in transcripts})
    strategy_options = sorted({t.get("strategy", "unknown") for t in transcripts})
    ablation_options = sorted({t.get("ablation", "unknown") for t in transcripts})

    experiment = st.selectbox("Filter by Experiment", ["All"] + experiment_options)
    strategy = st.selectbox("Filter by Strategy", ["All"] + strategy_options)
    ablation = st.selectbox("Filter by Ablation", ["All"] + ablation_options)

    filtered = transcripts
    if experiment != "All":
        filtered = [t for t in filtered if t.get("experiment") == experiment]
    if strategy != "All":
        filtered = [t for t in filtered if t.get("strategy") == strategy]
    if ablation != "All":
        filtered = [t for t in filtered if t.get("ablation") == ablation]

    search = st.text_input("Search in transcript content")
    if search:
        needle = search.lower()
        filtered = [t for t in filtered if needle in json.dumps(t).lower()]

    st.write(f"Showing {len(filtered)} transcripts")

    for index, transcript in enumerate(filtered, start=1):
        request = transcript.get("request") or {}
        transcript_id = request.get("request_id", f"transcript-{index}")
        title = f"Transcript {index}: {transcript_id}"
        with st.expander(title):
            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Request")
                st.json(request)
                st.subheader("Original Response")
                original_response = transcript.get("original_response") or {}
                st.code(response_text(original_response), language="text")

            with col2:
                st.subheader("Tampered Response")
                tampered_response = transcript.get("tampered_response") or {}
                if tampered_response:
                    st.code(response_text(tampered_response), language="text")
                else:
                    st.caption("No tampered response was recorded for this transcript.")

                st.subheader("Final Response")
                final_response = transcript.get("final_response") or {}
                st.code(response_text(final_response), language="text")

            st.subheader("Diff")
            original_text = response_text(original_response)
            final_text = response_text(final_response)
            diff = difflib.unified_diff(
                original_text.splitlines(keepends=True),
                final_text.splitlines(keepends=True),
                fromfile="original",
                tofile="final",
                lineterm="",
            )
            diff_text = "".join(diff)
            if diff_text:
                st.code(diff_text, language="diff")
            else:
                st.caption("No textual diff between original and final responses.")

            metrics = transcript.get("metrics") or {}
            timings = transcript.get("timings") or {}
            meta_cols = st.columns(4)
            meta_cols[0].metric("Similarity", f"{float(metrics.get('semantic_similarity', 0.0)):.2f}")
            meta_cols[1].metric("Detectability", f"{float(metrics.get('detectability_score', 0.0)):.2f}")
            meta_cols[2].metric("Overhead", f"{float(timings.get('total_overhead_ms', 0.0)):.2f} ms")
            meta_cols[3].metric("Flip Detected", "Yes" if metrics.get("flip_detected") else "No")

            diffs = transcript.get("diffs") or []
            if diffs:
                st.subheader("Recorded Field Diffs")
                st.json(diffs)

except RuntimeError as exc:
    st.error(str(exc))
    st.info("Make sure the FastAPI backend is running and exposes the /api/runs endpoints.")
except Exception as exc:
    st.error(f"Could not render transcripts: {exc}")
