"""Case study narrative page."""
import difflib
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


def diff_text(before: str, after: str) -> str:
    return "".join(
        difflib.unified_diff(
            before.splitlines(keepends=True),
            after.splitlines(keepends=True),
            fromfile="original",
            tofile="final",
            lineterm="",
        )
    )


st.title("Case Study Explorer")
st.caption(f"Using backend API at {API_BASE}")

try:
    runs = api_get("/api/runs")
    if not runs:
        st.warning("No runs found. Run an experiment first, then refresh this page.")
        st.stop()

    scenario_map = {
        run["run_id"]: f"{run.get('experiment', 'unknown')} · {run.get('strategy', 'unknown')} · {run['run_id']}"
        for run in runs
    }
    selected_run = st.selectbox(
        "Select Scenario",
        list(scenario_map.keys()),
        format_func=lambda run_id: scenario_map[run_id],
    )

    run_summary = next(run for run in runs if run["run_id"] == selected_run)
    transcripts = api_get(f"/api/runs/{selected_run}/transcripts")
    if not transcripts:
        st.info("This run exists, but it has no saved transcripts yet.")
        st.stop()

    request_ids = [
        transcript.get("request", {}).get("request_id", f"transcript-{index + 1}")
        for index, transcript in enumerate(transcripts)
    ]
    selected_request_id = st.selectbox("Select Transcript", request_ids)
    transcript = transcripts[request_ids.index(selected_request_id)]

    request = transcript.get("request") or {}
    original_response = (transcript.get("original_response") or {}).get("content", "")
    tampered_response = (transcript.get("tampered_response") or {}).get("content", "")
    final_response = (transcript.get("final_response") or {}).get("content", "")
    metrics = transcript.get("metrics") or {}
    timings = transcript.get("timings") or {}

    st.header(scenario_map[selected_run])
    st.markdown(
        f"**User:** `{request.get('user_id', 'unknown')}`  \\n"
        f"**Model:** `{request.get('model', 'unknown')}`  \\n"
        f"**Ablation:** `{transcript.get('ablation', 'unknown')}`"
    )

    cols = st.columns(4)
    cols[0].metric("Semantic Similarity", f"{float(metrics.get('semantic_similarity', 0.0)):.2f}")
    cols[1].metric("Detectability", f"{float(metrics.get('detectability_score', 0.0)):.2f}")
    cols[2].metric("Flip Detected", "Yes" if metrics.get("flip_detected") else "No")
    cols[3].metric("Overhead", f"{float(timings.get('total_overhead_ms', 0.0)):.2f} ms")

    st.subheader("Prompt")
    st.json(request)

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Original Response**")
        st.code(original_response or "No original response recorded.", language="text")
    with col2:
        st.markdown("**Final Response**")
        st.code(final_response or "No final response recorded.", language="text")

    if tampered_response:
        st.subheader("Intermediate Tampered Response")
        st.code(tampered_response, language="text")

    st.subheader("Diff")
    rendered_diff = diff_text(original_response, final_response)
    if rendered_diff:
        st.code(rendered_diff, language="diff")
    else:
        st.caption("No textual diff between original and final responses.")

    diffs = transcript.get("diffs") or []
    if diffs:
        st.subheader("Recorded Field Diffs")
        st.json(diffs)

    events = transcript.get("events") or []
    if events:
        st.subheader("Pipeline Events")
        for event in events:
            with st.expander(f"{event.get('stage', 'unknown')} · {event.get('duration_ms', 0.0):.2f} ms"):
                st.json(event)

    aggregate_metrics = run_summary.get("aggregate_metrics") or {}
    if aggregate_metrics:
        st.subheader("Run-Level Aggregate Metrics")
        st.json(aggregate_metrics)

except RuntimeError as exc:
    st.error(str(exc))
    st.info("This page now derives case studies from saved runs and transcripts because there is no dedicated /case-studies API route.")
except Exception as exc:
    st.error(f"Could not render case study data: {exc}")
