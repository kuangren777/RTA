"""Export page."""
import json
import os

import httpx
import streamlit as st

API_BASE = os.getenv("RELAY_DASHBOARD_API_BASE", "http://localhost:8000").rstrip("/")


def api_get(path: str):
    try:
        response = httpx.get(f"{API_BASE}{path}", timeout=20.0)
        response.raise_for_status()
        return response
    except httpx.HTTPStatusError as exc:
        raise RuntimeError(f"{path} returned HTTP {exc.response.status_code}.") from exc
    except httpx.RequestError as exc:
        raise RuntimeError(f"Could not reach backend at {API_BASE}: {exc}") from exc


def api_post(path: str, params: dict | None = None):
    try:
        response = httpx.post(f"{API_BASE}{path}", params=params, timeout=20.0)
        response.raise_for_status()
        return response
    except httpx.HTTPStatusError as exc:
        raise RuntimeError(f"{path} returned HTTP {exc.response.status_code}.") from exc
    except httpx.RequestError as exc:
        raise RuntimeError(f"Could not reach backend at {API_BASE}: {exc}") from exc


st.title("Data Exports")
st.caption(f"Using backend API at {API_BASE}")

try:
    runs_response = api_get("/api/runs")
    runs = runs_response.json()
    if not runs:
        st.warning("No runs available. Run an experiment first, then refresh this page.")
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

    export_type = st.selectbox(
        "Export Type",
        ["Run JSON", "Run CSV", "Figure Metrics", "Experiment Table", "Custom Export"],
    )

    if export_type == "Experiment Table":
        experiments = sorted({run.get("experiment", "unknown") for run in runs})
        selected_experiment = st.selectbox("Experiment", experiments)
    else:
        selected_experiment = None

    if export_type == "Custom Export":
        selected_runs = st.multiselect("Runs", list(run_labels.keys()), default=[selected_run])
        experiments = sorted({run.get("experiment", "unknown") for run in runs})
        custom_experiment = st.selectbox("Filter by Experiment", ["All"] + experiments)
    else:
        selected_runs = [selected_run]
        custom_experiment = "All"

    if st.button("Generate Export"):
        if export_type == "Run JSON":
            response = api_get(f"/api/exports/json/{selected_run}")
            preview = response.json()
            st.subheader("Preview")
            st.json(preview)
            st.download_button(
                "Download JSON",
                data=response.text,
                file_name=f"{selected_run}.json",
                mime="application/json",
            )

        elif export_type == "Run CSV":
            response = api_get(f"/api/exports/csv/{selected_run}")
            st.subheader("Preview")
            st.code(response.text, language="csv")
            st.download_button(
                "Download CSV",
                data=response.text,
                file_name=f"{selected_run}.csv",
                mime="text/csv",
            )

        elif export_type == "Figure Metrics":
            response = api_get(f"/api/exports/figures/{selected_run}")
            preview = response.json()
            st.subheader("Preview")
            st.json(preview)
            st.download_button(
                "Download Metrics JSON",
                data=json.dumps(preview, indent=2),
                file_name=f"{selected_run}_figures.json",
                mime="application/json",
            )

        elif export_type == "Experiment Table":
            response = api_get(f"/api/exports/tables/{selected_experiment}")
            preview = response.json()
            st.subheader("Preview")
            st.json(preview)
            st.download_button(
                "Download Table JSON",
                data=json.dumps(preview, indent=2),
                file_name=f"{selected_experiment}_table.json",
                mime="application/json",
            )

        else:
            params: list[tuple[str, str]] = [("format", "json")]
            for run_id in selected_runs:
                params.append(("run_ids", run_id))
            if custom_experiment != "All":
                params.append(("experiment_type", custom_experiment))
            response = api_post("/api/exports/custom", params=params)
            preview = response.json()
            st.subheader("Preview")
            st.json(preview)
            st.download_button(
                "Download Custom JSON",
                data=json.dumps(preview, indent=2),
                file_name="custom_export.json",
                mime="application/json",
            )

except RuntimeError as exc:
    st.error(str(exc))
    st.info("Make sure the FastAPI backend is running and exposes the /api/exports endpoints.")
except Exception as exc:
    st.error(f"Could not generate export: {exc}")
