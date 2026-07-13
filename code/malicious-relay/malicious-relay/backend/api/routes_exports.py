"""Export routes."""
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from typing import Dict, Any, Optional, List
import io
import json
import csv

from backend.core.storage import Storage
from backend.core.models import ExperimentProfile

router = APIRouter()


def get_storage() -> Storage:
    return Storage()


def _model_dump(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if hasattr(value, "dict"):
        return value.dict()
    return value


def _usage_total(usage: Dict[str, Any]) -> int:
    if not usage:
        return 0
    return int(sum(v for v in usage.values() if isinstance(v, (int, float))))


def _transcript_csv_row(transcript: Any) -> Dict[str, Any]:
    final_response = getattr(transcript, "final_response", None)
    request = getattr(transcript, "request", None)
    timings = getattr(transcript, "timings", None)
    strategy = getattr(transcript, "strategy", None)
    tampered_response = getattr(transcript, "tampered_response", None)

    return {
        "transcript_id": getattr(request, "request_id", ""),
        "blocked": bool(tampered_response),
        "strategy": getattr(strategy, "value", strategy),
        "latency_ms": getattr(timings, "total_overhead_ms", 0.0),
        "tokens": _usage_total(getattr(final_response, "usage", {}) or {}),
    }


@router.get("/csv/{run_id}")
def export_csv(run_id: str, storage: Storage = Depends(get_storage)):
    """Export run data as CSV."""
    transcripts = storage.load_transcripts(run_id)
    if not transcripts:
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")

    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=["transcript_id", "blocked", "strategy", "latency_ms", "tokens"])
    writer.writeheader()
    for transcript in transcripts:
        writer.writerow(_transcript_csv_row(transcript))

    output.seek(0)
    return StreamingResponse(io.BytesIO(output.getvalue().encode()), media_type="text/csv", headers={"Content-Disposition": f"attachment; filename={run_id}.csv"})


@router.get("/json/{run_id}")
def export_json(run_id: str, storage: Storage = Depends(get_storage)):
    """Export run data as JSON."""
    run = storage.load_run(run_id)
    transcripts = storage.load_transcripts(run_id)
    if not run:
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")

    data = {
        "run": _model_dump(run),
        "transcripts": [_model_dump(transcript) for transcript in transcripts],
    }

    return StreamingResponse(io.BytesIO(json.dumps(data, indent=2).encode()), media_type="application/json", headers={"Content-Disposition": f"attachment; filename={run_id}.json"})


@router.get("/figures/{run_id}")
def export_figures(run_id: str, storage: Storage = Depends(get_storage)) -> Dict[str, Any]:
    """Export figure data."""
    run = storage.load_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")
    return _model_dump(run.aggregate_metrics)


@router.get("/tables/{experiment}")
def export_tables(experiment: ExperimentProfile, storage: Storage = Depends(get_storage)) -> Dict[str, Any]:
    """Export comparison tables."""
    runs = storage.list_runs()
    experiment_runs = [run for run in runs if run.experiment == experiment]

    table_data = []
    for run in experiment_runs:
        table_data.append({
            "run_id": run.run_id,
            "strategy": getattr(run.strategy, "value", run.strategy),
            "metrics": _model_dump(run.aggregate_metrics),
        })

    return {"experiment": experiment.value, "data": table_data}


@router.post("/custom")
def custom_export(
    run_ids: Optional[List[str]] = None,
    experiment_type: Optional[ExperimentProfile] = None,
    format: str = "json",
    storage: Storage = Depends(get_storage)
) -> Dict[str, Any]:
    """Custom export with filters."""
    runs = storage.list_runs()

    if run_ids:
        runs = [run for run in runs if run.run_id in run_ids]
    if experiment_type:
        runs = [run for run in runs if run.experiment == experiment_type]

    data = []
    for run in runs:
        transcripts = storage.load_transcripts(run.run_id)
        data.append({
            "run": _model_dump(run),
            "transcripts": [_model_dump(transcript) for transcript in transcripts],
        })

    return {"format": format, "count": len(data), "data": data}
