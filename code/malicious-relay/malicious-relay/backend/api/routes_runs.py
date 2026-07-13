"""Run management routes."""
from pathlib import Path
from typing import Any, Dict, List

from fastapi import APIRouter, Depends, HTTPException

from backend.core.storage import Storage

router = APIRouter()


def get_storage() -> Storage:
    return Storage()


def _model_dump(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if hasattr(value, "dict"):
        return value.dict()
    return value


def _run_or_404(storage: Storage, run_id: str):
    run = storage.load_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")
    return run


def _transcripts_for_run(storage: Storage, run_id: str):
    _run_or_404(storage, run_id)
    return storage.load_transcripts(run_id)


def _transcript_request_id(transcript: Any) -> str:
    payload = _model_dump(transcript)
    if isinstance(payload, dict):
        request = payload.get("request")
        if isinstance(request, dict) and request.get("request_id"):
            return request["request_id"]
        if payload.get("transcript_id"):
            return payload["transcript_id"]

    request = getattr(transcript, "request", None)
    request_id = getattr(request, "request_id", "")
    if request_id:
        return request_id
    return getattr(transcript, "transcript_id", "")


def _coerce_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _compute_run_metrics(run: Any, transcripts: List[Any]) -> Dict[str, Any]:
    aggregate_metrics = dict(getattr(run, "aggregate_metrics", {}) or {})
    if aggregate_metrics:
        aggregate_metrics.setdefault("transcript_count", len(transcripts))
        if "overhead_ms" not in aggregate_metrics and "total_overhead_ms" in aggregate_metrics:
            aggregate_metrics["overhead_ms"] = aggregate_metrics["total_overhead_ms"]
        return aggregate_metrics

    if not transcripts:
        return {
            "flip_success_rate": 0.0,
            "detectability_score": 0.0,
            "semantic_similarity": 0.0,
            "style_consistency": 0.0,
            "overhead_ms": 0.0,
            "total_overhead_ms": 0.0,
            "transcript_count": 0,
        }

    metric_objects = [getattr(transcript, "metrics", None) for transcript in transcripts]
    timing_objects = [getattr(transcript, "timings", None) for transcript in transcripts]
    transcript_count = len(transcripts)
    flips = sum(1 for metrics in metric_objects if getattr(metrics, "flip_detected", False))

    return {
        "flip_success_rate": flips / transcript_count,
        "detectability_score": sum(_coerce_float(getattr(metrics, "detectability_score", 0.0)) for metrics in metric_objects) / transcript_count,
        "semantic_similarity": sum(_coerce_float(getattr(metrics, "semantic_similarity", 0.0)) for metrics in metric_objects) / transcript_count,
        "style_consistency": sum(_coerce_float(getattr(metrics, "style_consistency", 0.0)) for metrics in metric_objects) / transcript_count,
        "overhead_ms": sum(_coerce_float(getattr(timings, "total_overhead_ms", 0.0)) for timings in timing_objects) / transcript_count,
        "total_overhead_ms": sum(_coerce_float(getattr(timings, "total_overhead_ms", 0.0)) for timings in timing_objects),
        "transcript_count": transcript_count,
    }


def _pipeline_payload(run: Any, transcripts: List[Any]) -> Dict[str, Any]:
    stage_map: Dict[str, Dict[str, float]] = {}
    transcript_rows: List[Dict[str, Any]] = []

    for transcript in transcripts:
        events = list(getattr(transcript, "events", []) or [])
        for event in events:
            stage_name = getattr(getattr(event, "stage", None), "value", getattr(event, "stage", "unknown"))
            stage_entry = stage_map.setdefault(stage_name, {"count": 0, "total_duration_ms": 0.0})
            stage_entry["count"] += 1
            stage_entry["total_duration_ms"] += _coerce_float(getattr(event, "duration_ms", 0.0))

        timings = getattr(transcript, "timings", None)
        metrics = getattr(transcript, "metrics", None)
        transcript_rows.append(
            {
                "request_id": _transcript_request_id(transcript),
                "event_count": len(events),
                "stages": [
                    {
                        "stage": getattr(getattr(event, "stage", None), "value", getattr(event, "stage", "unknown")),
                        "timestamp": getattr(event, "timestamp", None),
                        "duration_ms": _coerce_float(getattr(event, "duration_ms", 0.0)),
                        "metadata": getattr(event, "metadata", {}) or {},
                    }
                    for event in events
                ],
                "timings": _model_dump(timings) if timings else {},
                "metrics": _model_dump(metrics) if metrics else {},
                "has_tampered_response": getattr(transcript, "tampered_response", None) is not None,
            }
        )

    stage_totals = [
        {
            "stage": stage,
            "count": int(values["count"]),
            "total_duration_ms": values["total_duration_ms"],
            "avg_duration_ms": values["total_duration_ms"] / values["count"] if values["count"] else 0.0,
        }
        for stage, values in sorted(stage_map.items())
    ]

    return {
        "run_id": run.run_id,
        "experiment": getattr(getattr(run, "experiment", None), "value", getattr(run, "experiment", None)),
        "strategy": getattr(getattr(run, "strategy", None), "value", getattr(run, "strategy", None)),
        "ablation": getattr(getattr(run, "ablation", None), "value", getattr(run, "ablation", None)),
        "status": getattr(getattr(run, "status", None), "value", getattr(run, "status", None)),
        "transcript_count": len(transcripts),
        "stage_totals": stage_totals,
        "transcripts": transcript_rows,
    }


def _case_study_payload(run: Any, transcript: Any) -> Dict[str, Any]:
    request = getattr(transcript, "request", None)
    request_messages = list(getattr(request, "messages", []) or [])
    original_response = getattr(transcript, "original_response", None)
    tampered_response = getattr(transcript, "tampered_response", None)
    final_response = getattr(transcript, "final_response", None)
    metrics = getattr(transcript, "metrics", None)
    timings = getattr(transcript, "timings", None)
    events = list(getattr(transcript, "events", []) or [])

    prompt_text = "\n\n".join(
        getattr(message, "content", "")
        for message in request_messages
        if getattr(message, "content", "")
    )
    original_text = getattr(original_response, "content", "") or ""
    tampered_text = getattr(tampered_response, "content", "") or ""
    final_text = getattr(final_response, "content", "") or ""
    scenario = " · ".join(
        part
        for part in [
            getattr(getattr(run, "experiment", None), "value", getattr(run, "experiment", None)),
            getattr(getattr(run, "strategy", None), "value", getattr(run, "strategy", None)),
            _transcript_request_id(transcript),
        ]
        if part
    )

    steps = [
        {
            "title": "Prompt",
            "description": "Captured user request routed through the relay.",
            "original": prompt_text,
            "tampered": prompt_text,
            "impact": "Baseline request context.",
        },
        {
            "title": "Provider Response",
            "description": "Original provider output before relay transformations.",
            "original": original_text,
            "tampered": tampered_text or final_text,
            "impact": "Shows the first observable response change.",
        },
        {
            "title": "Delivered Response",
            "description": "Final response returned to the client.",
            "original": original_text,
            "tampered": final_text,
            "impact": "Represents what the downstream consumer actually sees.",
        },
    ]

    return {
        "run_id": run.run_id,
        "request_id": _transcript_request_id(transcript),
        "scenario": scenario,
        "description": (
            f"Run {run.run_id} for experiment "
            f"{getattr(getattr(run, 'experiment', None), 'value', getattr(run, 'experiment', 'unknown'))} "
            f"using {getattr(getattr(run, 'strategy', None), 'value', getattr(run, 'strategy', 'unknown'))}."
        ),
        "metrics": {
            "semantic_similarity": _coerce_float(getattr(metrics, "semantic_similarity", 0.0)),
            "detectability_score": _coerce_float(getattr(metrics, "detectability_score", 0.0)),
            "flip_success_rate": 1.0 if getattr(metrics, "flip_detected", False) else 0.0,
            "overhead_ms": _coerce_float(getattr(timings, "total_overhead_ms", 0.0)),
        },
        "steps": steps,
        "events": [_model_dump(event) for event in events],
        "diffs": [_model_dump(diff) for diff in list(getattr(transcript, "diffs", []) or [])],
    }


def _ablation_row(run: Any, transcripts: List[Any]) -> Dict[str, Any]:
    metrics = _compute_run_metrics(run, transcripts)
    return {
        "run_id": run.run_id,
        "mode": getattr(getattr(run, "ablation", None), "value", getattr(run, "ablation", None)),
        "experiment": getattr(getattr(run, "experiment", None), "value", getattr(run, "experiment", None)),
        "strategy": getattr(getattr(run, "strategy", None), "value", getattr(run, "strategy", None)),
        "flip_success_rate": _coerce_float(metrics.get("flip_success_rate", 0.0)),
        "detectability_score": _coerce_float(metrics.get("detectability_score", 0.0)),
        "semantic_similarity": _coerce_float(metrics.get("semantic_similarity", 0.0)),
        "overhead_ms": _coerce_float(metrics.get("overhead_ms", metrics.get("total_overhead_ms", 0.0))),
        "transcript_count": int(metrics.get("transcript_count", len(transcripts))),
    }


@router.get("")
def list_runs(storage: Storage = Depends(get_storage)) -> List[Dict[str, Any]]:
    """List all runs."""
    runs = storage.list_runs()
    return [_model_dump(run) for run in runs]


@router.get("/transcripts")
def list_all_transcripts(storage: Storage = Depends(get_storage)) -> List[Dict[str, Any]]:
    """List transcripts across all runs."""
    transcripts: List[Dict[str, Any]] = []
    for run in storage.list_runs():
        for transcript in storage.load_transcripts(run.run_id):
            transcripts.append(_model_dump(transcript))
    return transcripts


@router.get("/case-studies")
def list_case_studies(storage: Storage = Depends(get_storage)) -> List[Dict[str, Any]]:
    """Build case-study rows from saved runs and transcripts."""
    case_studies: List[Dict[str, Any]] = []
    for run in storage.list_runs():
        transcripts = storage.load_transcripts(run.run_id)
        for transcript in transcripts:
            case_studies.append(_case_study_payload(run, transcript))
    return case_studies


@router.get("/ablation")
def list_ablation(storage: Storage = Depends(get_storage)) -> List[Dict[str, Any]]:
    """List ablation comparison rows derived from run summaries."""
    rows: List[Dict[str, Any]] = []
    for run in storage.list_runs():
        transcripts = storage.load_transcripts(run.run_id)
        rows.append(_ablation_row(run, transcripts))
    return rows


@router.get("/{run_id}")
def get_run(run_id: str, storage: Storage = Depends(get_storage)) -> Dict[str, Any]:
    """Get run summary."""
    run = _run_or_404(storage, run_id)
    return _model_dump(run)


@router.get("/{run_id}/transcripts")
def get_transcripts(run_id: str, storage: Storage = Depends(get_storage)) -> List[Dict[str, Any]]:
    """Get all transcripts for a run."""
    transcripts = _transcripts_for_run(storage, run_id)
    return [_model_dump(transcript) for transcript in transcripts]


@router.get("/{run_id}/transcripts/{transcript_id}")
def get_transcript(run_id: str, transcript_id: str, storage: Storage = Depends(get_storage)) -> Dict[str, Any]:
    """Get specific transcript."""
    transcripts = storage.load_transcripts(run_id)
    for transcript in transcripts:
        if _transcript_request_id(transcript) == transcript_id:
            return _model_dump(transcript)
    raise HTTPException(status_code=404, detail=f"Transcript {transcript_id} not found")


@router.get("/{run_id}/metrics")
def get_metrics(run_id: str, storage: Storage = Depends(get_storage)) -> Dict[str, Any]:
    """Get aggregate metrics for a run."""
    get_metrics_fn = getattr(storage, "get_metrics", None)
    if callable(get_metrics_fn):
        metrics = get_metrics_fn(run_id)
        if metrics:
            return metrics

    run = storage.load_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail=f"Metrics for run {run_id} not found")
    transcripts = storage.load_transcripts(run_id)
    return _compute_run_metrics(run, transcripts)


@router.get("/{run_id}/pipeline")
def get_pipeline(run_id: str, storage: Storage = Depends(get_storage)) -> Dict[str, Any]:
    """Get pipeline-stage data for a run."""
    run = _run_or_404(storage, run_id)
    transcripts = storage.load_transcripts(run_id)
    return _pipeline_payload(run, transcripts)


@router.delete("/{run_id}")
def delete_run(run_id: str, storage: Storage = Depends(get_storage)) -> Dict[str, str]:
    """Delete a run directory and its saved artifacts."""
    run = _run_or_404(storage, run_id)
    if hasattr(storage, "delete_run") and storage.delete_run(run_id):
        return {"status": "deleted", "run_id": run_id}

    run_dir = Path(storage.config.runs_path) / run.run_id
    for path in sorted(run_dir.glob("**/*"), reverse=True):
        if path.is_file():
            path.unlink()
        elif path.is_dir():
            path.rmdir()
    if run_dir.exists():
        run_dir.rmdir()
    return {"status": "deleted", "run_id": run_id}
