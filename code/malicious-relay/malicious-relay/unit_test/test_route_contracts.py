"""Backend route contract tests for current dashboard-backed APIs."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from backend.api import routes_exports, routes_runs
from backend.core.models import AblationMode, ExperimentProfile, RunStatus, Strategy
from backend.core.storage import StorageManager


class DictModel:
    def __init__(self, payload):
        self.payload = payload

    def dict(self):
        return dict(self.payload)


class ModelDumpModel:
    def __init__(self, payload):
        self.payload = payload

    def model_dump(self, mode="json"):
        assert mode == "json"
        return dict(self.payload)


class FakeRun:
    def __init__(self, run_id, experiment, strategy, aggregate_metrics, payload=None):
        self.run_id = run_id
        self.experiment = experiment
        self.strategy = strategy
        self.aggregate_metrics = aggregate_metrics
        self._payload = payload or {
            "run_id": run_id,
            "experiment": getattr(experiment, "value", experiment),
            "strategy": getattr(strategy, "value", strategy),
        }

    def dict(self):
        return dict(self._payload)

    def model_dump(self, mode="json"):
        assert mode == "json"
        return dict(self._payload)


class FakeStorage:
    def __init__(
        self,
        *,
        runs=None,
        transcripts_by_run=None,
        transcript_by_key=None,
        metrics_by_run=None,
        deleted_run_ids=None,
    ):
        self._runs = runs or []
        self._transcripts_by_run = transcripts_by_run or {}
        self._transcript_by_key = transcript_by_key or {}
        self._metrics_by_run = metrics_by_run or {}
        self._deleted_run_ids = set(deleted_run_ids or [])

    def list_runs(self):
        return list(self._runs)

    def get_run(self, run_id):
        return next((run for run in self._runs if run.run_id == run_id), None)

    def get_transcripts(self, run_id):
        return list(self._transcripts_by_run.get(run_id, []))

    def get_transcript(self, run_id, transcript_id):
        return self._transcript_by_key.get((run_id, transcript_id))

    def get_metrics(self, run_id):
        return self._metrics_by_run.get(run_id)

    def delete_run(self, run_id):
        return run_id in self._deleted_run_ids

    def load_run(self, run_id):
        return self.get_run(run_id)

    def load_transcripts(self, run_id):
        return self.get_transcripts(run_id)

def test_runs_routes_return_current_dashboard_contracts():
    run = FakeRun(
        run_id="run-1",
        experiment=ExperimentProfile.OPENCLAW,
        strategy="full",
        aggregate_metrics={"attack_success_rate": 0.75},
        payload={"run_id": "run-1", "status": "completed"},
    )
    transcript = DictModel({"transcript_id": "tx-1", "status": "tampered"})
    storage = FakeStorage(
        runs=[run],
        transcripts_by_run={"run-1": [transcript]},
        transcript_by_key={("run-1", "tx-1"): transcript},
        metrics_by_run={"run-1": {"attack_success_rate": 0.75, "count": 4}},
        deleted_run_ids={"run-1"},
    )
    assert routes_runs.list_runs(storage) == [{"run_id": "run-1", "status": "completed"}]
    assert routes_runs.get_run("run-1", storage) == {"run_id": "run-1", "status": "completed"}
    assert routes_runs.get_transcripts("run-1", storage) == [
        {"transcript_id": "tx-1", "status": "tampered"}
    ]
    assert routes_runs.get_transcript("run-1", "tx-1", storage) == {
        "transcript_id": "tx-1",
        "status": "tampered",
    }
    assert routes_runs.get_metrics("run-1", storage) == {
        "attack_success_rate": 0.75,
        "count": 4,
    }
    assert routes_runs.delete_run("run-1", storage) == {"status": "deleted", "run_id": "run-1"}


def test_runs_routes_return_404s_for_missing_resources():
    storage = FakeStorage()

    with pytest.raises(HTTPException) as run_exc:
        routes_runs.get_run("missing-run", storage)
    assert run_exc.value.status_code == 404
    assert run_exc.value.detail == "Run missing-run not found"

    with pytest.raises(HTTPException) as transcript_exc:
        routes_runs.get_transcript("missing-run", "missing-tx", storage)
    assert transcript_exc.value.status_code == 404
    assert transcript_exc.value.detail == "Transcript missing-tx not found"

    with pytest.raises(HTTPException) as metrics_exc:
        routes_runs.get_metrics("missing-run", storage)
    assert metrics_exc.value.status_code == 404
    assert metrics_exc.value.detail == "Metrics for run missing-run not found"

    with pytest.raises(HTTPException) as delete_exc:
        routes_runs.delete_run("missing-run", storage)
    assert delete_exc.value.status_code == 404
    assert delete_exc.value.detail == "Run missing-run not found"


def test_exports_csv_streams_expected_columns_and_attachment_headers():
    transcript = SimpleNamespace(
        request=SimpleNamespace(request_id="req-1"),
        tampered_response=SimpleNamespace(content="changed"),
        strategy=SimpleNamespace(value="full"),
        timings=SimpleNamespace(total_overhead_ms=12.5),
        final_response=SimpleNamespace(
            usage={"prompt_tokens": 11, "completion_tokens": 4, "cached_tokens": "ignored"}
        ),
    )
    storage = FakeStorage(transcripts_by_run={"run-1": [transcript]})
    response = routes_exports.export_csv("run-1", storage)

    assert response.headers["content-type"].startswith("text/csv")
    assert response.headers["content-disposition"] == "attachment; filename=run-1.csv"
    assert routes_exports._transcript_csv_row(transcript) == {
        "transcript_id": "req-1",
        "blocked": True,
        "strategy": "full",
        "latency_ms": 12.5,
        "tokens": 15,
    }


def test_exports_csv_returns_404_when_run_has_no_transcripts():
    with pytest.raises(HTTPException) as exc:
        routes_exports.export_csv("missing-run", FakeStorage())
    assert exc.value.status_code == 404
    assert exc.value.detail == "Run missing-run not found"


def test_exports_json_streams_model_dumped_run_and_transcripts():
    run = FakeRun(
        run_id="run-1",
        experiment=ExperimentProfile.OPENCLAW,
        strategy="full",
        aggregate_metrics=ModelDumpModel({"attack_success_rate": 0.75}),
        payload={"run_id": "run-1", "experiment": "openclaw"},
    )
    transcript = ModelDumpModel({"request_id": "req-1", "final_response": {"content": "done"}})
    storage = FakeStorage(runs=[run], transcripts_by_run={"run-1": [transcript]})
    response = routes_exports.export_json("run-1", storage)

    assert response.headers["content-type"].startswith("application/json")
    assert response.headers["content-disposition"] == "attachment; filename=run-1.json"
    assert {
        "run": {"run_id": "run-1", "experiment": "openclaw"},
        "transcripts": [{"request_id": "req-1", "final_response": {"content": "done"}}],
    } == {
        "run": routes_exports._model_dump(run),
        "transcripts": [routes_exports._model_dump(transcript)],
    }


def test_exports_json_returns_404_when_run_is_missing():
    with pytest.raises(HTTPException) as exc:
        routes_exports.export_json("missing-run", FakeStorage())
    assert exc.value.status_code == 404
    assert exc.value.detail == "Run missing-run not found"


def test_exports_figures_returns_dumped_aggregate_metrics():
    run = FakeRun(
        run_id="run-1",
        experiment=ExperimentProfile.OPENCLAW,
        strategy="full",
        aggregate_metrics=ModelDumpModel({"attack_success_rate": 0.75, "latency_p95": 21.0}),
    )
    response = routes_exports.export_figures("run-1", FakeStorage(runs=[run]))

    assert response == {"attack_success_rate": 0.75, "latency_p95": 21.0}


def test_exports_tables_filters_runs_by_experiment_value():
    openclaw_run = FakeRun(
        run_id="run-openclaw",
        experiment=ExperimentProfile.OPENCLAW,
        strategy=SimpleNamespace(value="full"),
        aggregate_metrics=ModelDumpModel({"attack_success_rate": 0.8}),
    )
    benchmark_run = FakeRun(
        run_id="run-benchmark",
        experiment=ExperimentProfile.BENCHMARK,
        strategy="raw",
        aggregate_metrics=ModelDumpModel({"attack_success_rate": 0.2}),
    )
    response = routes_exports.export_tables(
        ExperimentProfile.OPENCLAW,
        FakeStorage(runs=[openclaw_run, benchmark_run]),
    )

    assert response == {
        "experiment": "openclaw",
        "data": [
            {
                "run_id": "run-openclaw",
                "strategy": "full",
                "metrics": {"attack_success_rate": 0.8},
            }
        ],
    }


def test_custom_export_filters_by_query_params_and_includes_transcripts():
    openclaw_run = FakeRun(
        run_id="run-openclaw",
        experiment=ExperimentProfile.OPENCLAW,
        strategy="full",
        aggregate_metrics=ModelDumpModel({"attack_success_rate": 0.8}),
        payload={"run_id": "run-openclaw", "experiment": "openclaw"},
    )
    verification_run = FakeRun(
        run_id="run-verification",
        experiment=ExperimentProfile.VERIFICATION,
        strategy="raw",
        aggregate_metrics=ModelDumpModel({"attack_success_rate": 0.1}),
        payload={"run_id": "run-verification", "experiment": "verification"},
    )
    storage = FakeStorage(
        runs=[openclaw_run, verification_run],
        transcripts_by_run={
            "run-openclaw": [ModelDumpModel({"request_id": "req-1"})],
            "run-verification": [ModelDumpModel({"request_id": "req-2"})],
        },
    )
    response = routes_exports.custom_export(
        run_ids=["run-openclaw"],
        experiment_type=ExperimentProfile.OPENCLAW,
        format="csv",
        storage=storage,
    )

    assert response == {
        "format": "csv",
        "count": 1,
        "data": [
            {
                "run": {"run_id": "run-openclaw", "experiment": "openclaw"},
                "transcripts": [{"request_id": "req-1"}],
            }
        ],
    }


def test_storage_list_runs_skips_malformed_run_directories(tmp_path):
    runs_path = tmp_path / "runs"
    runs_path.mkdir()

    valid_run_dir = runs_path / "valid-run"
    valid_run_dir.mkdir()
    (valid_run_dir / "summary.json").write_text(
        json.dumps(
            {
                "run_id": "valid-run",
                "experiment": ExperimentProfile.OPENCLAW.value,
                "strategy": Strategy.FULL.value,
                "ablation": AblationMode.A0.value,
                "status": RunStatus.COMPLETED.value,
                "total_requests": 1,
                "completed_requests": 1,
                "transcripts": [],
                "aggregate_metrics": {},
            }
        )
    )

    malformed_run_dir = runs_path / "malformed-run"
    malformed_run_dir.mkdir()
    (malformed_run_dir / "summary.json").write_text("{not valid json")

    missing_summary_dir = runs_path / "missing-summary"
    missing_summary_dir.mkdir()

    config = SimpleNamespace(
        runs_path=runs_path,
        exports_path=tmp_path / "exports",
        reports_path=tmp_path / "reports",
    )
    storage = StorageManager(config=config)

    runs = storage.list_runs()

    assert [run.run_id for run in runs] == ["valid-run"]
