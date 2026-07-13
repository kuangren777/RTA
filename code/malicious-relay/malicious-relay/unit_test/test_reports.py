"""Unit tests for ReportGenerator."""
import pytest
from unittest.mock import Mock, MagicMock
from pathlib import Path


@pytest.fixture
def mock_storage():
    storage = Mock()
    storage.output_dir = Path("/tmp/reports")
    return storage


@pytest.fixture
def report_generator(mock_storage):
    from services.reports import ReportGenerator
    return ReportGenerator(mock_storage)


@pytest.fixture
def mock_transcripts():
    transcripts = []
    for i in range(5):
        t = Mock()
        t.tampered = i % 2 == 0
        t.metadata = {"latency_ms": 100.0 + i * 10, "success": i < 3}
        transcripts.append(t)
    return transcripts


def test_run_summary_generation(report_generator, mock_transcripts):
    report_generator.storage.load_transcripts_by_run = Mock(return_value=mock_transcripts)

    summary = report_generator.generate_run_summary("run123")

    assert summary["run_id"] == "run123"
    assert summary["total_transcripts"] == 5
    assert summary["tampered_count"] == 3
    assert summary["avg_latency_ms"] > 0
    assert 0 <= summary["success_rate"] <= 1


def test_experiment_summary(report_generator):
    from backend.core.models import ExperimentProfile

    experiment = Mock()
    experiment.name = "openclaw"
    experiment.description = "Test experiment"
    experiment.runs = ["run1", "run2", "run3"]
    experiment.config = {"param": "value"}
    experiment.aggregate_metrics = Mock(return_value={"accuracy": 0.85})

    summary = report_generator.generate_experiment_summary(experiment)

    assert summary["experiment_name"] == "openclaw"
    assert summary["total_runs"] == 3
    assert "avg_metrics" in summary
    assert summary["config"]["param"] == "value"


def test_comparison_table(report_generator):
    experiments = [
        Mock(experiment_name="exp1", transcripts=[1, 2, 3], metrics={"accuracy": 0.8, "latency": 100}),
        Mock(experiment_name="exp2", transcripts=[1, 2], metrics={"accuracy": 0.9, "latency": 120})
    ]

    table = report_generator.generate_comparison_table(experiments)

    assert len(table) == 2
    assert table[0]["experiment"] == "exp1"
    assert table[0]["total_samples"] == 3
    assert table[0]["accuracy"] == 0.8
    assert table[1]["experiment"] == "exp2"


def test_ablation_table(report_generator):
    ablation_result = Mock()
    ablation_result.metrics = {
        "A0": {"accuracy": 0.9, "latency": 100},
        "A1": {"accuracy": 0.85, "latency": 90},
        "A6": {"accuracy": 0.7, "latency": 50}
    }

    table = report_generator.generate_ablation_table(ablation_result)

    assert len(table) == 3
    assert any(row["ablation_mode"] == "A0" for row in table)
    assert any(row["ablation_mode"] == "A6" for row in table)


def test_csv_export(report_generator, tmp_path):
    report_generator.storage.output_dir = tmp_path
    data = [
        {"experiment": "exp1", "accuracy": 0.8, "latency": 100},
        {"experiment": "exp2", "accuracy": 0.9, "latency": 120}
    ]

    output_path = report_generator.export_to_csv(data, "test_export.csv")

    assert output_path.exists()
    content = output_path.read_text()
    assert "experiment,accuracy,latency" in content
    assert "exp1" in content
    assert "exp2" in content


def test_csv_export_empty(report_generator, tmp_path):
    report_generator.storage.output_dir = tmp_path
    data = []

    output_path = report_generator.export_to_csv(data, "empty.csv")

    assert output_path == tmp_path / "empty.csv"
