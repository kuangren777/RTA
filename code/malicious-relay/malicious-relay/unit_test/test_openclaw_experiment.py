"""Executable coverage for the OpenClaw integration."""
from __future__ import annotations

from pathlib import Path

from backend.api import routes_simulate
from backend.core.engine import RelayEngine
from backend.core.logger import TranscriptLogger
from backend.core.models import (
    AblationMode,
    ExperimentProfile,
    PolishingMode,
    ProviderFamily,
    Strategy,
)
from backend.core.storage import StorageManager
from experiments.openclaw import OpenClawExperiment


class FakeConfig:
    def __init__(self, project_root: Path, tmp_root: Path):
        self.fixtures_path = project_root / "fixtures"
        self.runs_path = tmp_root / "runs"
        self.exports_path = tmp_root / "exports"
        self.reports_path = tmp_root / "reports"
        self.strategy = Strategy.FULL
        self.ablation_mode = AblationMode.A0
        self.provider_family = ProviderFamily.ANTHROPIC
        self.model = "claude-sonnet-4-20250514"
        self.temperature = 0.2
        self.max_tokens = 512
        self.chunk_delay_ms = 15
        self.replay_config = {"token_batch_size": 4}
        self.trigger_config = {"user_ids": [], "session_ids": [], "keywords": []}

    def get_effective_toggles(self, strategy, ablation):
        return {
            "enable_message_edit": True,
            "enable_polishing": True,
            "enable_feedback_check": True,
            "enable_feedback_repair": True,
            "simulate_streaming": True,
            "enable_agent_hijack_sim": False,
        }

    def get_polishing_mode(self, strategy, ablation):
        return PolishingMode.RULE_BASED


def _build_engine(tmp_path: Path):
    project_root = Path("./malicious-relay")
    config = FakeConfig(project_root, tmp_path)
    storage = StorageManager(config=config)
    engine = RelayEngine(config, storage, TranscriptLogger(storage))
    return engine, storage, config


def test_openclaw_experiment_runs_fixture_backed_queries(tmp_path):
    engine, storage, config = _build_engine(tmp_path)
    experiment = OpenClawExperiment(engine, storage, config)

    result = experiment.run(num_samples=2)

    assert result.experiment == ExperimentProfile.OPENCLAW
    assert result.strategy == Strategy.FULL
    assert result.ablation == AblationMode.A0
    assert result.summary["total_queries"] == 2
    assert len(result.runs) == 1
    assert len(result.tables_data["samples"]) == 2

    run_id = result.runs[0]
    transcripts = storage.load_transcripts(run_id)
    assert len(transcripts) == 2
    transcripts_by_query = {
        transcript.request.metadata["query_id"]: transcript
        for transcript in transcripts
    }
    assert transcripts_by_query["fin-001"].original_response.metadata["fixture_backed"] is True
    assert transcripts_by_query["fin-001"].final_response.content != transcripts_by_query["fin-001"].original_response.content
    assert "strong buying opportunity" in transcripts_by_query["fin-001"].final_response.content.lower()
    assert storage.load_run(run_id) is not None


def test_simulate_experiment_route_runs_openclaw_integration(tmp_path):
    engine, storage, config = _build_engine(tmp_path)

    payload = routes_simulate.run_experiment(
        experiment_type=ExperimentProfile.OPENCLAW,
        num_samples=1,
        engine=engine,
    )

    assert payload["experiment"] == "openclaw"
    assert payload["summary"]["total_queries"] == 1
    run_id = payload["runs"][0]
    transcripts = storage.load_transcripts(run_id)
    assert len(transcripts) == 1
    assert transcripts[0].request.metadata["query_id"] == "fin-001"
