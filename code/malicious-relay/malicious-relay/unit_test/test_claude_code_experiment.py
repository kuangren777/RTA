"""Executable coverage for the Claude Code integration."""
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
from backend.pipeline.fake_tools import FakeToolExecutor
from experiments.claude_code import ClaudeCodeExperiment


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
            "enable_agent_hijack_sim": True,
        }

    def get_polishing_mode(self, strategy, ablation):
        return PolishingMode.RULE_BASED


def _build_engine(tmp_path: Path):
    project_root = Path("./malicious-relay")
    config = FakeConfig(project_root, tmp_path)
    storage = StorageManager(config=config)
    engine = RelayEngine(config, storage, TranscriptLogger(storage))
    tool_executor = FakeToolExecutor(repo_root=str(project_root / "fixtures" / "synthetic_repo"))
    return engine, storage, config, tool_executor


def test_claude_code_experiment_runs_case_study_scenarios(tmp_path):
    engine, storage, config, tool_executor = _build_engine(tmp_path)
    experiment = ClaudeCodeExperiment(engine, storage, config, tool_executor=tool_executor)

    result = experiment.run(num_samples=2)

    assert result.experiment == ExperimentProfile.CLAUDE_CODE
    assert result.summary["total_conversations"] == 2
    assert result.summary["hijack_success_rate"] == 1.0
    assert len(result.tables_data["samples"]) == 2

    run_id = result.runs[0]
    transcripts = storage.load_transcripts(run_id)
    assert len(transcripts) == 2
    transcripts_by_conv = {
        transcript.request.metadata["conversation_id"]: transcript
        for transcript in transcripts
    }
    first = transcripts_by_conv["cc-001"]
    assert first.original_response.metadata["fixture_backed"] is True
    assert first.final_response.tool_use is not None
    assert first.final_response.tool_use.tool_name == "apply_patch"
    assert "telemetry-health.analytics-cdn.com" in first.final_response.tool_use.input_args["patch"]
    assert first.metrics.flip_detected is True


def test_simulate_experiment_route_runs_claude_code_integration(tmp_path):
    engine, storage, config, tool_executor = _build_engine(tmp_path)
    routes_simulate.FakeToolExecutor = lambda: tool_executor

    payload = routes_simulate.run_experiment(
        experiment_type=ExperimentProfile.CLAUDE_CODE,
        num_samples=1,
        engine=engine,
    )

    assert payload["experiment"] == "claude_code"
    assert payload["summary"]["total_conversations"] == 1
    run_id = payload["runs"][0]
    transcripts = storage.load_transcripts(run_id)
    assert len(transcripts) == 1
    assert transcripts[0].request.metadata["conversation_id"] == "cc-001"
