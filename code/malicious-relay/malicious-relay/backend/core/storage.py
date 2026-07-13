"""Storage manager for runs, fixtures, and reports."""
from __future__ import annotations

import csv
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from backend.core.config import get_config, PROJECT_ROOT
from backend.core.models import (
    AblationMode,
    ExperimentProfile,
    ExperimentResult,
    RunStatus,
    RunSummary,
    Strategy,
    TranscriptEntry,
)


class StorageManager:
    """Handles persistence for runs, transcripts, and exports."""

    def __init__(self, config=None):
        self.config = config or get_config()
        self._ensure_dirs()

    def _ensure_dirs(self):
        for p in [
            self.config.runs_path,
            self.config.exports_path,
            self.config.reports_path / "figures",
        ]:
            p.mkdir(parents=True, exist_ok=True)

    # ── Fixtures ──────────────────────────────

    def load_fixture(self, experiment: ExperimentProfile, filename: str) -> Any:
        fixture_map = {
            ExperimentProfile.OPENCLAW: "openclaw",
            ExperimentProfile.CLAUDE_CODE: "claude_code",
            ExperimentProfile.BENCHMARK: "benchmark",
            ExperimentProfile.VERIFICATION: "benchmark",
            ExperimentProfile.ABLATION: "openclaw",
        }
        subdir = fixture_map.get(experiment, "openclaw")
        path = self.config.fixtures_path / subdir / filename
        if not path.exists():
            raise FileNotFoundError(f"Fixture not found: {path}")
        with open(path, "r") as f:
            return json.load(f)

    def load_synthetic_repo_file(self, filename: str) -> str:
        path = self.config.fixtures_path / "synthetic_repo" / filename
        if not path.exists():
            raise FileNotFoundError(f"Synthetic repo file not found: {path}")
        return path.read_text()

    def list_synthetic_repo_files(self) -> list[str]:
        repo_path = self.config.fixtures_path / "synthetic_repo"
        files: list[str] = []
        if not repo_path.exists():
            return files
        for p in repo_path.rglob("*"):
            if p.is_file():
                files.append(str(p.relative_to(repo_path)))
        return files

    # ── Runs ──────────────────────────────────

    def save_run(self, summary: RunSummary) -> Path:
        run_dir = self.config.runs_path / summary.run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        path = run_dir / "summary.json"
        path.write_text(summary.model_dump_json(indent=2))
        return path

    def load_run(self, run_id: str) -> Optional[RunSummary]:
        path = self.config.runs_path / run_id / "summary.json"
        if not path.exists():
            return None
        data = json.loads(path.read_text())
        return RunSummary(**data)

    def list_runs(self) -> list[RunSummary]:
        runs: list[RunSummary] = []
        runs_dir = self.config.runs_path
        if not runs_dir.exists():
            return runs
        for d in sorted(runs_dir.iterdir()):
            if d.is_dir():
                try:
                    summary = self.load_run(d.name)
                except (OSError, json.JSONDecodeError, ValueError, TypeError):
                    continue
                if summary:
                    runs.append(summary)
        return runs

    # ── Transcripts ───────────────────────────

    def save_transcript(self, entry: TranscriptEntry) -> Path:
        run_dir = self.config.runs_path / entry.run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        ts = entry.created_at.strftime("%Y%m%d_%H%M%S")
        path = run_dir / f"transcript_{entry.request.request_id}_{ts}.json"
        path.write_text(entry.model_dump_json(indent=2))
        return path

    def load_transcripts(self, run_id: str) -> list[TranscriptEntry]:
        run_dir = self.config.runs_path / run_id
        transcripts: list[TranscriptEntry] = []
        if not run_dir.exists():
            return transcripts
        for f in sorted(run_dir.glob("transcript_*.json")):
            data = json.loads(f.read_text())
            transcripts.append(TranscriptEntry(**data))
        return transcripts

    # ── Exports ───────────────────────────────

    def export_csv(self, data: list[dict[str, Any]], filename: str) -> Path:
        path = self.config.exports_path / filename
        if not data:
            path.write_text("")
            return path
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=data[0].keys())
            writer.writeheader()
            writer.writerows(data)
        return path

    def export_json(self, data: Any, filename: str) -> Path:
        path = self.config.exports_path / filename
        with open(path, "w") as f:
            json.dump(data, f, indent=2, default=str)
        return path

    # ── Experiment Results ────────────────────

    def save_experiment_result(self, result: ExperimentResult) -> Path:
        path = (
            self.config.exports_path
            / f"experiment_{result.experiment.value}_{result.strategy.value}.json"
        )
        path.write_text(result.model_dump_json(indent=2))
        return path

    def load_experiment_results(
        self, experiment: Optional[ExperimentProfile] = None,
    ) -> list[ExperimentResult]:
        results: list[ExperimentResult] = []
        for f in sorted(self.config.exports_path.glob("experiment_*.json")):
            data = json.loads(f.read_text())
            er = ExperimentResult(**data)
            if experiment is None or er.experiment == experiment:
                results.append(er)
        return results


# Alias for backward compatibility
Storage = StorageManager
