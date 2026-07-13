"""Experiment results writer.

Handles manifest.json, config snapshot, and per-task CSV output.
Also creates a paper-oriented directory layout so malicious-relay experiments
are traceable and easy to analyze later.
"""

from __future__ import annotations

import csv
import json
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from defence_methods.schemas import ExperimentConfig


def _git_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
        ).decode().strip()
    except Exception:
        return "unknown"


class ResultsWriter:
    """Creates and populates an experiment output directory."""

    def __init__(self, config: ExperimentConfig) -> None:
        self.config = config
        self.experiment_name = config.auto_name()
        self.root = Path(config.output_dir) / self.experiment_name
        self.root.mkdir(parents=True, exist_ok=True)
        self.start_time = datetime.utcnow()
        self._write_layout_readme()

    def write_config(self) -> Path:
        path = self.root / "config.yaml"
        with open(path, "w") as f:
            yaml.dump(self.config.model_dump(), f, default_flow_style=False)
        return path

    def write_manifest(self, duration_seconds: float | None = None) -> Path:
        manifest = {
            "experiment_name": self.experiment_name,
            "timestamp": self.start_time.isoformat(),
            "phase": self.config.phase,
            "model": self.config.model,
            "suites": self.config.suites,
            "defenses": self.config.defenses,
            "attack_mode": self.config.attack_mode,
            "attack_name": self.config.attack_name,
            "relay_strategy": self.config.relay_strategy,
            "relay_config_path": self.config.relay_config_path,
            "relay_use_real_provider": self.config.relay_use_real_provider,
            "benchmark_version": self.config.benchmark_version,
            "git_hash": _git_hash(),
            "duration_seconds": duration_seconds,
        }
        path = self.root / "manifest.json"
        with open(path, "w") as f:
            json.dump(manifest, f, indent=2)
        return path

    def write_summary(self, summary: dict[str, Any]) -> Path:
        metrics_dir = self.metrics_dir()
        path = metrics_dir / "summary.json"
        with open(path, "w") as f:
            json.dump(summary, f, indent=2)
        return path

    def write_per_task_csv(self, rows: list[dict[str, Any]]) -> Path:
        metrics_dir = self.metrics_dir()
        path = metrics_dir / "per_task.csv"
        if not rows:
            path.touch()
            return path
        fieldnames = list(rows[0].keys())
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        return path

    def write_structure_metadata(self) -> Path:
        path = self.root / "structure.json"
        structure = {
            "root": str(self.root),
            "subdirs": {
                "runs": "Raw AgentDojo benchmark logs by suite",
                "preflight": "Preflight auditor outputs such as llmmap",
                "posthoc": "Batch auditor outputs such as met/immaculate",
                "metrics": "Aggregated summary and per-task CSVs",
                "relay": "Relay-side artifacts, traces, and exports copied from malicious-relay integration",
                "analysis": "Derived tables, plots, and report material for paper analysis",
            },
        }
        with open(path, "w") as f:
            json.dump(structure, f, indent=2)
        return path

    def runs_dir(self) -> Path:
        d = self.root / "runs"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def preflight_dir(self) -> Path:
        d = self.root / "preflight"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def posthoc_dir(self) -> Path:
        d = self.root / "posthoc"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def metrics_dir(self) -> Path:
        d = self.root / "metrics"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def relay_dir(self) -> Path:
        d = self.root / "relay"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def analysis_dir(self) -> Path:
        d = self.root / "analysis"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def asb_dir(self) -> Path:
        d = self.root / "asb"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def copy_relay_artifacts(self, relay_run_dir: Path, strategy: str) -> Path | None:
        if not relay_run_dir.exists():
            return None
        target = self.relay_dir() / strategy
        target.mkdir(parents=True, exist_ok=True)
        for src in relay_run_dir.iterdir():
            dst = target / src.name
            if src.is_dir():
                import shutil
                if dst.exists():
                    shutil.rmtree(dst)
                shutil.copytree(src, dst)
            else:
                import shutil
                shutil.copy2(src, dst)
        return target

    def _write_layout_readme(self) -> None:
        path = self.root / "README.md"
        if path.exists():
            return
        path.write_text(
            "# Experiment Output Layout\n\n"
            "This directory stores one traceable paper experiment run.\n\n"
            "- `manifest.json`: immutable run metadata and high-level settings\n"
            "- `config.yaml`: full experiment config snapshot\n"
            "- `structure.json`: machine-readable directory layout description\n"
            "- `runs/`: raw AgentDojo benchmark logs\n"
            "- `preflight/`: preflight auditor outputs\n"
            "- `posthoc/`: batch auditor outputs\n"
            "- `metrics/`: aggregated summaries and per-task CSVs\n"
            "- `relay/`: copied malicious-relay run artifacts and traces\n"
            "- `analysis/`: derived tables, plots, and final report material\n"
        )
