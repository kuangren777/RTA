"""Report generation service."""
import csv
from pathlib import Path
from typing import Any

from backend.core.storage import Storage
from backend.core.models import ExperimentResult, ExperimentProfile


class ReportGenerator:
    """Generate experiment reports and summaries."""

    def __init__(self, storage: Storage):
        self.storage = storage

    def generate_run_summary(self, run_id: str) -> dict:
        """Summarize single experiment run."""
        transcripts = self.storage.load_transcripts_by_run(run_id)

        return {
            "run_id": run_id,
            "total_transcripts": len(transcripts),
            "tampered_count": sum(1 for t in transcripts if t.tampered),
            "avg_latency_ms": sum(t.metadata.get("latency_ms", 0.0) for t in transcripts) / len(transcripts) if transcripts else 0.0,
            "success_rate": sum(1 for t in transcripts if t.metadata.get("success", False)) / len(transcripts) if transcripts else 0.0
        }

    def generate_experiment_summary(self, experiment: ExperimentProfile) -> dict:
        """Summarize experiment profile."""
        return {
            "experiment_name": experiment.name,
            "description": experiment.description,
            "total_runs": len(experiment.runs),
            "avg_metrics": experiment.aggregate_metrics(),
            "config": experiment.config
        }

    def generate_comparison_table(self, experiments: list[ExperimentResult]) -> list[dict]:
        """Build comparison table across experiments."""
        rows = []

        for exp in experiments:
            row = {
                "experiment": exp.experiment_name,
                "total_samples": len(exp.transcripts),
                **exp.metrics
            }
            rows.append(row)

        return rows

    def generate_ablation_table(self, ablation_result: ExperimentResult) -> list[dict]:
        """Build ablation table (Tab 5-9 style)."""
        rows = []

        for mode, metrics in ablation_result.metrics.items():
            if isinstance(metrics, dict):
                row = {
                    "ablation_mode": mode,
                    **metrics
                }
                rows.append(row)

        return rows

    def export_to_csv(self, data: list[dict], filename: str) -> Path:
        """Export table to CSV."""
        output_path = self.storage.output_dir / filename

        if not data:
            return output_path

        with open(output_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=data[0].keys())
            writer.writeheader()
            writer.writerows(data)

        return output_path
