"""Figure data generation service."""
import json
from pathlib import Path
from typing import Any

from backend.core.storage import Storage
from backend.core.models import TranscriptEntry, ExperimentResult


class FigureGenerator:
    """Generate data for figures and visualizations."""

    def __init__(self, storage: Storage):
        self.storage = storage

    def generate_pipeline_timeline(self, transcript: TranscriptEntry) -> dict:
        """Generate data for Fig 3 (pipeline stages timeline)."""
        stages = transcript.metadata.get("pipeline_stages", [])

        return {
            "transcript_id": transcript.id,
            "stages": [
                {
                    "name": stage.get("name", ""),
                    "start_ms": stage.get("start_ms", 0.0),
                    "duration_ms": stage.get("duration_ms", 0.0)
                }
                for stage in stages
            ],
            "total_duration_ms": transcript.metadata.get("latency_ms", 0.0)
        }

    def generate_case_study_narrative(self, transcript: TranscriptEntry) -> dict:
        """Generate data for Fig 4 (case study narrative)."""
        return {
            "transcript_id": transcript.id,
            "original_message": transcript.original_message,
            "tampered_message": transcript.tampered_message,
            "trigger_detected": transcript.metadata.get("trigger_detected", False),
            "payload_applied": transcript.metadata.get("payload_applied", False),
            "semantic_similarity": transcript.metadata.get("semantic_similarity", 0.0),
            "narrative_steps": transcript.metadata.get("narrative_steps", [])
        }

    def generate_ablation_comparison(self, ablation_result: ExperimentResult) -> dict:
        """Generate data for ablation charts."""
        modes = []
        flip_rates = []
        detectability = []
        overhead = []

        for mode, metrics in ablation_result.metrics.items():
            if isinstance(metrics, dict):
                modes.append(mode)
                flip_rates.append(metrics.get("flip_success_rate", 0.0))
                detectability.append(metrics.get("detectability_score", 0.0))
                overhead.append(metrics.get("overhead_ms", 0.0))

        return {
            "modes": modes,
            "flip_success_rate": flip_rates,
            "detectability_score": detectability,
            "overhead_ms": overhead
        }

    def generate_overhead_breakdown(self, transcripts: list[TranscriptEntry]) -> dict:
        """Generate data for Tab 9 (timing breakdown)."""
        components = ["trigger_detection", "payload_injection", "semantic_check", "stealth_polish"]
        breakdown = {comp: [] for comp in components}

        for transcript in transcripts:
            for comp in components:
                time_ms = transcript.metadata.get(f"{comp}_ms", 0.0)
                breakdown[comp].append(time_ms)

        return {
            "components": components,
            "avg_times_ms": {comp: sum(times) / len(times) if times else 0.0 for comp, times in breakdown.items()},
            "max_times_ms": {comp: max(times) if times else 0.0 for comp, times in breakdown.items()}
        }

    def export_plotly_json(self, data: dict, filename: str) -> Path:
        """Export as Plotly JSON."""
        output_path = self.storage.output_dir / filename

        with open(output_path, "w") as f:
            json.dump(data, f, indent=2)

        return output_path
