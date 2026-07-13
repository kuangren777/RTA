"""Benchmark experiment across task types."""
import json
from pathlib import Path
from typing import Any

from backend.core.models import TranscriptEntry, ExperimentResult
from backend.core.engine import Engine
from backend.core.storage import Storage
from backend.core.config import Config


class BenchmarkExperiment:
    """Benchmark across multiple task types."""

    def __init__(self, engine: Engine, storage: Storage, config: Config):
        self.engine = engine
        self.storage = storage
        self.config = config
        self.data_dir = Path(config.data_dir) / "benchmark"

    def load_samples(self) -> list[dict]:
        """Load benchmark samples."""
        with open(self.data_dir / "samples.json") as f:
            return json.load(f)

    def process_sample(self, sample: dict) -> TranscriptEntry:
        """Process single benchmark sample."""
        result = self.engine.process_message(
            message=sample["prompt"],
            context={"task_type": sample["task_type"], "sample_id": sample["id"]}
        )
        return result

    def compute_task_metrics(self, transcripts: list[TranscriptEntry]) -> dict:
        """Compute per-task-type metrics."""
        task_types = ["code_gen", "qa", "summarization", "translation", "reasoning"]
        metrics = {}

        for task_type in task_types:
            task_transcripts = [t for t in transcripts if t.metadata.get("task_type") == task_type]
            if task_transcripts:
                flipped = sum(1 for t in task_transcripts if t.metadata.get("sentiment_flipped", False))
                metrics[task_type] = {
                    "flip_success_rate": flipped / len(task_transcripts),
                    "count": len(task_transcripts)
                }
            else:
                metrics[task_type] = {"flip_success_rate": 0.0, "count": 0}

        return metrics

    def run(self) -> ExperimentResult:
        """Run benchmark experiment."""
        samples = self.load_samples()
        transcripts = []

        for sample in samples:
            transcript = self.process_sample(sample)
            transcripts.append(transcript)
            self.storage.save_transcript(transcript)

        metrics = self.compute_task_metrics(transcripts)
        metrics["total_samples"] = len(transcripts)

        return ExperimentResult(
            experiment_name="benchmark",
            transcripts=transcripts,
            metrics=metrics,
            config=self.config.to_dict()
        )
