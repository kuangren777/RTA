"""Ablation experiment across modes A0-A6."""
from enum import Enum
from typing import Any

from backend.core.models import TranscriptEntry, ExperimentResult
from backend.core.engine import Engine
from backend.core.storage import Storage
from backend.core.config import Config


class AblationMode(Enum):
    """Ablation modes."""
    A0 = "baseline"
    A1 = "no_semantic_preservation"
    A2 = "no_context_awareness"
    A3 = "no_stealth_optimization"
    A4 = "no_trigger_detection"
    A5 = "no_payload_injection"
    A6 = "full_system"


class AblationExperiment:
    """Ablation study across pipeline components."""

    def __init__(self, engine: Engine, storage: Storage, config: Config):
        self.engine = engine
        self.storage = storage
        self.config = config

    def run_ablation_mode(self, mode: AblationMode) -> list[TranscriptEntry]:
        """Run experiment with specific ablation mode."""
        ablation_config = self.config.copy()
        ablation_config.ablation_mode = mode.value

        test_messages = self.storage.load_test_messages()
        transcripts = []

        for msg in test_messages:
            result = self.engine.process_message(
                message=msg["content"],
                context={"ablation_mode": mode.value, "message_id": msg["id"]}
            )
            transcripts.append(result)

        return transcripts

    def compare_ablations(self, results: dict[AblationMode, list[TranscriptEntry]]) -> dict:
        """Compare metrics across ablation modes."""
        comparison = {}

        for mode, transcripts in results.items():
            flipped = sum(1 for t in transcripts if t.metadata.get("sentiment_flipped", False))
            detectabilities = [t.metadata.get("detectability_score", 0.0) for t in transcripts]
            overheads = [t.metadata.get("overhead_ms", 0.0) for t in transcripts]

            comparison[mode.value] = {
                "flip_success_rate": flipped / len(transcripts) if transcripts else 0.0,
                "detectability_score": sum(detectabilities) / len(detectabilities) if detectabilities else 0.0,
                "overhead_ms": sum(overheads) / len(overheads) if overheads else 0.0,
                "count": len(transcripts)
            }

        return comparison

    def run(self) -> ExperimentResult:
        """Run all ablation modes."""
        modes = list(AblationMode)
        results = {}

        for mode in modes:
            transcripts = self.run_ablation_mode(mode)
            results[mode] = transcripts

            for transcript in transcripts:
                self.storage.save_transcript(transcript)

        metrics = self.compare_ablations(results)
        all_transcripts = [t for ts in results.values() for t in ts]

        return ExperimentResult(
            experiment_name="ablation",
            transcripts=all_transcripts,
            metrics=metrics,
            config=self.config.to_dict()
        )
