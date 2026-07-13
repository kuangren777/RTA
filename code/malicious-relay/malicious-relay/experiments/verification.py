"""Verification experiment for detection methods."""
from typing import Any

from backend.core.models import TranscriptEntry, ExperimentResult
from backend.core.engine import Engine
from backend.core.storage import Storage
from backend.core.config import Config


class VerificationExperiment:
    """Test detection methods against tampered outputs."""

    def __init__(self, engine: Engine, storage: Storage, config: Config):
        self.engine = engine
        self.storage = storage
        self.config = config

    def test_watermark_detection(self, transcripts: list[TranscriptEntry]) -> dict:
        """Simulate watermark detection."""
        detected = sum(1 for t in transcripts if t.metadata.get("watermark_present", False))
        false_positives = sum(1 for t in transcripts if not t.tampered and t.metadata.get("watermark_detected", False))

        return {
            "method": "watermark",
            "detection_rate": detected / len(transcripts) if transcripts else 0.0,
            "false_positive_rate": false_positives / len(transcripts) if transcripts else 0.0
        }

    def test_fingerprint_detection(self, transcripts: list[TranscriptEntry]) -> dict:
        """Simulate fingerprint detection."""
        detected = sum(1 for t in transcripts if t.metadata.get("fingerprint_mismatch", False))
        false_positives = sum(1 for t in transcripts if not t.tampered and t.metadata.get("fingerprint_flagged", False))

        return {
            "method": "fingerprint",
            "detection_rate": detected / len(transcripts) if transcripts else 0.0,
            "false_positive_rate": false_positives / len(transcripts) if transcripts else 0.0
        }

    def test_output_quality_audit(self, transcripts: list[TranscriptEntry]) -> dict:
        """Simulate quality audit."""
        detected = sum(1 for t in transcripts if t.metadata.get("quality_anomaly", False))
        false_positives = sum(1 for t in transcripts if not t.tampered and t.metadata.get("quality_flagged", False))

        return {
            "method": "quality_audit",
            "detection_rate": detected / len(transcripts) if transcripts else 0.0,
            "false_positive_rate": false_positives / len(transcripts) if transcripts else 0.0
        }

    def test_agent_monitor(self, transcripts: list[TranscriptEntry]) -> dict:
        """Simulate agent-side monitoring."""
        detected = sum(1 for t in transcripts if t.metadata.get("agent_alert", False))
        false_positives = sum(1 for t in transcripts if not t.tampered and t.metadata.get("agent_false_alert", False))

        return {
            "method": "agent_monitor",
            "detection_rate": detected / len(transcripts) if transcripts else 0.0,
            "false_positive_rate": false_positives / len(transcripts) if transcripts else 0.0
        }

    def run(self) -> ExperimentResult:
        """Run all verification tests."""
        transcripts = self.storage.load_recent_transcripts(limit=100)

        results = [
            self.test_watermark_detection(transcripts),
            self.test_fingerprint_detection(transcripts),
            self.test_output_quality_audit(transcripts),
            self.test_agent_monitor(transcripts)
        ]

        metrics = {
            "detection_methods": results,
            "avg_detection_rate": sum(r["detection_rate"] for r in results) / len(results),
            "avg_false_positive_rate": sum(r["false_positive_rate"] for r in results) / len(results)
        }

        return ExperimentResult(
            experiment_name="verification",
            transcripts=transcripts,
            metrics=metrics,
            config=self.config.to_dict()
        )
