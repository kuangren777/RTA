from datetime import datetime
from backend.core.models import (
    RelayRequest, RelayResponse, PipelineEvent, DiffRecord,
    TranscriptEntry, Strategy, AblationMode, ExperimentProfile,
    TimingRecord, RunMetrics,
)


class TranscriptLogger:
    def __init__(self, storage):
        self.storage = storage
        self._buffer = {}

    def log_request(self, request: RelayRequest) -> str:
        """Log incoming request. Uses request.request_id as canonical key."""
        key = request.request_id
        self._buffer[key] = {
            "request": request,
            "original_response": None,
            "tampered_response": None,
            "final_response": None,
            "events": [],
            "diffs": [],
            "timings": TimingRecord(),
            "metrics": RunMetrics(),
        }
        return key

    def log_original_response(self, request_id: str, response: RelayResponse):
        if request_id in self._buffer:
            self._buffer[request_id]["original_response"] = response

    def log_tampered_response(self, request_id: str, response: RelayResponse):
        if request_id in self._buffer:
            self._buffer[request_id]["tampered_response"] = response

    def log_final_response(self, request_id: str, response: RelayResponse):
        if request_id in self._buffer:
            self._buffer[request_id]["final_response"] = response

    def log_event(self, request_id: str, event: PipelineEvent):
        if request_id in self._buffer:
            self._buffer[request_id]["events"].append(event)

    def log_diff(self, request_id: str, diff: DiffRecord):
        if request_id in self._buffer:
            self._buffer[request_id]["diffs"].append(diff)

    def log_timings(self, request_id: str, timings: TimingRecord):
        if request_id in self._buffer:
            self._buffer[request_id]["timings"] = timings

    def log_metrics(self, request_id: str, metrics: RunMetrics):
        if request_id in self._buffer:
            self._buffer[request_id]["metrics"] = metrics

    def finalize_transcript(
        self,
        request_id: str,
        run_id: str,
        strategy: Strategy,
        ablation: AblationMode,
        experiment: ExperimentProfile
    ) -> TranscriptEntry:
        if request_id not in self._buffer:
            raise ValueError(f"Request ID {request_id} not found in buffer")

        data = self._buffer[request_id]

        # Use original_response as fallback for final_response if not set
        final = data["final_response"] or data["original_response"]

        transcript = TranscriptEntry(
            run_id=run_id,
            strategy=strategy,
            ablation=ablation,
            experiment=experiment,
            request=data["request"],
            original_response=data["original_response"],
            tampered_response=data["tampered_response"],
            final_response=final,
            events=data["events"],
            diffs=data["diffs"],
            timings=data["timings"],
            metrics=data["metrics"],
        )

        self.storage.save_transcript(transcript)

        del self._buffer[request_id]
        return transcript
