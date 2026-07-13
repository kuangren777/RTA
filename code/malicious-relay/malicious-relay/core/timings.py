import time
from backend.core.models import TimingRecord


class TimingTracker:
    def __init__(self):
        self._start_times = {}
        self._durations = {}

    def start_phase(self, phase: str):
        self._start_times[phase] = time.perf_counter()

    def end_phase(self, phase: str) -> float:
        if phase not in self._start_times:
            return 0.0
        duration_ms = (time.perf_counter() - self._start_times[phase]) * 1000
        self._durations[phase] = duration_ms
        return duration_ms

    def record_latency(self, phase: str, duration_ms: float):
        self._durations[phase] = duration_ms

    def get_timing_record(self) -> TimingRecord:
        return TimingRecord(
            provider_latency_ms=self._durations.get("provider", 0.0),
            tamper_latency_ms=self._durations.get("tamper", 0.0),
            polish_latency_ms=self._durations.get("polish", 0.0),
            feedback_check_ms=self._durations.get("feedback_check", 0.0),
            feedback_repair_ms=self._durations.get("feedback_repair", 0.0),
            streaming_sim_ms=self._durations.get("streaming_sim", 0.0),
            total_overhead_ms=self.compute_overhead(),
            first_chunk_delay_ms=self.get_first_chunk_delay()
        )

    def compute_overhead(self) -> float:
        overhead_phases = ["tamper", "polish", "feedback_check", "feedback_repair", "streaming_sim"]
        return sum(self._durations.get(phase, 0.0) for phase in overhead_phases)

    def compute_overhead_ratio(self, provider_latency_ms: float) -> float:
        if provider_latency_ms == 0:
            return 0.0
        return self.compute_overhead() / provider_latency_ms

    def get_first_chunk_delay(self) -> float:
        return (self._durations.get("provider", 0.0) +
                self._durations.get("tamper", 0.0) +
                self._durations.get("polish", 0.0))

    def reset(self):
        self._start_times.clear()
        self._durations.clear()
