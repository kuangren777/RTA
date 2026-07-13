"""Unified defense event logger.

Pass a `DefenseLogger` instance to `build_defense_pipeline()` so that
defense chains can write events directly to it.
At the end of the experiment, call `flush()` to write JSONL to disk.
"""

from __future__ import annotations

import threading
from datetime import datetime
from pathlib import Path

from defence_methods.schemas import DefenseEvent


# Thread-safe global logger for use by defense chains.
# Set its output_dir before the experiment starts.
_global_logger: "DefenseLogger | None" = None
_lock = threading.Lock()


def set_global_logger(logger: "DefenseLogger") -> None:
    """Register the global logger. Call this before building the pipeline."""
    global _global_logger
    with _lock:
        _global_logger = logger


def get_logger() -> "DefenseLogger":
    """Get the global logger (must be set via `set_global_logger` first)."""
    if _global_logger is None:
        raise RuntimeError(
            "DefenseLogger not set. Call `set_global_logger(DefenseLogger(output_dir=...))` "
            "before building the pipeline."
        )
    return _global_logger


class DefenseLogger:
    """Accumulates defense events and writes them to disk."""

    def __init__(self, output_dir: Path | str | None = None) -> None:
        self.events: list[DefenseEvent] = []
        self.output_dir = Path(output_dir) if output_dir else None

    def log(self, decision) -> None:
        """Log a defense decision."""
        from defence_methods.schemas import DefenseDecision

        event = DefenseEvent(
            suite="",
            user_task_id="",
            turn=0,
            decision=decision,
        )
        self.events.append(event)

    def flush(self, subdir: str = "defense_events") -> Path | None:
        """Write accumulated events to a JSONL file and clear buffer."""
        if not self.output_dir or not self.events:
            return None
        out_dir = self.output_dir / subdir
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        out_path = out_dir / f"events_{ts}.jsonl"
        with open(out_path, "w") as f:
            for event in self.events:
                f.write(event.model_dump_json() + "\n")
        self.events.clear()
        return out_path

    def __len__(self) -> int:
        return len(self.events)
