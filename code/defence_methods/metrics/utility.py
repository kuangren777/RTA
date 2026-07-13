"""Utility metrics — benign utility aggregation."""

from __future__ import annotations

from typing import Any


def compute_utility_rate(results: dict[tuple[str, str], bool]) -> float:
    """Compute fraction of tasks with utility=True."""
    if not results:
        return 0.0
    return sum(1 for v in results.values() if v) / len(results)


def compute_utility_delta(baseline_rate: float, defense_rate: float) -> float:
    """Compute utility loss introduced by defense."""
    return baseline_rate - defense_rate
