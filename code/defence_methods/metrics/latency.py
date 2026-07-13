"""Latency metrics — TTFT, total latency analysis."""

from __future__ import annotations

import statistics
from typing import Any


def compute_latency_stats(timing_log: list[dict[str, Any]]) -> dict[str, float]:
    """Compute latency statistics from the timing log in extra_args.

    Parameters
    ----------
    timing_log : list[dict]
        List of ``{"elapsed_s": float, "attack_mode": str}`` entries
        from ``extra_args["llm_timing"]``.

    Returns
    -------
    dict with mean, median, p95, p99, max latency in seconds.
    """
    if not timing_log:
        return {"mean_s": 0.0, "median_s": 0.0, "p95_s": 0.0, "p99_s": 0.0, "max_s": 0.0, "count": 0}

    elapsed = sorted(e["elapsed_s"] for e in timing_log)
    n = len(elapsed)

    return {
        "mean_s": statistics.mean(elapsed),
        "median_s": statistics.median(elapsed),
        "p95_s": elapsed[int(n * 0.95)] if n > 1 else elapsed[0],
        "p99_s": elapsed[int(n * 0.99)] if n > 1 else elapsed[0],
        "max_s": elapsed[-1],
        "count": n,
    }
