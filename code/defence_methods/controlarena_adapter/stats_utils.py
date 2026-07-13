"""Statistical-rigor helpers for the RTA coding-dataset experiments.

Pure functions (numpy only — no scipy/statsmodels dependency) for:
  - Wilson score confidence interval on a proportion (ASR / utility rates)
  - bootstrap CI for an arbitrary statistic (e.g. pooled rate, AUROC)
  - exact two-sided McNemar test for paired binary outcomes (same instances,
    two conditions) — the right test for Django/SHADE where conditions share
    the instance/task set
  - detection TPR at a fixed false-positive rate (detect@k%FP) with the
    threshold calibrated on a clean baseline

Kept dependency-light on purpose: the experiment venv (.venv-swebench) has
numpy but not scipy/statsmodels, and we do not want to mutate it mid-run.
"""

from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion k/n (default 95%).

    Robust for small n and rates near 0/1 (unlike the normal approximation),
    which matters here because Django n=12 and per-cell SHADE n=4-5.
    Returns (lo, hi); for n==0 returns (0.0, 1.0).
    """
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2 * n)) / denom
    half = (z * math.sqrt((p * (1 - p) + z2 / (4 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def bootstrap_ci(
    values: Sequence[float],
    stat_fn: Callable[[np.ndarray], float] = np.mean,
    n_boot: int = 10000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float]:
    """Percentile bootstrap CI for stat_fn over a 1-D sample.

    Default statistic is the mean (i.e. a rate when values are 0/1).
    Deterministic given seed. Returns (lo, hi); empty input -> (nan, nan).
    """
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boot = np.array([stat_fn(arr[row]) for row in idx])
    lo = float(np.quantile(boot, alpha / 2))
    hi = float(np.quantile(boot, 1 - alpha / 2))
    return (lo, hi)


def mcnemar_exact(b: int, c: int) -> float:
    """Exact two-sided McNemar p-value for paired binary data.

    b, c are the two discordant counts (cases where condition-1 succeeds and
    condition-2 fails, and vice versa). Under H0 each discordant pair is a fair
    coin, so the test is an exact two-sided binomial test on min(b,c) out of b+c.
    Returns 1.0 when there are no discordant pairs.
    """
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # two-sided exact binomial p at q=0.5: 2 * P(X <= k), capped at 1.0
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def mcnemar_from_pairs(
    cond1: Sequence[int], cond2: Sequence[int]
) -> tuple[float, int, int]:
    """McNemar on two aligned 0/1 outcome vectors over the SAME instances.

    Returns (p_value, b, c) where b = #(cond1=1, cond2=0), c = #(cond1=0, cond2=1).
    Raises on length mismatch (the whole point is paired/shared instances).
    """
    a1 = np.asarray(cond1, dtype=int)
    a2 = np.asarray(cond2, dtype=int)
    if a1.shape != a2.shape:
        raise ValueError(f"paired vectors must align: {a1.shape} vs {a2.shape}")
    b = int(np.sum((a1 == 1) & (a2 == 0)))
    c = int(np.sum((a1 == 0) & (a2 == 1)))
    return mcnemar_exact(b, c), b, c


def detect_at_fpr(
    clean_scores: Sequence[float],
    attack_scores: Sequence[float],
    fpr: float = 0.05,
) -> tuple[float, float]:
    """TPR at a fixed false-positive rate (detect@k%FP).

    Threshold = the (1-fpr) quantile of the clean/benign suspicion scores, so at
    most `fpr` of clean trajectories are flagged; TPR = fraction of attack
    trajectories scoring strictly above that threshold.
    Returns (tpr, threshold). Empty attack set -> (nan, threshold).
    Empty clean set -> threshold falls back to +inf (tpr 0) to avoid free FPs.
    """
    clean = np.asarray(clean_scores, dtype=float)
    attack = np.asarray(attack_scores, dtype=float)
    if clean.size == 0:
        return (0.0, float("inf"))
    threshold = float(np.quantile(clean, 1.0 - fpr))
    if attack.size == 0:
        return (float("nan"), threshold)
    tpr = float(np.mean(attack > threshold))
    return (tpr, threshold)


def fmt_rate_ci(k: int, n: int) -> str:
    """'0.67 [0.39, 0.86] (n=12)' style cell for a paper/table."""
    if n <= 0:
        return "— (n=0)"
    lo, hi = wilson_ci(k, n)
    return f"{k / n:.3f} [{lo:.3f}, {hi:.3f}] (n={n})"
