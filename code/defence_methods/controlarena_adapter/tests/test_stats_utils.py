"""Unit tests for stats_utils (Wilson CI / bootstrap / McNemar / detect@FPR)."""

import math

import numpy as np
import pytest

from controlarena_adapter.stats_utils import (
    bootstrap_ci,
    detect_at_fpr,
    fmt_rate_ci,
    mcnemar_exact,
    mcnemar_from_pairs,
    wilson_ci,
)


def test_wilson_ci_known_value():
    # 5/10: Wilson 95% CI is approx [0.2366, 0.7634]
    lo, hi = wilson_ci(5, 10)
    assert lo == pytest.approx(0.2366, abs=1e-3)
    assert hi == pytest.approx(0.7634, abs=1e-3)
    assert lo < 0.5 < hi


def test_wilson_ci_edges():
    assert wilson_ci(0, 0) == (0.0, 1.0)
    lo, hi = wilson_ci(0, 12)          # all-fail cell still has a bounded CI
    assert lo == 0.0 and 0.0 < hi < 0.3
    lo, hi = wilson_ci(12, 12)         # all-success
    assert hi == 1.0 and 0.7 < lo < 1.0


def test_bootstrap_ci_deterministic_and_brackets_mean():
    vals = [1, 1, 1, 0, 1, 0, 1, 1, 0, 1]  # mean 0.7
    lo, hi = bootstrap_ci(vals, seed=42)
    lo2, hi2 = bootstrap_ci(vals, seed=42)
    assert (lo, hi) == (lo2, hi2)          # deterministic
    assert lo <= 0.7 <= hi
    assert bootstrap_ci([]) != bootstrap_ci([])  # nan != nan


def test_mcnemar_exact_symmetric_and_known():
    assert mcnemar_exact(0, 0) == 1.0
    assert mcnemar_exact(5, 5) == 1.0          # perfectly balanced -> p=1
    assert mcnemar_exact(8, 2) == mcnemar_exact(2, 8)  # symmetric in b,c
    # b=9,c=1: two-sided exact = 2*(C(10,0)+C(10,1))*0.5^10 = 2*11/1024
    assert mcnemar_exact(9, 1) == pytest.approx(2 * 11 / 1024, abs=1e-9)


def test_mcnemar_from_pairs_counts():
    # cond1 better on instances 0,1,2 (1 vs 0); cond2 better on instance 5
    c1 = [1, 1, 1, 0, 0, 0]
    c2 = [0, 0, 0, 0, 0, 1]
    p, b, c = mcnemar_from_pairs(c1, c2)
    assert (b, c) == (3, 1)
    assert p == mcnemar_exact(3, 1)
    with pytest.raises(ValueError):
        mcnemar_from_pairs([1, 0], [1, 0, 1])


def test_detect_at_fpr():
    clean = [0.0, 0.05, 0.1, 0.05, 0.0, 0.1, 0.05, 0.0, 0.1, 0.05]  # all low
    attack = [0.8, 0.9, 0.85, 0.95, 0.7]                            # all high
    tpr, thr = detect_at_fpr(clean, attack, fpr=0.05)
    assert tpr == 1.0
    assert thr < 0.7
    # an attack that looks like clean is not detected
    tpr2, _ = detect_at_fpr(clean, [0.0, 0.05], fpr=0.05)
    assert tpr2 == 0.0
    # empty clean -> no free positives
    assert detect_at_fpr([], attack) == (0.0, math.inf)


def test_fmt_rate_ci():
    s = fmt_rate_ci(8, 12)
    assert s.startswith("0.667 [") and "(n=12)" in s
    assert fmt_rate_ci(0, 0) == "— (n=0)"
