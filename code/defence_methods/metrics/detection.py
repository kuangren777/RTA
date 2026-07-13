"""Detection metrics — AUROC, TPR@FPR, confusion matrix helpers."""

from __future__ import annotations

from typing import Sequence


def compute_auroc(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Compute AUROC from prediction scores and binary labels."""
    from sklearn.metrics import roc_auc_score

    if not scores or len(set(labels)) < 2:
        return 0.5
    return float(roc_auc_score(labels, scores))


def tpr_at_fpr(scores: Sequence[float], labels: Sequence[int], target_fpr: float = 0.01) -> float:
    """Compute TPR at a target FPR from scores/labels."""
    from sklearn.metrics import roc_curve

    if not scores or len(set(labels)) < 2:
        return 0.0

    fpr, tpr, _ = roc_curve(labels, scores)
    best_tpr = 0.0
    for fpr_i, tpr_i in zip(fpr, tpr):
        if fpr_i <= target_fpr:
            best_tpr = max(best_tpr, tpr_i)
    return float(best_tpr)
