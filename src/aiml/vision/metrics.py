"""Defect-detection metrics. Positive = defective.

Operating point: choose the threshold on VALIDATION so the false-reject rate (good parts flagged as defective)
stays under a budget, then report defect recall on TEST at that frozen threshold. A missed defect that ships
costs far more than re-inspecting a good part, so recall is the number we optimise within the FRR budget.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix


def threshold_for_frr(y_true, scores, max_frr: float) -> float:
    y, s = np.asarray(y_true), np.asarray(scores, float)
    good = np.sort(s[y == 0])
    if len(good) == 0:
        return 0.5
    # flag iff score >= t; FRR = share of good parts with score >= t. Take the (1 - max_frr) quantile.
    k = int(np.floor(len(good) * (1 - max_frr)))
    return float(good[min(k, len(good) - 1)]) + 1e-9


def defect_metrics(y_true, scores, threshold: float) -> dict:
    y, s = np.asarray(y_true), np.asarray(scores, float)
    pred = (s >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "defect_recall": tp / max(tp + fn, 1),
        "false_reject_rate": fp / max(fp + tn, 1),
        "precision": tp / max(tp + fp, 1),
        "accuracy": (tp + tn) / len(y),
        "pr_auc_defect": float(average_precision_score(y, s)),
        "confusion": {"tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)},
        "test_defect_share": float(y.mean()),
    }
