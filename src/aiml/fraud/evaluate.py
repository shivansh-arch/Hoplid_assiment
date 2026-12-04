"""Metrics, cost-based threshold selection and a paired cluster bootstrap.

Cost model (an explicit ASSUMPTION, configurable):
    missed fraud (FN) costs the transaction amount; a false alert (FP) costs a fixed review cost c_fp.
    Cost(t) = sum(amt_i for missed frauds) + c_fp * #FP(t);  t* = argmin_t Cost(t) on VALIDATION, then frozen.
"""
from __future__ import annotations

from collections.abc import Callable

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

FLAG_NOTHING = float("inf")


def expected_cost(y_true, y_pred, amounts, cost_fp: float) -> float:
    y_true, y_pred, amounts = np.asarray(y_true), np.asarray(y_pred).astype(bool), np.asarray(amounts, float)
    missed = amounts[(y_true == 1) & ~y_pred].sum()
    false_alerts = int(((y_true == 0) & y_pred).sum())
    return float(missed + cost_fp * false_alerts)


def pick_threshold(y_true, scores, amounts, cost_fp: float) -> float:
    """Exact minimiser of Cost(t) over all distinct score cut-points, in O(n log n).

    Sort scores descending; flagging the top-i rows costs  F - caught_amt[i] + c_fp * fp[i],
    where F is the total fraud amount. Only the last row of each tie group is a valid cut.
    Returns a threshold t: flag iff score >= t. Returns +inf when flagging nothing is cheapest.
    """
    y = np.asarray(y_true)
    s = np.asarray(scores, float)
    amt = np.asarray(amounts, float)
    if len(s) == 0:
        return FLAG_NOTHING
    order = np.argsort(-s, kind="mergesort")
    s_sorted, y_sorted, a_sorted = s[order], y[order], amt[order]
    total_fraud_amt = float(a_sorted[y_sorted == 1].sum())
    caught = np.cumsum(np.where(y_sorted == 1, a_sorted, 0.0))
    fp = np.cumsum(y_sorted == 0)
    costs = total_fraud_amt - caught + cost_fp * fp
    valid = np.r_[s_sorted[1:] != s_sorted[:-1], True]  # end of each tie group
    costs = np.where(valid, costs, np.inf)
    best = int(np.argmin(costs))
    if total_fraud_amt <= costs[best]:  # flag-nothing is at least as cheap -> prefer fewer alerts
        return FLAG_NOTHING
    return float(s_sorted[best])


def metrics_at_threshold(y_true, scores, amounts, threshold: float, cost_fp: float) -> dict:
    y = np.asarray(y_true)
    s = np.asarray(scores, float)
    amt = np.asarray(amounts, float)
    pred = s >= threshold
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    tn = int((~pred & (y == 0)).sum())
    fraud_amt = amt[y == 1].sum()
    out = {
        "threshold": None if threshold == FLAG_NOTHING else float(threshold),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "accuracy": (tp + tn) / len(y) if len(y) else 0.0,
        "amount_recall": float(amt[pred & (y == 1)].sum() / fraud_amt) if fraud_amt else 0.0,
        "alerts_per_1k": 1000.0 * pred.mean() if len(y) else 0.0,
        "cost": expected_cost(y, pred, amt, cost_fp),
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
    }
    return out


def ranking_metrics(y_true, scores) -> dict:
    y, s = np.asarray(y_true), np.asarray(scores, float)
    if y.min() == y.max():
        return {"pr_auc": float("nan"), "roc_auc": float("nan"), "brier": float("nan")}
    return {
        "pr_auc": float(average_precision_score(y, s)),
        "roc_auc": float(roc_auc_score(y, s)),
        "brier": float(brier_score_loss(y, np.clip(s, 0, 1))),
    }


def paired_cluster_bootstrap(y, s_a, s_b, groups, metric: Callable = average_precision_score,
                             n_boot: int = 1000, seed: int = 0) -> tuple[float, float, float]:
    """Delta = metric(B) - metric(A) with a 95% CI from resampling GROUPS (accounts), not rows.

    Rows from one account are correlated; resampling rows would pretend we have more independent evidence
    than we do and give a CI that is too narrow. Both models are scored on the same resample (paired).
    """
    y, s_a, s_b = np.asarray(y), np.asarray(s_a, float), np.asarray(s_b, float)
    observed = float(metric(y, s_b) - metric(y, s_a))
    _, inverse = np.unique(np.asarray(groups), return_inverse=True)
    order = np.argsort(inverse, kind="mergesort")
    bounds = np.cumsum(np.bincount(inverse))[:-1]
    members = np.split(order, bounds)  # row indices per group
    rng = np.random.default_rng(seed)
    deltas = []
    for _ in range(n_boot):
        picked = rng.integers(0, len(members), len(members))
        idx = np.concatenate([members[g] for g in picked])
        yb = y[idx]
        if yb.min() == yb.max():  # metric undefined without both classes
            continue
        deltas.append(metric(yb, s_b[idx]) - metric(yb, s_a[idx]))
    if not deltas:
        return observed, float("nan"), float("nan")
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return observed, float(lo), float(hi)
