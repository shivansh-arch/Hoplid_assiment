"""Section A experiment, end to end. Run via `make fraud` (scripts/run_fraud.py).

Steps
 1. Load + clean data, record dataset facts (target definition, rows, accounts, class balance).
 2. Point-in-time + row features (safe to compute before splitting because every row only looks back).
 3. Out-of-time split with an embargo gap; report account overlap.
 4. Models: always-legit dummy, logistic regression baseline, XGBoost. Each model's threshold is chosen on
    VALIDATION by expected cost and frozen before touching TEST.
 5. Leakage demo: the same XGBoost trained/evaluated on a random row split.
 6. Ablation (Q4): XGBoost with vs without velocity features over several seeds, plus a paired bootstrap
    that resamples accounts.
 7. Save metrics, plots, the deployable model artifact and a run manifest.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from aiml.common.manifest import write_manifest
from aiml.common.seed import seed_everything
from aiml.fraud.data import TARGET, dataset_facts, load_transactions
from aiml.fraud.evaluate import (
    metrics_at_threshold,
    paired_cluster_bootstrap,
    pick_threshold,
    ranking_metrics,
)
from aiml.fraud.features import ALL_NUMERIC, ROW_NUMERIC, build_feature_frame, encode_for_trees
from aiml.fraud.model import FraudModel, FraudModelMeta
from aiml.fraud.split import account_overlap, random_split, time_split

log = logging.getLogger(__name__)


def make_logreg_pipeline(numeric: list[str]) -> Pipeline:
    """Preprocessing lives INSIDE the pipeline, so .fit(train) learns scaler/encoder stats from train only."""
    prep = ColumnTransformer([
        ("num", StandardScaler(), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["category"]),
    ])
    clf = LogisticRegression(class_weight="balanced", max_iter=2000)
    return Pipeline([("prep", prep), ("clf", clf)])


def fit_xgb(train: pd.DataFrame, val: pd.DataFrame, numeric: list[str], categories: list[str],
            params: dict[str, Any], seed: int) -> xgb.XGBClassifier:
    x_tr = encode_for_trees(train, numeric, categories)
    x_va = encode_for_trees(val, numeric, categories)
    y_tr, y_va = train[TARGET].to_numpy(), val[TARGET].to_numpy()
    pos = max(int(y_tr.sum()), 1)
    clf = xgb.XGBClassifier(
        **params,
        scale_pos_weight=(len(y_tr) - pos) / pos,  # reweight the rare class instead of resampling
        eval_metric="aucpr",
        tree_method="hist",
        random_state=seed,
        n_jobs=-1,
    )
    clf.fit(x_tr, y_tr, eval_set=[(x_va, y_va)], verbose=False)  # early stopping on VAL PR-AUC
    return clf


def _evaluate(name: str, val: pd.DataFrame, test: pd.DataFrame, s_val: np.ndarray, s_test: np.ndarray,
              cost_fp: float) -> dict:
    thr = pick_threshold(val[TARGET], s_val, val["amt"], cost_fp)  # chosen on VAL only
    return {
        "model": name,
        "val": ranking_metrics(val[TARGET], s_val),
        "test": {**ranking_metrics(test[TARGET], s_test),
                 **metrics_at_threshold(test[TARGET], s_test, test["amt"], thr, cost_fp)},
    }


def _plot(out: Path, test: pd.DataFrame, scores: dict[str, np.ndarray], val: pd.DataFrame,
          s_val_xgb: np.ndarray, cost_fp: float) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve

    fig, ax = plt.subplots(figsize=(6, 4.5))
    for name, s in scores.items():
        p, r, _ = precision_recall_curve(test[TARGET], s)
        ax.plot(r, p, label=f"{name} (AP={average_precision_score(test[TARGET], s):.3f})")
    ax.set(xlabel="Recall", ylabel="Precision", title="Precision-recall on TEST (out-of-time)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "pr_curve.png", dpi=130)
    plt.close(fig)

    thresholds = np.quantile(s_val_xgb, np.linspace(0.5, 0.9995, 200))
    y, amt = val[TARGET].to_numpy(), val["amt"].to_numpy()
    costs = [amt[(y == 1) & (s_val_xgb < t)].sum() + cost_fp * ((y == 0) & (s_val_xgb >= t)).sum()
             for t in thresholds]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(thresholds, costs)
    ax.set(xlabel="Threshold (XGBoost score)", ylabel="Expected cost on VAL",
           title=f"Cost curve (FN = amount, FP = {cost_fp})")
    fig.tight_layout()
    fig.savefig(out / "cost_curve.png", dpi=130)
    plt.close(fig)


def run_experiment(cfg: dict[str, Any]) -> dict[str, Any]:
    seed = int(cfg.get("seed", 0))
    seed_everything(seed)
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    cost_fp = float(cfg["cost_fp"])

    raw, source = load_transactions(cfg["data"].get("paths"), cfg["data"].get("synthetic"))
    frac = float(cfg["data"].get("sample_accounts_frac", 1.0))
    if frac < 1.0:  # subsample WHOLE accounts, never rows inside an account (would break velocity features)
        rng = np.random.default_rng(seed)
        accts = raw["cc_num"].unique()
        keep = rng.choice(accts, max(1, int(len(accts) * frac)), replace=False)
        raw = raw[raw["cc_num"].isin(keep)]
    facts = dataset_facts(raw, source)
    log.info("dataset", extra=facts)

    feats = build_feature_frame(raw)
    sp = cfg["split"]
    train, val, test = time_split(feats, "ts", sp["val_start"], sp["test_start"], int(sp["embargo_days"]))
    facts["splits"] = {
        name: {"rows": len(d), "fraud_rate": float(d[TARGET].mean()),
               "from": str(d["ts"].min()), "to": str(d["ts"].max())}
        for name, d in (("train", train), ("val", val), ("test", test))
    }
    facts["account_overlap_train_test"] = account_overlap(train, test)
    categories = sorted(train["category"].unique().tolist())
    params = dict(cfg["xgboost"])

    # --- Models -------------------------------------------------------------------------------------
    results = []
    prior = float(train[TARGET].mean())
    results.append(_evaluate("dummy_always_legit", val, test, np.full(len(val), prior),
                             np.full(len(test), prior), cost_fp))
    # Dummy should flag nothing: show accuracy paradox explicitly with threshold > prior.
    results[-1]["test"].update(metrics_at_threshold(test[TARGET], np.full(len(test), prior), test["amt"],
                                                    float("inf"), cost_fp))

    lr = make_logreg_pipeline(ALL_NUMERIC).fit(train, train[TARGET])
    s_val_lr, s_test_lr = lr.predict_proba(val)[:, 1], lr.predict_proba(test)[:, 1]
    results.append(_evaluate("logistic_regression", val, test, s_val_lr, s_test_lr, cost_fp))

    xgb_full = fit_xgb(train, val, ALL_NUMERIC, categories, params, seed)
    s_val_x = xgb_full.predict_proba(encode_for_trees(val, ALL_NUMERIC, categories))[:, 1]
    s_test_x = xgb_full.predict_proba(encode_for_trees(test, ALL_NUMERIC, categories))[:, 1]
    xgb_res = _evaluate("xgboost", val, test, s_val_x, s_test_x, cost_fp)
    results.append(xgb_res)

    # --- Leakage demo: random row split --------------------------------------------------------------
    r_tr, r_va, r_te = random_split(feats, 0.15, 0.2, seed)
    xgb_rand = fit_xgb(r_tr, r_va, ALL_NUMERIC, categories, params, seed)
    s_rand = xgb_rand.predict_proba(encode_for_trees(r_te, ALL_NUMERIC, categories))[:, 1]
    leakage = {
        "pr_auc_random_split": float(average_precision_score(r_te[TARGET], s_rand)),
        "pr_auc_time_split": xgb_res["test"]["pr_auc"],
    }
    leakage["inflation"] = leakage["pr_auc_random_split"] - leakage["pr_auc_time_split"]

    # --- Ablation (Q4): does adding velocity features genuinely help? ------------------------------
    abl = cfg["ablation"]
    seeds = list(range(seed, seed + int(abl["n_seeds"])))
    ap_base, ap_full, first = [], [], None
    for s in seeds:
        m_base = fit_xgb(train, val, ROW_NUMERIC, categories, params, s)
        m_full = xgb_full if s == seed else fit_xgb(train, val, ALL_NUMERIC, categories, params, s)
        sb = m_base.predict_proba(encode_for_trees(test, ROW_NUMERIC, categories))[:, 1]
        sf = m_full.predict_proba(encode_for_trees(test, ALL_NUMERIC, categories))[:, 1]
        ap_base.append(average_precision_score(test[TARGET], sb))
        ap_full.append(average_precision_score(test[TARGET], sf))
        if first is None:
            first = (sb, sf)
    delta, lo, hi = paired_cluster_bootstrap(test[TARGET].to_numpy(), first[0], first[1],
                                             test["cc_num"].to_numpy(), n_boot=int(abl["n_boot"]), seed=seed)
    ablation = {
        "question": "Do point-in-time velocity features improve test PR-AUC?",
        "decision_rule": "adopt if the 95% account-level bootstrap CI of delta excludes 0",
        "seeds": seeds,
        "pr_auc_row_features_only": {"mean": float(np.mean(ap_base)), "std": float(np.std(ap_base))},
        "pr_auc_with_velocity": {"mean": float(np.mean(ap_full)), "std": float(np.std(ap_full))},
        "bootstrap_delta": delta, "ci95": [lo, hi], "n_boot": int(abl["n_boot"]),
        "adopt": bool(lo > 0),
    }

    # --- Save -----------------------------------------------------------------------------------------
    _plot(out, test, {"logistic_regression": s_test_lr, "xgboost": s_test_x}, val, s_val_x, cost_fp)
    thr = xgb_res["test"]["threshold"]
    meta = FraudModelMeta(version=cfg.get("model_version", "fraud-xgb-1"), numeric_features=ALL_NUMERIC,
                          categories=categories, threshold=thr, cost_fp=cost_fp, data_source=source,
                          metrics={"test_pr_auc": xgb_res["test"]["pr_auc"]})
    FraudModel.from_classifier(xgb_full, meta).save(cfg["model_dir"])

    report = {"facts": facts, "results": results, "leakage_demo": leakage, "ablation": ablation,
              "assumptions": {"cost_fp": cost_fp, "fn_cost": "transaction amount",
                              "embargo_days": sp["embargo_days"]}}
    (out / "metrics.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    write_manifest(out, cfg, cfg["data"].get("paths") or [],
                   {"xgboost_test_pr_auc": xgb_res["test"]["pr_auc"], "source": source})
    return report
