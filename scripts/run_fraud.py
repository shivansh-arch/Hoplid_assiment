"""Section A entry point: python scripts/run_fraud.py --config configs/fraud.yaml"""
from __future__ import annotations

import argparse
import json

from aiml.common.config import load_config
from aiml.common.logging import configure_logging
from aiml.fraud.train import run_experiment


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/fraud.yaml")
    args = ap.parse_args()
    configure_logging()
    report = run_experiment(load_config(args.config))
    summary = {
        "source": report["facts"]["source"],
        "fraud_rate": report["facts"]["fraud_rate"],
        "test": {r["model"]: {k: r["test"].get(k) for k in ("pr_auc", "roc_auc", "precision", "recall",
                                                              "accuracy", "cost")} for r in report["results"]},
        "leakage_demo": report["leakage_demo"],
        "ablation": {k: report["ablation"][k] for k in ("bootstrap_delta", "ci95", "adopt")},
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
