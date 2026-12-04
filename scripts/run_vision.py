"""Section B entry point (GPU recommended: Colab/Kaggle):
    python scripts/run_vision.py --config configs/vision.yaml
    python -m aiml.vision.latency            # Q8 latency/size comparison (CPU)
"""
from __future__ import annotations

import argparse
import json

from aiml.common.config import load_config
from aiml.common.logging import configure_logging
from aiml.vision.train import run_vision


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/vision.yaml")
    args = ap.parse_args()
    configure_logging("WARNING")
    r = run_vision(load_config(args.config))
    print(json.dumps({k: r[k] for k in ("device", "counts", "hog_baseline", "cnn")}, indent=2))
    if "near_duplicate_audit" in r:
        print("near-duplicates train/test:", r["near_duplicate_audit"]["near_duplicates"])


if __name__ == "__main__":
    main()
