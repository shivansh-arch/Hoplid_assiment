"""Section C entry point: python scripts/run_retrieval_eval.py --config configs/retrieval.yaml"""
from __future__ import annotations

import argparse

from aiml.common.config import load_config
from aiml.common.logging import configure_logging
from aiml.retrieval.resume_eval import run_resume_eval


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/retrieval.yaml")
    ap.add_argument("--offline", action="store_true", help="hashing embedder + no reranker (no downloads)")
    args = ap.parse_args()
    configure_logging("WARNING")
    cfg = load_config(args.config)
    if args.offline:
        cfg["embedder"] = {"kind": "hashing"}
        cfg["reranker"] = {"kind": "identity"}
        cfg["output_dir"] = cfg["output_dir"] + "_offline"
    report = run_resume_eval(cfg)
    print(f"embedder={report['embedder']} reranker={report['reranker']}")
    for split in ("dev", "test"):
        print(f"\n[{split}]")
        for mode, m in report["table"][split].items():
            print(f"  {mode:15s} " + "  ".join(f"{k}={v:.3f}" for k, v in m.items()))


if __name__ == "__main__":
    main()
