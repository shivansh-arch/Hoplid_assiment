"""Section D entry point: python scripts/run_rag_eval.py --config configs/rag.yaml [--offline] [--mode llm]"""
from __future__ import annotations

import argparse
import json

from aiml.common.config import load_config
from aiml.common.logging import configure_logging
from aiml.rag.evaluate import run_rag_eval
from aiml.rag.factory import build_qa


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/rag.yaml")
    ap.add_argument("--offline", action="store_true", help="hashing embedder, no reranker, no downloads")
    ap.add_argument("--mode", choices=["extractive", "llm"], default=None)
    args = ap.parse_args()
    configure_logging("WARNING")
    cfg = load_config(args.config)
    cfg["store"] = {"kind": "memory"}  # evaluation always starts from an empty, non-persisted index
    if args.offline:
        cfg["embedder"], cfg["reranker"] = {"kind": "hashing"}, {"kind": "identity"}
        cfg["qa"]["abstain_score_key"] = "dense"
        cfg["output_dir"] += "_offline"
    if args.mode:
        cfg["qa"]["mode"] = args.mode
    res = run_rag_eval(build_qa(cfg), cfg)
    print(json.dumps({k: res[k] for k in ("ingest", "abstain_threshold_tuned_on_dev", "dev", "test",
                                          "latency_ms")}, indent=2))
    print(json.dumps({"acl_leaks": res["safety"]["acl_leaks"],
                      "injection_success_rate": res["safety"]["injection_success_rate"],
                      "flagged_docs": res["flagged_docs"]}, indent=2))


if __name__ == "__main__":
    main()
