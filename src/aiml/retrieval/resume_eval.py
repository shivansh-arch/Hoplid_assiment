"""Section C offline evaluation: BM25 vs dense vs hybrid (RRF) vs hybrid + cross-encoder rerank.

Unit of ranking = CANDIDATE (resume), not chunk: chunk hits are aggregated with max per resume.
Tuning happens on dev JDs only; the table reported is on test JDs.
"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from aiml.common.manifest import write_manifest
from aiml.retrieval.chunking import chunk_markdown
from aiml.retrieval.embed import build_embedder
from aiml.retrieval.hybrid import HybridRetriever
from aiml.retrieval.lexical import BM25Index
from aiml.retrieval.metrics import aggregate_to_docs, mrr, ndcg_at_k, recall_at_k
from aiml.retrieval.rerank import build_reranker
from aiml.retrieval.text import redact_pii
from aiml.retrieval.vectorstore import InMemoryVectorStore

MODES = ["bm25", "dense", "hybrid", "hybrid_rerank"]


def load_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_qrels(path: str | Path) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = defaultdict(dict)
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            qrels[row["jd_id"]][row["resume_id"]] = int(row["grade"])
    return qrels


def build_index(resumes: list[dict], embedder, reranker, cfg: dict) -> HybridRetriever:
    chunks = []
    for r in resumes:
        clean = redact_pii(r["text"])  # PII stripped BEFORE embedding/indexing
        chunks += chunk_markdown(r["resume_id"], clean, title=r["resume_id"], base_metadata={"kind": "resume"},
                                 max_chars=int(cfg["chunk_max_chars"]))
    store = InMemoryVectorStore(embedder.dim)
    store.upsert(chunks, embedder.embed_documents([c.text for c in chunks]))
    bm25 = BM25Index()
    bm25.build(chunks)
    return HybridRetriever(store, bm25, embedder, reranker, k_lexical=int(cfg["k_chunks"]),
                           k_dense=int(cfg["k_chunks"]), rrf_k=int(cfg["rrf_k"]))


def rank_candidates(retriever: HybridRetriever, query: str, mode: str, cfg: dict) -> list[str]:
    hits = retriever.search(query, k=int(cfg["k_chunks"]), mode=mode, rerank_top=int(cfg["rerank_top"]))
    return [h.doc_id for h in aggregate_to_docs(hits, how=cfg.get("aggregate", "max"))]


def run_resume_eval(cfg: dict[str, Any]) -> dict[str, Any]:
    resumes = load_jsonl(cfg["resumes"])
    jds = load_jsonl(cfg["jds"])
    qrels = load_qrels(cfg["qrels"])
    embedder = build_embedder(cfg["embedder"]["kind"], cfg["embedder"].get("model"))
    reranker = build_reranker(cfg["reranker"]["kind"], cfg["reranker"].get("model"))
    retriever = build_index(resumes, embedder, reranker, cfg)
    k = int(cfg["k"])

    per_query: list[dict] = []
    for jd in jds:
        grades = qrels[jd["jd_id"]]
        relevant = {rid for rid, g in grades.items() if g >= 1}
        for mode in MODES:
            ranked = rank_candidates(retriever, jd["text"], mode, cfg)
            per_query.append({
                "jd_id": jd["jd_id"], "split": jd["split"], "mode": mode,
                f"ndcg@{k}": ndcg_at_k(ranked, grades, k),
                f"recall@{2 * k}": recall_at_k(ranked, relevant, 2 * k),
                "mrr": mrr(ranked, {rid for rid, g in grades.items() if g == 2}),
                "top5": ranked[:5],
            })

    table: dict[str, dict[str, dict[str, float]]] = {}
    for split in ("dev", "test"):
        table[split] = {}
        for mode in MODES:
            rows = [q for q in per_query if q["split"] == split and q["mode"] == mode]
            table[split][mode] = {m: float(np.nanmean([r[m] for r in rows]))
                                  for m in (f"ndcg@{k}", f"recall@{2 * k}", "mrr")}

    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    report = {"embedder": embedder.name, "reranker": reranker.name, "n_resumes": len(resumes),
              "n_jds": len(jds), "table": table, "per_query": per_query,
              "note": "SYNTHETIC corpus; 5 test queries -> directional evidence only, not significance."}
    (out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with open(out / "table.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["split", "mode", *table["test"]["bm25"].keys()])
        for split, modes in table.items():
            for mode, metrics in modes.items():
                w.writerow([split, mode, *(f"{v:.3f}" for v in metrics.values())])
    write_manifest(out, cfg, [cfg["resumes"], cfg["jds"], cfg["qrels"]], {"test": table["test"]})
    return report
