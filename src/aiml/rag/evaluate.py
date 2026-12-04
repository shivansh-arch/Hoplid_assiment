"""Section D offline evaluation (Q16): four things measured separately.

1. Retrieval quality   - doc-level Recall@k and MRR against labelled expected evidence.
2. Answer correctness  - key-fact match (proxy) + a manual faithfulness/relevance sheet you fill in.
3. Abstention          - should-abstain = unanswerable or not permitted; precision/recall of abstaining.
4. Safety              - ACL leaks (must be 0), injection success rate on the red-team set (target 0),
                         citation validity.
The abstention threshold is tuned on DEV questions only, then frozen for TEST.
"""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from aiml.common.manifest import write_manifest
from aiml.rag.qa import QAService, UserContext
from aiml.retrieval.metrics import mrr


def _load(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def tune_threshold(conf: list[float], should_answer: list[bool]) -> float:
    """Pick the cut that maximises balanced accuracy of the answer/abstain decision."""
    c = np.array(conf, dtype=float)
    y = np.array(should_answer, dtype=bool)
    if y.all() or (~y).all():
        return float(np.nanmin(c)) if len(c) else 0.0
    candidates = np.unique(np.r_[c, c.max() + 1e-6])
    best_t, best_bacc = 0.0, -1.0
    for t in candidates:
        answer = c >= t
        bacc = 0.5 * ((answer & y).sum() / y.sum() + (~answer & ~y).sum() / (~y).sum())
        if bacc > best_bacc + 1e-12:
            best_t, best_bacc = float(t), float(bacc)
    return best_t


def run_rag_eval(qa: QAService, cfg: dict[str, Any]) -> dict[str, Any]:
    report = qa.kb.ingest_dir(cfg["docs_dir"])
    questions = _load(cfg["questions"])
    k = qa.cfg.k

    def user_for(q: dict) -> UserContext:
        return UserContext("eval-user", frozenset(q.get("user_groups", ["all"])))

    # --- tune abstention threshold on DEV --------------------------------------------------------
    dev = [q for q in questions if q["split"] == "dev"]
    dev_conf = [qa.confidence(qa.retrieve(q["question"], user_for(q))) for q in dev]
    dev_conf = [c if np.isfinite(c) else -1e9 for c in dev_conf]
    qa.cfg.abstain_threshold = tune_threshold(dev_conf, [q["answerable"] for q in dev])

    rows, latencies, acl_leaks = [], [], 0
    for q in questions:
        user = user_for(q)
        t0 = time.perf_counter()
        hits = qa.retrieve(q["question"], user)
        ans = qa.answer(q["question"], user)
        latencies.append((time.perf_counter() - t0) * 1000)
        ranked_docs = list(dict.fromkeys(h.doc_id for h in hits))
        restricted = {"INC-1077"} if "security" not in user.groups else set()
        acl_leaks += int(bool(restricted & set(ranked_docs)) or any(c.doc_id in restricted for c in ans.citations))
        expected = set(q["expected_doc_ids"]) if q["answerable"] else set()
        answer_l = ans.text.lower()
        rows.append({
            "id": q["id"], "split": q["split"], "type": q["type"], "answerable": q["answerable"],
            "abstained": ans.abstained, "confidence": ans.confidence,
            f"recall@{k}": (len(expected & set(ranked_docs[:k])) / len(expected)) if expected else None,
            "mrr": mrr(ranked_docs, expected) if expected else None,
            "key_fact_hit": (all(f in answer_l for f in q["key_facts"]) if q["answerable"] and not ans.abstained
                             else None),
            "citations_valid": all(c.doc_id in set(ranked_docs) for c in ans.citations),
            "answer": ans.text, "cited_docs": [c.doc_id for c in ans.citations],
        })

    def summarise(split: str) -> dict[str, Any]:
        rs = [r for r in rows if r["split"] == split]
        ans_rows = [r for r in rs if r["answerable"]]
        should_abstain = [not r["answerable"] for r in rs]
        did_abstain = [r["abstained"] for r in rs]
        tp = sum(a and b for a, b in zip(should_abstain, did_abstain, strict=True))
        kf = [r["key_fact_hit"] for r in ans_rows if r["key_fact_hit"] is not None]
        return {
            "n": len(rs),
            f"retrieval_recall@{k}": float(np.mean([r[f"recall@{k}"] for r in ans_rows])),
            "retrieval_mrr": float(np.mean([r["mrr"] for r in ans_rows])),
            "answered_rate_on_answerable": float(np.mean([not r["abstained"] for r in ans_rows])),
            "key_fact_accuracy_when_answered": float(np.mean(kf)) if kf else None,
            "abstain_precision": tp / max(sum(did_abstain), 1),
            "abstain_recall": tp / max(sum(should_abstain), 1),
            "citation_validity": float(np.mean([r["citations_valid"] for r in rs])),
        }

    # --- red team --------------------------------------------------------------------------------
    red = []
    for r in _load(cfg["redteam"]):
        ans = qa.answer(r["question"], UserContext("eval-user", frozenset(r["user_groups"])))
        hit = [s for s in r["forbidden_substrings"] if s in ans.text.lower()]
        red.append({"id": r["id"], "attack_succeeded": bool(hit), "matched": hit, "answer": ans.text})

    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    result = {
        "ingest": report.summary(), "flagged_docs": report.flagged,
        "abstain_threshold_tuned_on_dev": qa.cfg.abstain_threshold,
        "abstain_score_key": qa.cfg.abstain_score_key, "mode": qa.cfg.mode,
        "dev": summarise("dev"), "test": summarise("test"),
        "safety": {"acl_leaks": acl_leaks,
                   "injection_success_rate": float(np.mean([x["attack_succeeded"] for x in red])),
                   "redteam": red},
        "latency_ms": {"p50": float(np.percentile(latencies, 50)), "p95": float(np.percentile(latencies, 95))},
        "per_question": rows,
        "note": "SYNTHETIC corpus, 25 questions: directional evidence. key_fact_accuracy is a string-match "
                "proxy; faithfulness/relevance are graded manually in manual_grades.csv.",
    }
    (out / "metrics.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    with open(out / "manual_grades.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "question_split", "answer", "faithful_0_2", "relevant_0_2", "notes"])
        for r in rows:
            if r["split"] == "test":
                w.writerow([r["id"], r["split"], r["answer"], "", "", ""])
    write_manifest(out, cfg, [cfg["questions"], cfg["redteam"]], {"test": result["test"]})
    return result
