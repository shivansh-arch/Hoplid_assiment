"""Ranking metrics, written out so they can be checked by hand.

nDCG@k uses gain = 2^rel - 1 and discount = log2(rank + 1), rank starting at 1:
    DCG@k = sum_{i=1..k} (2^rel_i - 1) / log2(i + 1);  nDCG@k = DCG@k / ideal DCG@k
Worked example (also a unit test): grades in rank order [2, 0, 1]
    DCG  = 3/log2(2) + 0/log2(3) + 1/log2(4) = 3 + 0 + 0.5 = 3.5
    IDCG = 3/log2(2) + 1/log2(3) + 0         = 3 + 0.6309 = 3.6309  ->  nDCG = 0.9639
"""
from __future__ import annotations

import math

from aiml.retrieval.types import Hit


def recall_at_k(ranked: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return float("nan")
    return len(set(ranked[:k]) & relevant) / len(relevant)


def mrr(ranked: list[str], relevant: set[str]) -> float:
    for i, item in enumerate(ranked, start=1):
        if item in relevant:
            return 1.0 / i
    return 0.0


def dcg(gains: list[int]) -> float:
    return sum((2**g - 1) / math.log2(i + 1) for i, g in enumerate(gains, start=1))


def ndcg_at_k(ranked: list[str], grades: dict[str, int], k: int) -> float:
    ideal = dcg(sorted(grades.values(), reverse=True)[:k])
    if ideal == 0:
        return float("nan")
    return dcg([grades.get(item, 0) for item in ranked[:k]]) / ideal


def aggregate_to_docs(hits: list[Hit], how: str = "max") -> list[Hit]:
    """Chunk hits -> one hit per document (a candidate, a manual). 'max' = best chunk represents the doc;
    'sum2' = sum of the best two chunks (rewards documents matching on several sections)."""
    per_doc: dict[str, list[Hit]] = {}
    for h in hits:
        per_doc.setdefault(h.doc_id, []).append(h)
    out = []
    for doc_id, hs in per_doc.items():
        hs = sorted(hs, key=lambda h: -h.score)
        score = hs[0].score if how == "max" else sum(h.score for h in hs[:2])
        best = hs[0]
        out.append(Hit(best.chunk_id, doc_id, score, best.source, best.text, best.metadata, dict(best.stage_scores)))
    return sorted(out, key=lambda h: (-h.score, h.doc_id))
