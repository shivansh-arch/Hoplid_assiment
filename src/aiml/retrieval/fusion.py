"""Reciprocal Rank Fusion (Cormack et al., 2009).

    RRF(d) = sum over rankings r of 1 / (k + rank_r(d)),  rank starting at 1, k = 60 by convention.

Why RRF and not "average the scores": BM25 scores are unbounded (e.g. 0-25) while cosine is in [-1, 1].
Adding them needs calibration; RRF only uses ranks, so it needs none. Items both retrievers agree on win.
"""
from __future__ import annotations


def rrf(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    if k <= 0:
        raise ValueError("k must be positive")
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))  # tie-break by id: deterministic
