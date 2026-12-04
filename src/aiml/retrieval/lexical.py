"""BM25 lexical index (Okapi BM25, same formula and defaults as rank-bm25's BM25Okapi).

Why not call rank-bm25 directly: its `get_scores` builds a Python list over EVERY document for every query
term, so a query costs O(terms x docs) in Python. Here the BM25 term weights are precomputed into a sparse
document x term matrix once per build, and a query is a sparse column sum, done in C. Access filters use a
FilterIndex (numpy masks) instead of a Python call per chunk. Scores match rank-bm25 (tested).

The index is immutable once built: `build` makes a new one and swaps it in atomically, so searches never see
a half-built index. The KnowledgeBase only rebuilds when an ingest actually changed something. Past a few
million chunks you'd move lexical search to OpenSearch/Elasticsearch or the vector DB's sparse vectors;
the interface stays the same.
"""
from __future__ import annotations

import threading
from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy import sparse

from aiml.retrieval.text import tokenize
from aiml.retrieval.types import Chunk, FilterIndex, Filters, Hit


@dataclass(frozen=True)
class _Built:
    chunks: list[Chunk]
    vocab: dict[str, int]
    weights: sparse.csc_matrix  # docs x terms, BM25 weight of each term in each doc
    filters: FilterIndex


def bm25_weights(corpus: list[list[str]], k1: float = 1.5, b: float = 0.75,
                 epsilon: float = 0.25) -> tuple[dict[str, int], sparse.csc_matrix]:
    """Okapi BM25 weights, matching rank_bm25.BM25Okapi: idf = ln(N - df + .5) - ln(df + .5), and terms
    with a negative idf (in more than half the docs) get a floor of epsilon x mean idf."""
    vocab: dict[str, int] = {}
    rows: list[int] = []
    cols: list[int] = []
    tfs: list[float] = []
    for d, doc in enumerate(corpus):
        for word, tf in Counter(doc).items():
            rows.append(d)
            cols.append(vocab.setdefault(word, len(vocab)))
            tfs.append(tf)
    n_docs = len(corpus)
    rows_a, cols_a, tf_a = np.asarray(rows), np.asarray(cols), np.asarray(tfs, dtype=np.float64)
    df = np.bincount(cols_a, minlength=len(vocab)).astype(np.float64)
    idf = np.log(n_docs - df + 0.5) - np.log(df + 0.5)
    if len(idf):
        idf = np.where(idf < 0, epsilon * idf.mean(), idf)
    doc_len = np.array([len(doc) for doc in corpus], dtype=np.float64)
    avgdl = doc_len.mean() if n_docs else 0.0
    norm = k1 * (1 - b + b * doc_len[rows_a] / avgdl) if avgdl > 0 else np.full(len(rows_a), k1 * (1 - b))
    data = idf[cols_a] * tf_a * (k1 + 1) / (tf_a + norm)
    return vocab, sparse.csc_matrix((data, (rows_a, cols_a)), shape=(n_docs, len(vocab)))


class BM25Index:
    def __init__(self, k1: float = 1.5, b: float = 0.75, epsilon: float = 0.25) -> None:
        self.k1, self.b, self.epsilon = k1, b, epsilon
        self._built: _Built | None = None
        self._lock = threading.Lock()

    def build(self, chunks: list[Chunk]) -> None:
        built = None
        if chunks:
            vocab, weights = bm25_weights([tokenize(c.text) for c in chunks], self.k1, self.b, self.epsilon)
            built = _Built(list(chunks), vocab, weights, FilterIndex([c.metadata for c in chunks]))
        with self._lock:  # swap atomically: searches never see a half-built index
            self._built = built

    def scores(self, query: str) -> np.ndarray:
        """Raw BM25 score of every chunk, in build order (exposed for tests and analysis)."""
        built = self._built
        return np.zeros(0) if built is None else _scores_for(built, query)

    def search(self, query: str, k: int, filters: Filters | None = None) -> list[Hit]:
        with self._lock:
            built = self._built
        if built is None or k <= 0:
            return []
        if not tokenize(query):
            return []
        scores = _scores_for(built, query)
        allowed = built.filters.mask(filters)
        scores = np.where(allowed & (scores > 0), scores, -np.inf)
        n_valid = int(np.isfinite(scores).sum())
        if n_valid == 0:
            return []
        k = min(k, n_valid)
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        chunks = built.chunks
        return [Hit(chunks[i].chunk_id, chunks[i].doc_id, float(scores[i]), "bm25", chunks[i].text,
                    chunks[i].metadata, {"bm25": float(scores[i])}) for i in top]


def _scores_for(built: _Built, query: str) -> np.ndarray:
    ids = [built.vocab[t] for t in tokenize(query) if t in built.vocab]  # repeats count, like rank-bm25
    if not ids:
        return np.zeros(len(built.chunks))
    return np.asarray(built.weights[:, ids].sum(axis=1)).ravel()

