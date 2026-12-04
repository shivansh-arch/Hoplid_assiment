"""Hybrid retriever: BM25 + dense in parallel -> RRF -> optional cross-encoder rerank."""
from __future__ import annotations

from aiml.retrieval.embed import Embedder
from aiml.retrieval.fusion import rrf
from aiml.retrieval.lexical import BM25Index
from aiml.retrieval.rerank import IdentityReranker, Reranker
from aiml.retrieval.types import Filters, Hit
from aiml.retrieval.vectorstore import VectorStore


class HybridRetriever:
    def __init__(self, store: VectorStore, bm25: BM25Index, embedder: Embedder,
                 reranker: Reranker | None = None, k_lexical: int = 30, k_dense: int = 30, rrf_k: int = 60):
        self.store, self.bm25, self.embedder = store, bm25, embedder
        self.reranker = reranker or IdentityReranker()
        self.k_lexical, self.k_dense, self.rrf_k = k_lexical, k_dense, rrf_k

    def search(self, query: str, k: int = 10, filters: Filters | None = None, mode: str = "hybrid",
               rerank_top: int = 20) -> list[Hit]:
        """mode: "bm25" | "dense" | "hybrid" | "hybrid_rerank" (the last two are what C compares)."""
        lexical = self.bm25.search(query, self.k_lexical, filters) if mode != "dense" else []
        dense = self.store.search(self.embedder.embed_query(query), self.k_dense, filters) if mode != "bm25" else []
        if mode == "bm25":
            return lexical[:k]
        if mode == "dense":
            return dense[:k]
        by_id: dict[str, Hit] = {}
        for h in lexical + dense:
            if h.chunk_id in by_id:
                by_id[h.chunk_id].stage_scores.update(h.stage_scores)
            else:
                by_id[h.chunk_id] = h
        fused = []
        for cid, score in rrf([[h.chunk_id for h in lexical], [h.chunk_id for h in dense]], self.rrf_k):
            h = by_id[cid]
            h.score, h.source = score, "rrf"
            h.stage_scores["rrf"] = score
            fused.append(h)
        if mode == "hybrid_rerank":
            return self.reranker.rerank(query, fused[:rerank_top], top_n=k)
        return fused[:k]
