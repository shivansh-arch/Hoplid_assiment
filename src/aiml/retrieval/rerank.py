"""Rerankers. A cross-encoder reads (query, passage) TOGETHER, so it sees interactions a bi-encoder can't
("no Kafka experience" vs "Kafka"). It is too slow for the whole corpus, so it only reorders the top-N."""
from __future__ import annotations

from typing import Protocol

from aiml.retrieval.types import Hit


class Reranker(Protocol):
    name: str

    def rerank(self, query: str, hits: list[Hit], top_n: int) -> list[Hit]: ...


class IdentityReranker:
    """Keeps fused order. Used in tests/CI and when the reranker is switched off under load."""

    name = "identity"

    def rerank(self, query: str, hits: list[Hit], top_n: int) -> list[Hit]:
        return hits[:top_n]


class CrossEncoderReranker:
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2", max_length: int = 512):
        from sentence_transformers import CrossEncoder

        self.model = CrossEncoder(model_name, max_length=max_length)
        self.name = model_name

    def rerank(self, query: str, hits: list[Hit], top_n: int) -> list[Hit]:
        if not hits:
            return []
        scores = self.model.predict([(query, h.text) for h in hits], batch_size=32, show_progress_bar=False)
        for h, s in zip(hits, scores, strict=True):
            h.stage_scores["rerank"] = float(s)
            h.score, h.source = float(s), "rerank"
        return sorted(hits, key=lambda h: -h.score)[:top_n]


def build_reranker(kind: str, model_name: str | None = None) -> Reranker:
    if kind == "identity":
        return IdentityReranker()
    if kind == "cross-encoder":
        return CrossEncoderReranker(model_name or "cross-encoder/ms-marco-MiniLM-L-6-v2")
    raise ValueError(f"unknown reranker kind: {kind}")
