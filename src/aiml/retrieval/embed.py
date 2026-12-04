"""Embedders. All return L2-normalised float32 vectors, so cosine similarity == dot product.

* SentenceTransformerEmbedder: real model (default BAAI/bge-small-en-v1.5, 384-d, CPU-friendly).
* HashingEmbedder: deterministic bag-of-tokens hashing. No downloads -> used in tests/CI. It is NOT semantic;
  never report retrieval quality from it.
"""
from __future__ import annotations

import hashlib
from functools import lru_cache
from typing import Protocol

import numpy as np

from aiml.retrieval.text import tokenize


class Embedder(Protocol):
    name: str
    dim: int

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def embed_query(self, text: str) -> np.ndarray: ...


def _normalise(v: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(v, axis=-1, keepdims=True)
    return (v / np.maximum(norms, 1e-12)).astype(np.float32)


class HashingEmbedder:
    def __init__(self, dim: int = 512):
        self.dim = dim
        self.name = f"hashing-{dim}"

    def _vec(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for tok in tokenize(text):
            h = int.from_bytes(hashlib.blake2b(tok.encode(), digest_size=8).digest(), "little")
            v[h % self.dim] += 1.0 if (h >> 63) & 1 else -1.0
        return v

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return _normalise(np.stack([self._vec(t) for t in texts]))

    def embed_query(self, text: str) -> np.ndarray:
        return _normalise(self._vec(text)[None, :])[0]


class SentenceTransformerEmbedder:
    # bge models were trained with this instruction on the QUERY side only (asymmetric retrieval).
    QUERY_PREFIX = {"BAAI/bge-small-en-v1.5": "Represent this sentence for searching relevant passages: "}

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", batch_size: int = 64, device: str | None = None):
        from sentence_transformers import SentenceTransformer  # heavy import kept lazy

        self.model = SentenceTransformer(model_name, device=device)
        self.name = model_name
        get_dim = getattr(self.model, "get_embedding_dimension", None) or self.model.get_sentence_embedding_dimension
        self.dim = int(get_dim())
        self.batch_size = batch_size
        self._prefix = self.QUERY_PREFIX.get(model_name, "")
        self._cached_query = lru_cache(maxsize=2048)(self._embed_query_uncached)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        v = self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                              convert_to_numpy=True, show_progress_bar=False)
        return v.astype(np.float32)

    def _embed_query_uncached(self, text: str) -> np.ndarray:
        return self.model.encode([self._prefix + text], normalize_embeddings=True, convert_to_numpy=True)[0]

    def embed_query(self, text: str) -> np.ndarray:
        return self._cached_query(text)  # repeated queries skip the model entirely


def build_embedder(kind: str, model_name: str | None = None) -> Embedder:
    if kind == "hashing":
        return HashingEmbedder()
    if kind == "sentence-transformers":
        return SentenceTransformerEmbedder(model_name or "BAAI/bge-small-en-v1.5")
    raise ValueError(f"unknown embedder kind: {kind}")
