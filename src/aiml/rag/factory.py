"""Build the knowledge base + QA service from config (shared by scripts and the API)."""
from __future__ import annotations

import os
from typing import Any

from aiml.rag.kb import KnowledgeBase
from aiml.rag.llm import OpenAICompatibleClient
from aiml.rag.qa import QAConfig, QAService
from aiml.retrieval.embed import Embedder, build_embedder
from aiml.retrieval.rerank import build_reranker
from aiml.retrieval.vectorstore import InMemoryVectorStore, QdrantVectorStore, VectorStore


def build_store(cfg: dict[str, Any], dim: int) -> VectorStore:
    kind = cfg.get("kind", "memory")
    if kind == "memory":
        return InMemoryVectorStore(dim, persist_dir=cfg.get("persist_dir"))
    if kind == "qdrant":
        return QdrantVectorStore(dim, collection=cfg.get("collection", "chunks"), url=cfg.get("url"),
                                 path=cfg.get("path"), api_key=os.environ.get("QDRANT_API_KEY"))
    raise ValueError(f"unknown store kind {kind}")


def build_qa(cfg: dict[str, Any], embedder: Embedder | None = None) -> QAService:
    embedder = embedder or build_embedder(cfg["embedder"]["kind"], cfg["embedder"].get("model"))
    reranker = build_reranker(cfg["reranker"]["kind"], cfg["reranker"].get("model"))
    store = build_store(cfg["store"], embedder.dim)
    kb = KnowledgeBase(store, embedder, reranker, chunk_max_chars=int(cfg.get("chunk_max_chars", 1200)))
    llm = None
    llm_cfg = cfg.get("llm") or {}
    if llm_cfg.get("base_url"):
        # Secrets come from the environment, never from config files in git.
        llm = OpenAICompatibleClient(llm_cfg["base_url"], llm_cfg["model"],
                                     api_key=os.environ.get(llm_cfg.get("api_key_env", "LLM_API_KEY")))
    return QAService(kb, QAConfig(**cfg.get("qa", {})), llm)
