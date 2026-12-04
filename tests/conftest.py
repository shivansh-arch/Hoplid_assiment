import shutil
from pathlib import Path

import pytest

from aiml.rag.kb import KnowledgeBase
from aiml.rag.llm import FakeLLM
from aiml.rag.qa import QAConfig, QAService
from aiml.retrieval.embed import HashingEmbedder
from aiml.retrieval.vectorstore import InMemoryVectorStore

DOCS = Path(__file__).resolve().parents[1] / "data" / "synthetic" / "docs"


@pytest.fixture
def docs_dir(tmp_path):
    d = tmp_path / "docs"
    shutil.copytree(DOCS, d)
    return d


@pytest.fixture
def kb(docs_dir):
    emb = HashingEmbedder()
    kb = KnowledgeBase(InMemoryVectorStore(emb.dim), emb)
    kb.ingest_dir(docs_dir)
    return kb


@pytest.fixture
def make_qa(kb):
    def _make(llm=None, mode="extractive", threshold=0.15):
        cfg = QAConfig(abstain_score_key="dense", abstain_threshold=threshold, mode=mode, llm_timeout_s=0.2)
        return QAService(kb, cfg, llm or FakeLLM())
    return _make
