"""Knowledge base: ingestion (Q14) + the hybrid index the QA path reads from.

Ingestion is an idempotent SYNC of a folder into the index:
* content hash per document -> unchanged documents are skipped (cheap re-runs, no duplicate vectors);
* a changed document is deleted then re-upserted (no stale chunks of the old version left behind);
* a document that disappeared from the source is deleted from the dense index AND the lexical index;
* chunk ids are deterministic (doc_id:v<version>:<position>), so retries can't create duplicates;
* the embedding model name is stored on every chunk, so a model change can be detected and re-embedded.
"""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path

from aiml.rag.documents import Document, DocumentError, parse_document
from aiml.rag.guards import scan_for_injection
from aiml.retrieval.chunking import chunk_markdown
from aiml.retrieval.embed import Embedder
from aiml.retrieval.hybrid import HybridRetriever
from aiml.retrieval.lexical import BM25Index
from aiml.retrieval.rerank import Reranker
from aiml.retrieval.vectorstore import VectorStore

log = logging.getLogger(__name__)


@dataclass
class IngestReport:
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)
    flagged: dict[str, list[str]] = field(default_factory=dict)  # doc_id -> injection matches
    errors: dict[str, str] = field(default_factory=dict)

    def summary(self) -> dict[str, int]:
        return {k: len(getattr(self, k)) for k in ("added", "updated", "unchanged", "deleted", "flagged", "errors")}


class KnowledgeBase:
    def __init__(self, store: VectorStore, embedder: Embedder, reranker: Reranker | None = None,
                 chunk_max_chars: int = 1200, k_lexical: int = 30, k_dense: int = 30, rrf_k: int = 60):
        self.store, self.embedder = store, embedder
        self.bm25 = BM25Index()
        self.retriever = HybridRetriever(store, self.bm25, embedder, reranker, k_lexical, k_dense, rrf_k)
        self.chunk_max_chars = chunk_max_chars
        self._write_lock = threading.Lock()  # one writer at a time; readers are never blocked
        self.refresh_lexical()

    def refresh_lexical(self) -> None:
        self.bm25.build(self.store.all_chunks())

    def _existing_hashes(self) -> dict[str, tuple[str, str]]:
        out = {}
        for c in self.store.all_chunks():
            out[c.doc_id] = (c.metadata.get("doc_hash", ""), c.metadata.get("embedding_model", ""))
        return out

    def _chunks_for(self, doc: Document, flagged: list[str]):
        base = {"doc_id": doc.doc_id, "title": doc.title, "doc_type": doc.doc_type, "version": doc.version,
                "effective_date": doc.effective_date, "status": doc.status, "acl": list(doc.acl),
                "source": doc.source, "doc_hash": doc.content_hash, "embedding_model": self.embedder.name,
                "suspicious": bool(flagged)}
        return chunk_markdown(doc.doc_id, doc.body, doc.title, base, doc.version, self.chunk_max_chars)

    def ingest_dir(self, path: str | Path, delete_missing: bool = True) -> IngestReport:
        report = IngestReport()
        docs: dict[str, Document] = {}
        for p in sorted(Path(path).glob("*.md")):
            try:
                d = parse_document(p)
            except DocumentError as e:
                report.errors[p.name] = str(e)  # one bad file must not stop the whole ingest
                continue
            docs[d.doc_id] = d
        with self._write_lock, self.store.batch():  # one snapshot write for the whole sync, not one per doc
            existing = self._existing_hashes()
            for doc_id, doc in docs.items():
                old = existing.get(doc_id)
                if old == (doc.content_hash, self.embedder.name):
                    report.unchanged.append(doc_id)
                    continue
                flagged = scan_for_injection(doc.body)
                if flagged:
                    report.flagged[doc_id] = flagged
                    log.warning("possible prompt injection in document", extra={"doc_id": doc_id})
                chunks = self._chunks_for(doc, flagged)
                vectors = self.embedder.embed_documents([c.text for c in chunks])
                if old:
                    # one atomic swap: a question asked mid-ingest never finds the document missing
                    self.store.replace_doc(doc_id, chunks, vectors)
                    report.updated.append(doc_id)
                else:
                    self.store.upsert(chunks, vectors)
                    report.added.append(doc_id)
            if delete_missing:
                for doc_id in sorted(set(existing) - set(docs)):
                    self.store.delete_doc(doc_id)
                    report.deleted.append(doc_id)
            if report.added or report.updated or report.deleted:
                self.refresh_lexical()  # an unchanged re-run costs no rebuild
        log.info("ingest finished", extra=report.summary())
        return report

    def delete_document(self, doc_id: str) -> int:
        with self._write_lock:
            n = self.store.delete_doc(doc_id)
            self.refresh_lexical()  # lexical index must forget it too, or deleted text stays searchable
            return n
