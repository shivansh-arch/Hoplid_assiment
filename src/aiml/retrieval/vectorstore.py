"""Vector stores behind one interface, so the app code never knows which one it talks to.

* InMemoryVectorStore: exact cosine search with numpy, persisted to disk. Fine to ~1e5 chunks; used in
  tests and the local demo.
* QdrantVectorStore: production adapter (HNSW index, payload filters, server or embedded mode). Same API.
Filtering happens INSIDE the search (pre-filter), never after the top-k is cut, so access control can't
leave you with "top 5 results, all of which the user isn't allowed to see".
"""
from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from pathlib import Path
from typing import Protocol

import numpy as np

from aiml.retrieval.types import Chunk, FilterIndex, Filters, Hit


class VectorStore(Protocol):
    def upsert(self, chunks: list[Chunk], vectors: np.ndarray) -> None: ...
    def delete_doc(self, doc_id: str) -> int: ...
    def replace_doc(self, doc_id: str, chunks: list[Chunk], vectors: np.ndarray) -> int: ...
    def batch(self) -> AbstractContextManager: ...
    def search(self, vector: np.ndarray, k: int, filters: Filters | None = None) -> list[Hit]: ...
    def all_chunks(self) -> list[Chunk]: ...
    def count(self) -> int: ...
    def ping(self) -> bool: ...


class InMemoryVectorStore:
    """Exact search over a dense matrix.

    What keeps this usable up to ~1e5 chunks:
      * metadata filters use a FilterIndex (numpy masks), not a Python call per chunk per query;
      * dicts map chunk id -> row and doc id -> chunk ids, so upserts and deletes don't scan every row;
      * inside `batch()` the snapshot is written to disk once at the end, not after every document.
    """

    def __init__(self, dim: int, persist_dir: str | Path | None = None):
        self.dim = dim
        self._ids: list[str] = []
        self._row: dict[str, int] = {}                 # chunk id -> row in _matrix
        self._by_doc: dict[str, set[str]] = {}         # doc id -> chunk ids
        self._chunks: dict[str, Chunk] = {}
        self._matrix = np.zeros((0, dim), dtype=np.float32)
        self._filter_index: FilterIndex | None = None  # rebuilt lazily after any write
        self._lock = threading.RLock()  # writers (ingest) vs readers (API threads)
        self._batch_depth = 0
        self._dirty = False
        self._persist = Path(persist_dir) if persist_dir else None
        if self._persist and (self._persist / "vectors.npy").exists():
            self._load()

    # ---- writes ---------------------------------------------------------------------------------------
    @contextmanager
    def batch(self) -> Iterator[None]:
        """Group many writes; the snapshot is persisted once, when the outermost batch exits."""
        with self._lock:
            self._batch_depth += 1
            try:
                yield
            finally:
                self._batch_depth -= 1
                if self._batch_depth == 0 and self._dirty:
                    self._save()

    def upsert(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        self._check(chunks, vectors)
        with self._lock:
            self._upsert_locked(chunks, vectors)
            self._changed()

    def delete_doc(self, doc_id: str) -> int:
        with self._lock:
            removed = self._remove_locked(set(self._by_doc.get(doc_id, ())))
            if removed:
                self._changed()
            return removed

    def replace_doc(self, doc_id: str, chunks: list[Chunk], vectors: np.ndarray) -> int:
        """Swap a document's chunks for a new set in one locked step, so no reader ever sees the document
        missing or its old and new chunks side by side. Returns how many stale chunks were removed."""
        self._check(chunks, vectors)
        if any(c.doc_id != doc_id for c in chunks):
            raise ValueError("replace_doc: every chunk must belong to doc_id")
        with self._lock:
            stale = set(self._by_doc.get(doc_id, ())) - {c.chunk_id for c in chunks}
            self._upsert_locked(chunks, vectors)
            removed = self._remove_locked(stale)
            self._changed()
            return removed

    def _check(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors length mismatch")
        if len(chunks) and vectors.shape[1] != self.dim:
            raise ValueError(f"vector dim {vectors.shape[1]} != store dim {self.dim}")

    def _upsert_locked(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        new_rows: list[np.ndarray] = []
        new_ids: list[str] = []
        pending: dict[str, int] = {}  # a chunk id repeated within one call overwrites its own new row
        for chunk, vec in zip(chunks, vectors, strict=True):
            cid = chunk.chunk_id
            if cid in self._row:  # idempotent: same id overwrites
                self._matrix[self._row[cid]] = vec
            elif cid in pending:
                new_rows[pending[cid]] = vec
            else:
                pending[cid] = len(new_rows)
                new_rows.append(vec)
                new_ids.append(cid)
            old = self._chunks.get(cid)
            if old is not None and old.doc_id != chunk.doc_id:
                self._by_doc[old.doc_id].discard(cid)
            self._chunks[cid] = chunk
            self._by_doc.setdefault(chunk.doc_id, set()).add(cid)
        if new_rows:
            base = len(self._ids)
            self._matrix = np.vstack([self._matrix, np.asarray(new_rows, dtype=np.float32)])
            self._ids.extend(new_ids)
            self._row.update({cid: base + i for i, cid in enumerate(new_ids)})

    def _remove_locked(self, chunk_ids: set[str]) -> int:
        chunk_ids = {c for c in chunk_ids if c in self._row}
        if not chunk_ids:
            return 0
        keep = np.ones(len(self._ids), dtype=bool)
        keep[[self._row[c] for c in chunk_ids]] = False
        self._matrix = self._matrix[keep]
        self._ids = [cid for cid, k in zip(self._ids, keep, strict=True) if k]
        self._row = {cid: i for i, cid in enumerate(self._ids)}
        for cid in chunk_ids:
            doc_id = self._chunks.pop(cid).doc_id
            ids = self._by_doc.get(doc_id)
            if ids is not None:
                ids.discard(cid)
                if not ids:
                    del self._by_doc[doc_id]
        return len(chunk_ids)

    def _changed(self) -> None:
        self._filter_index = None
        self._dirty = True
        if self._batch_depth == 0:
            self._save()

    # ---- reads ----------------------------------------------------------------------------------------
    def search(self, vector: np.ndarray, k: int, filters: Filters | None = None) -> list[Hit]:
        with self._lock:
            if not self._ids or k <= 0:
                return []
            if self._filter_index is None:
                self._filter_index = FilterIndex([self._chunks[c].metadata for c in self._ids])
            allowed = self._filter_index.mask(filters)
            n_allowed = int(allowed.sum())
            if n_allowed == 0:
                return []
            scores = self._matrix @ vector.astype(np.float32)
            scores = np.where(allowed, scores, -np.inf)
            k = min(k, n_allowed)
            top = np.argpartition(-scores, k - 1)[:k]           # O(n) selection, then sort only k
            top = top[np.argsort(-scores[top])]
            hits = []
            for i in top:
                c = self._chunks[self._ids[i]]
                hits.append(Hit(c.chunk_id, c.doc_id, float(scores[i]), "dense", c.text, c.metadata,
                                {"dense": float(scores[i])}))
            return hits

    def all_chunks(self) -> list[Chunk]:
        with self._lock:
            return [self._chunks[c] for c in self._ids]

    def count(self) -> int:
        return len(self._ids)

    def ping(self) -> bool:
        return True

    # ---- persistence ----------------------------------------------------------------------------------
    def _save(self) -> None:
        self._dirty = False
        if not self._persist:
            return
        self._persist.mkdir(parents=True, exist_ok=True)
        tmp = self._persist / "vectors.tmp.npy"
        np.save(tmp, self._matrix)
        meta = [{"chunk_id": c.chunk_id, "doc_id": c.doc_id, "text": c.text, "metadata": c.metadata}
                for c in (self._chunks[i] for i in self._ids)]
        (self._persist / "chunks.tmp.json").write_text(json.dumps(meta), encoding="utf-8")
        tmp.replace(self._persist / "vectors.npy")  # atomic rename: readers never see a half-written file
        (self._persist / "chunks.tmp.json").replace(self._persist / "chunks.json")

    def _load(self) -> None:
        self._matrix = np.load(self._persist / "vectors.npy", allow_pickle=False)  # no pickle: data only
        meta = json.loads((self._persist / "chunks.json").read_text(encoding="utf-8"))
        self._chunks = {m["chunk_id"]: Chunk(**m) for m in meta}
        self._ids = [m["chunk_id"] for m in meta]
        self._row = {cid: i for i, cid in enumerate(self._ids)}
        self._by_doc = {}
        for c in self._chunks.values():
            self._by_doc.setdefault(c.doc_id, set()).add(c.chunk_id)


class QdrantVectorStore:
    """Qdrant adapter. url="http://qdrant:6333" for the server, path="..." or ":memory:" for embedded mode."""

    def __init__(self, dim: int, collection: str = "chunks", url: str | None = None, path: str | None = None,
                 api_key: str | None = None):
        from qdrant_client import QdrantClient, models

        self.m = models
        self.dim = dim
        self.collection = collection
        if url:
            self.client = QdrantClient(url=url, api_key=api_key, timeout=5)
        else:
            self.client = QdrantClient(location=":memory:") if path in (None, ":memory:") else QdrantClient(path=path)
        if not self.client.collection_exists(collection):
            self.client.create_collection(
                collection, vectors_config=models.VectorParams(size=dim, distance=models.Distance.COSINE))
            if url:  # payload indexes make server-side filters fast; embedded mode ignores them
                for field in ("doc_id", "chunk_id", "status", "doc_type", "acl"):
                    self.client.create_payload_index(collection, field, models.PayloadSchemaType.KEYWORD)

    @staticmethod
    def _point_id(chunk_id: str) -> str:
        import uuid

        return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))  # deterministic -> idempotent upserts

    def _filter(self, filters: Filters | None):
        if not filters:
            return None
        must = []
        for key, cond in filters.items():
            if isinstance(cond, dict):
                values = cond.get("in") or cond.get("any")
                must.append(self.m.FieldCondition(key=key, match=self.m.MatchAny(any=list(values))))
            else:
                must.append(self.m.FieldCondition(key=key, match=self.m.MatchValue(value=cond)))
        return self.m.Filter(must=must)

    def upsert(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        points = [self.m.PointStruct(id=self._point_id(c.chunk_id), vector=v.tolist(),
                                     payload={**c.metadata, "chunk_id": c.chunk_id, "doc_id": c.doc_id,
                                              "text": c.text})
                  for c, v in zip(chunks, vectors, strict=True)]
        for i in range(0, len(points), 256):  # batched writes
            self.client.upsert(self.collection, points=points[i:i + 256], wait=True)

    def delete_doc(self, doc_id: str) -> int:
        flt = self._filter({"doc_id": doc_id})
        n = self.client.count(self.collection, count_filter=flt, exact=True).count
        self.client.delete(self.collection, points_selector=self.m.FilterSelector(filter=flt), wait=True)
        return int(n)

    def replace_doc(self, doc_id: str, chunks: list[Chunk], vectors: np.ndarray) -> int:
        """Upsert the new chunks FIRST, then delete the document's chunks that aren't in the new set.
        Readers may briefly see old and new chunks together, but never a missing document."""
        self.upsert(chunks, vectors)
        must = [self.m.FieldCondition(key="doc_id", match=self.m.MatchValue(value=doc_id))]
        keep = [c.chunk_id for c in chunks]
        must_not = [self.m.FieldCondition(key="chunk_id", match=self.m.MatchAny(any=keep))] if keep else None
        flt = self.m.Filter(must=must, must_not=must_not)
        n = self.client.count(self.collection, count_filter=flt, exact=True).count
        if n:
            self.client.delete(self.collection, points_selector=self.m.FilterSelector(filter=flt), wait=True)
        return int(n)

    def batch(self) -> AbstractContextManager:
        return nullcontext()  # each Qdrant write is already durable on its own

    def search(self, vector: np.ndarray, k: int, filters: Filters | None = None) -> list[Hit]:
        res = self.client.query_points(self.collection, query=vector.tolist(), limit=k,
                                       query_filter=self._filter(filters), with_payload=True).points
        hits = []
        for p in res:
            payload = dict(p.payload)
            text = payload.pop("text")
            cid = payload.pop("chunk_id")
            hits.append(Hit(cid, payload["doc_id"], float(p.score), "dense", text, payload, {"dense": float(p.score)}))
        return hits

    def all_chunks(self) -> list[Chunk]:
        out, offset = [], None
        while True:
            points, offset = self.client.scroll(self.collection, limit=512, offset=offset, with_payload=True)
            for p in points:
                payload = dict(p.payload)
                out.append(Chunk(payload.pop("chunk_id"), payload["doc_id"], payload.pop("text"), payload))
            if offset is None:
                return out

    def count(self) -> int:
        return int(self.client.count(self.collection, exact=True).count)

    def ping(self) -> bool:
        try:
            self.client.get_collection(self.collection)
            return True
        except Exception:  # noqa: BLE001 - any failure means "not ready"
            return False
