"""Shared retrieval data types (used by Section C eval and Section D RAG)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Chunk:
    chunk_id: str      # deterministic: same doc + version + position -> same id (idempotent upserts)
    doc_id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Hit:
    chunk_id: str
    doc_id: str
    score: float
    source: str                                   # "bm25" | "dense" | "rrf" | "rerank"
    text: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    stage_scores: dict[str, float] = field(default_factory=dict)  # per-stage scores, for debugging/explaining


Filters = dict[str, Any]
"""Metadata filter.  {"status": "current"}            -> equality
                     {"doc_type": {"in": [...]}}        -> scalar field is one of values
                     {"acl": {"any": ["all", "ops"]}}   -> list field shares at least one value"""


class FilterIndex:
    """Vectorised `matches` over a fixed list of metadata dicts.

    Evaluating `matches` row by row costs a Python call per chunk per query, which dominates search time
    once a store holds 1e4+ chunks. This index is built lazily, one field at a time, the first time a field
    is filtered on, and maps each value to the row numbers holding it. A query then costs a few numpy
    operations per filter value. Semantics are exactly those of `matches` (tested against it):
      * equality and "in" compare the field's value as a whole (a list value never equals a scalar);
      * "any" checks membership: a list field shares a value, or a scalar field is one of the values.
    Rebuild it (cheap, lazy) whenever the underlying rows change.
    """

    def __init__(self, metadatas: list[dict[str, Any]]):
        self._metas = metadatas
        self.n = len(metadatas)
        self._whole: dict[str, dict[Any, np.ndarray] | None] = {}   # field -> value -> rows (None: unhashable)
        self._member: dict[str, dict[Any, np.ndarray] | None] = {}

    def mask(self, filters: Filters | None) -> np.ndarray:
        out = np.ones(self.n, dtype=bool)
        if not filters:
            return out
        for key, cond in filters.items():
            if isinstance(cond, dict):
                if "in" in cond:
                    out &= self._rows(key, cond["in"], False, {"in": cond["in"]})
                if "any" in cond:
                    out &= self._rows(key, cond["any"], True, {"any": cond["any"]})
            else:
                out &= self._rows(key, [cond], False, cond)
            if not out.any():
                break
        return out

    def _rows(self, key: str, values, member: bool, cond: Any) -> np.ndarray:
        """Rows satisfying one condition; `cond` is the original condition, for the exact fallback."""
        index = self._field(key, member)  # None: some value of this field can't be hashed
        try:
            wanted = set(values)
        except TypeError:  # an unhashable filter value
            index = None
        if index is None:
            return np.fromiter((matches(m, {key: cond}) for m in self._metas), dtype=bool, count=self.n)
        mask = np.zeros(self.n, dtype=bool)
        for v in wanted:
            rows = index.get(v)
            if rows is not None:
                mask[rows] = True
        return mask

    def _field(self, key: str, member: bool) -> dict[Any, np.ndarray] | None:
        cache = self._member if member else self._whole
        if key not in cache:
            rows: dict[Any, list[int]] = {}
            try:
                for i, m in enumerate(self._metas):
                    value = m.get(key)
                    if member and isinstance(value, (list, tuple, set)):
                        for v in set(value):
                            rows.setdefault(v, []).append(i)
                    elif isinstance(value, (list, tuple, set)):
                        continue  # a whole list never equals / is never "in" a list of scalars
                    else:
                        rows.setdefault(value, []).append(i)
                cache[key] = {v: np.asarray(ix, dtype=np.int64) for v, ix in rows.items()}
            except TypeError:  # unhashable value (e.g. a dict)
                cache[key] = None
        return cache[key]


def matches(metadata: dict[str, Any], filters: Filters | None) -> bool:
    if not filters:
        return True
    for key, cond in filters.items():
        value = metadata.get(key)
        if isinstance(cond, dict):
            if "in" in cond and value not in set(cond["in"]):
                return False
            if "any" in cond:
                have = set(value) if isinstance(value, (list, tuple, set)) else {value}
                if not have & set(cond["any"]):
                    return False
        elif value != cond:
            return False
    return True
