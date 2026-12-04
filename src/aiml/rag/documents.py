"""Parse Markdown documents with YAML front-matter into validated Document objects."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import yaml

REQUIRED = ("doc_id", "title", "doc_type", "version", "status", "acl")
DOC_TYPES = {"manual", "policy", "incident"}
STATUSES = {"current", "superseded"}


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    doc_type: str
    version: str
    effective_date: str
    status: str
    acl: tuple[str, ...]
    source: str
    body: str
    content_hash: str
    path: str


class DocumentError(ValueError):
    pass


def parse_document(path: str | Path) -> Document:
    raw = Path(path).read_bytes()
    text = raw.decode("utf-8")
    if not text.startswith("---"):
        raise DocumentError(f"{path}: missing front-matter")
    _, front, body = text.split("---", 2)
    meta = yaml.safe_load(front) or {}
    missing = [k for k in REQUIRED if k not in meta]
    if missing:
        raise DocumentError(f"{path}: missing fields {missing}")
    if meta["doc_type"] not in DOC_TYPES or meta["status"] not in STATUSES:
        raise DocumentError(f"{path}: invalid doc_type/status")
    acl = meta["acl"] if isinstance(meta["acl"], list) else [meta["acl"]]
    return Document(
        doc_id=str(meta["doc_id"]), title=str(meta["title"]), doc_type=meta["doc_type"],
        version=str(meta["version"]), effective_date=str(meta.get("effective_date", "")),
        status=meta["status"], acl=tuple(str(a) for a in acl), source=str(meta.get("source", "")),
        body=body.strip(), content_hash=hashlib.sha256(raw).hexdigest(), path=str(path),
    )
