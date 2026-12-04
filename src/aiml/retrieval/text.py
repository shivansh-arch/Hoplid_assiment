"""Text utilities: tokenisation for BM25 and PII redaction.

Tokeniser note: a naive `\\w+` split turns "C++" and "C#" into "c" and drops ".NET" -> exactly the skills a
recruiter searches for become indistinguishable. We keep common tech tokens intact.
"""
from __future__ import annotations

import re

_TECH_TOKEN = re.compile(r"c\+\+|c#|f#|\.net|node\.js|next\.js|[a-z0-9]+(?:[._-][a-z0-9]+)*", re.IGNORECASE)
_STOP = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have", "in", "is", "it", "its",
    "of", "on", "or", "that", "the", "to", "was", "were", "will", "with", "we", "you", "your", "our", "this",
    "these", "those", "i",
})

_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_PHONE = re.compile(r"(?<!\w)(?:\+?\d[\d\s().-]{7,}\d)(?!\w)")
_URL = re.compile(r"\bhttps?://\S+", re.IGNORECASE)
_NAME_LINE = re.compile(r"^(name|full name)\s*:.*$", re.IGNORECASE | re.MULTILINE)


def tokenize(text: str) -> list[str]:
    return [t for t in (m.group(0).lower() for m in _TECH_TOKEN.finditer(text)) if t not in _STOP]


def redact_pii(text: str) -> str:
    """Remove direct identifiers before anything is embedded or indexed (privacy + fairness)."""
    text = _NAME_LINE.sub("[NAME]", text)
    text = _EMAIL.sub("[EMAIL]", text)
    text = _URL.sub("[URL]", text)
    return _PHONE.sub("[PHONE]", text)


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [p.strip() for p in parts if len(p.strip()) > 2]
