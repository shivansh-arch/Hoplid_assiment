"""Structure-aware Markdown chunking.

Rules (each is an answer to Q14 "chunk boundaries"):
* Split on headings first; every chunk carries its heading path ("Manual > Seal replacement") prepended,
  so a chunk is understandable on its own and the heading words are searchable.
* Tables and numbered/bulleted lists are ATOMIC blocks: never cut a procedure between step 3 and step 4.
* Within a section, pack whole blocks up to max_chars; only a single oversized block is split (by sentence).
"""
from __future__ import annotations

import re

from aiml.retrieval.text import split_sentences
from aiml.retrieval.types import Chunk

_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")
_LIST_ITEM = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s+")


def blocks(lines: list[str]) -> list[tuple[str, str]]:
    """Group lines into (kind, text) blocks: 'text' paragraphs, whole 'table's and whole 'list's.
    Blank lines end a paragraph but not a list (items are often separated by blank lines)."""
    raw: list[tuple[str, list[str]]] = []
    for line in lines:
        if not line.strip():
            if raw and raw[-1][0] == "text":
                raw.append(("gap", []))
            continue
        if line.lstrip().startswith("|"):
            kind = "table"
        elif _LIST_ITEM.match(line) or (raw and raw[-1][0] == "list" and line.startswith("  ")):
            kind = "list"
        else:
            kind = "text"
        if raw and raw[-1][0] == kind:
            raw[-1][1].append(line)
        else:
            raw.append((kind, [line]))
    return [(k, "\n".join(ls)) for k, ls in raw if k != "gap" and ls]


def chunk_markdown(doc_id: str, text: str, title: str, base_metadata: dict, version: str = "1",
                   max_chars: int = 1200) -> list[Chunk]:
    sections: list[tuple[list[str], list[str]]] = []  # (heading path, lines)
    path: list[str] = [title]
    lines: list[str] = []
    for line in text.splitlines():
        m = _HEADING.match(line)
        if m:
            if lines:
                sections.append((list(path), lines))
            level = len(m.group(1))
            path = [title, *path[1:level]][:level] + [m.group(2).strip()]
            lines = []
        else:
            lines.append(line)
    if lines:
        sections.append((list(path), lines))

    chunks: list[Chunk] = []
    for heading_path, sec_lines in sections:
        packed: list[str] = []
        size = 0
        pieces: list[str] = []
        for kind, block in blocks(sec_lines):
            # Lists/tables are atomic up to 3x the budget; only pathological ones get split.
            limit = max_chars * 3 if kind in ("list", "table") else max_chars
            parts = [block] if len(block) <= limit else _split_long(block, max_chars)
            for part in parts:
                if packed and size + len(part) > max_chars:
                    pieces.append("\n\n".join(packed))
                    packed, size = [], 0
                packed.append(part)
                size += len(part)
        if packed:
            pieces.append("\n\n".join(packed))
        header = " > ".join(heading_path)
        for piece in pieces:
            i = len(chunks)
            chunks.append(Chunk(
                chunk_id=f"{doc_id}:v{version}:{i}",
                doc_id=doc_id,
                text=f"{header}\n\n{piece}",
                metadata={**base_metadata, "section": heading_path[-1], "heading_path": header, "position": i},
            ))
    return chunks


def _split_long(block: str, max_chars: int) -> list[str]:
    out, cur = [], ""
    for sent in split_sentences(block):
        if cur and len(cur) + len(sent) + 1 > max_chars:
            out.append(cur)
            cur = ""
        cur = f"{cur} {sent}".strip()
    if cur:
        out.append(cur)
    return out
