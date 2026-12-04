"""Question answering path (Q15).

    ACL + status PRE-filter -> hybrid retrieval -> rerank -> abstain check -> sanitise + wrap sources
    -> generate (LLM) or extract (no LLM) -> citation + safety validation -> fallback / abstain.

ACL filtering happens inside retrieval, never in the prompt: a model can't leak text it was never shown.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

from aiml.rag.guards import cited_ids, invalid_citations, sanitize, unsafe_output, wrap_untrusted
from aiml.rag.kb import KnowledgeBase
from aiml.rag.llm import LLMClient, LLMError
from aiml.rag.prompts import ABSTAIN_TOKEN, SYSTEM_PROMPT, USER_TEMPLATE
from aiml.retrieval.chunking import blocks
from aiml.retrieval.text import split_sentences, tokenize
from aiml.retrieval.types import Hit

log = logging.getLogger(__name__)

ABSTAIN_MESSAGE = "I couldn't find this in the documents you have access to."


@dataclass(frozen=True)
class UserContext:
    user_id: str
    groups: frozenset[str]


@dataclass
class Citation:
    source_id: str
    chunk_id: str
    doc_id: str
    title: str
    section: str
    score: float


@dataclass
class Answer:
    text: str
    citations: list[Citation]
    abstained: bool
    reason: str | None = None
    degraded: bool = False
    confidence: float | None = None
    mode: str = "extractive"
    timings_ms: dict[str, float] = field(default_factory=dict)


@dataclass
class QAConfig:
    k: int = 5
    candidates: int = 20             # fused hits sent to the reranker
    abstain_score_key: str = "rerank"  # "rerank" (cross-encoder) or "dense" (cosine) when no reranker
    abstain_threshold: float = 0.0   # tuned on DEV questions by scripts/run_rag_eval.py
    max_context_chars: int = 6000
    mode: str = "extractive"         # "extractive" | "llm"
    llm_timeout_s: float = 20.0
    extract_sentences: int = 3
    extract_logit_margin: float = 4.0  # cross-encoder logits within this distance of the best are kept


class QAService:
    def __init__(self, kb: KnowledgeBase, cfg: QAConfig, llm: LLMClient | None = None):
        self.kb, self.cfg, self.llm = kb, cfg, llm

    @staticmethod
    def filters_for(user: UserContext, doc_types: list[str] | None) -> dict:
        f: dict = {"status": "current", "acl": {"any": sorted(user.groups | {"all"})}}
        if doc_types:
            f["doc_type"] = {"in": list(doc_types)}
        return f

    def retrieve(self, question: str, user: UserContext, doc_types: list[str] | None = None) -> list[Hit]:
        mode = "hybrid_rerank" if self.cfg.abstain_score_key == "rerank" else "hybrid"
        return self.kb.retriever.search(question, k=self.cfg.k, filters=self.filters_for(user, doc_types),
                                        mode=mode, rerank_top=self.cfg.candidates)

    def confidence(self, hits: list[Hit]) -> float:
        if not hits:
            return float("-inf")
        return max(h.stage_scores.get(self.cfg.abstain_score_key, float("-inf")) for h in hits)

    def answer(self, question: str, user: UserContext, doc_types: list[str] | None = None,
               mode: str | None = None) -> Answer:
        t0 = time.perf_counter()
        hits = self.retrieve(question, user, doc_types)
        t_retrieve = (time.perf_counter() - t0) * 1000
        conf = self.confidence(hits)
        if not hits or conf < self.cfg.abstain_threshold:
            return Answer(ABSTAIN_MESSAGE, [], True, "insufficient_evidence", confidence=_finite(conf),
                          timings_ms={"retrieve": t_retrieve})
        sources = self._build_sources(hits)
        mode = mode or self.cfg.mode
        result = None
        if mode == "llm" and self.llm is not None:
            result = self._generate(question, sources)
        if result is None:  # extractive mode, or LLM failed validation/timeouts -> degrade, don't fail
            result = self._extract(question, sources, degraded=(mode == "llm"))
        result.confidence = _finite(conf)
        result.timings_ms = {"retrieve": t_retrieve, "total": (time.perf_counter() - t0) * 1000}
        return result

    def _build_sources(self, hits: list[Hit]) -> list[tuple[Citation, str]]:
        out, used = [], 0
        for i, h in enumerate(hits, start=1):
            body = h.text.split("\n", 1)[1] if "\n" in h.text else h.text  # heading path lives in metadata
            clean = sanitize(body).strip()  # quarantine instruction-like sentences before anything sees them
            if not clean:
                continue
            if used + len(clean) > self.cfg.max_context_chars:
                break
            used += len(clean)
            cit = Citation(f"S{i}", h.chunk_id, h.doc_id, h.metadata.get("title", ""),
                           h.metadata.get("section", ""), round(h.score, 4))
            out.append((cit, clean))
        return out

    def _generate(self, question: str, sources: list[tuple[Citation, str]]) -> Answer | None:
        context = "\n\n".join(wrap_untrusted(c.source_id, c.title, c.section, t) for c, t in sources)
        try:
            text = self.llm.complete(SYSTEM_PROMPT, USER_TEMPLATE.format(question=question, sources=context),
                                     self.cfg.llm_timeout_s).strip()
        except LLMError as e:
            log.warning("llm failed, falling back to extractive", extra={"error_type": type(e).__name__})
            return None
        if ABSTAIN_TOKEN in text:
            return Answer(ABSTAIN_MESSAGE, [], True, "model_insufficient_evidence", mode="llm")
        allowed = {c.source_id for c, _ in sources}
        if invalid_citations(text, allowed) or not cited_ids(text) or unsafe_output(text):
            log.warning("llm answer failed validation, falling back to extractive")
            return None
        cited = cited_ids(text)
        return Answer(text, [c for c, _ in sources if c.source_id in cited], False, mode="llm")

    def _extract(self, question: str, sources: list[tuple[Citation, str]], degraded: bool) -> Answer:
        """No-LLM answer: the sentences that best answer the question, each with its citation.

        Sentences come from the top 3 sources only. If a cross-encoder is loaded it scores each
        (question, sentence) pair - exactly the task it was trained for; otherwise we fall back to
        token overlap. A small rank penalty keeps the best-ranked source preferred on ties.
        """
        candidates: list[tuple[int, str, Citation]] = []
        for rank, (cit, text) in enumerate(sources[:3]):
            for unit in answer_units(text):
                if len(tokenize(unit)) >= 2:
                    candidates.append((rank, unit, cit))
        if not candidates:
            return Answer(ABSTAIN_MESSAGE, [], True, "no_extractable_evidence", degraded=degraded)
        model = getattr(self.kb.retriever.reranker, "model", None)
        if model is not None:
            # Score with the section name as context ("Root cause: A clogged filter..."), output plain text.
            raw = model.predict([(question, f"{c.section}: {s}") for _, s, c in candidates],
                                show_progress_bar=False)
            scores = [float(x) - 0.5 * r for x, (r, _, _) in zip(raw, candidates, strict=True)]
        else:
            q = set(tokenize(question))
            scores = [len(q & set(tokenize(f"{c.section} {s}"))) - 0.1 * r for r, s, c in candidates]
        order = sorted(range(len(candidates)), key=lambda i: -scores[i])[: self.cfg.extract_sentences]
        if model is None and scores[order[0]] <= 0:
            return Answer(ABSTAIN_MESSAGE, [], True, "no_extractable_evidence", degraded=degraded)
        # Keep only units close to the best one: padding an answer with weak sentences hurts faithfulness.
        top = scores[order[0]]
        floor = top - self.cfg.extract_logit_margin if model is not None else top * 0.5
        order = [i for i in order if scores[i] >= floor]
        best = [candidates[i] for i in order]
        text = " ".join(f"{s} [{c.source_id}]" for _, s, c in best)
        if unsafe_output(text):
            return Answer(ABSTAIN_MESSAGE, [], True, "unsafe_content_blocked", degraded=degraded)
        cits = {c.source_id: c for _, _, c in best}
        return Answer(text, list(cits.values()), False, degraded=degraded, mode="extractive")


def answer_units(body: str) -> list[str]:
    """Split a chunk into answerable units, respecting structure like the chunker does:
    paragraphs -> sentences; a whole list -> one unit (a procedure stays intact);
    a table -> one linearised line per row ("Severity: SEV2; Work order priority: P2")."""
    units: list[str] = []
    for kind, block in blocks(body.splitlines()):
        if kind == "list":
            units.append(" ".join(line.strip() for line in block.splitlines()))
        elif kind == "table":
            rows = [[c.strip() for c in line.strip().strip("|").split("|")] for line in block.splitlines()]
            rows = [r for r in rows if not all(set(c) <= set("-: ") for c in r)]  # drop |---| separators
            if len(rows) >= 2:
                header = rows[0]
                for r in rows[1:]:
                    units.append("; ".join(f"{h}: {v}" for h, v in zip(header, r, strict=False)) + ".")
        else:
            units.extend(split_sentences(block))
    return units


def _finite(x: float) -> float | None:
    return None if x in (float("inf"), float("-inf")) else float(x)
