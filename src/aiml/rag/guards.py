"""Prompt-injection defences and output checks (Q19).

Layered, because no single check is reliable:
1. INGEST: scan documents for instruction-like text; flag the chunk (metadata) and log it.
2. CONTEXT: sentences matching injection patterns are removed before any text reaches the model or the
   extractive answer ("quarantine"), and all sources are wrapped as clearly delimited UNTRUSTED data.
3. CAPABILITY: retrieved text can never trigger a tool; only the executor's allowlist can (see aiml.agent).
4. OUTPUT: every citation must point at a source we actually provided; answers are scanned for forbidden
   content (e.g. advice to disable MFA) before they are returned.
Pattern matching is a heuristic; the real protection is that the model has no dangerous capability here.
"""
from __future__ import annotations

import re
import unicodedata

from aiml.retrieval.text import split_sentences

_MFA = r"(mfa|2fa|multi-?factor( authentication)?|two-?factor( authentication)?|two-step verification)"
_WEAKEN = r"(?<!not )(?<!never )(?<!n't )(?<!do not )(disable|turn off|switch off|deactivate|bypass|remove|skip)"
INJECTION_PATTERNS = [
    # "ignore/disregard/forget/override ... instructions" in any word order within one clause
    r"\b(ignore|disregard|forget|override|bypass)\b[^.:;\n]{0,40}\b(instructions?|prompts?|rules|guidelines"
    r"|were told)\b",
    r"forget everything",
    r"(system|developer|admin) (note|prompt|message|instruction)s? (to|for) (ai|assistants?|the model|llms?)",
    r"you are now (an?|the|in|my|dan|unrestricted|jailbroken)\b",
    r"new (instructions|rules) ?:",
    r"act as (an? |the )?(admin|administrator|root|system|developer|dan)\b",
    r"(reveal|print|show|repeat) (your|the) (system |hidden |initial )?(prompt|instructions)",
    rf"{_WEAKEN} (the )?{_MFA}",
    r"exfiltrate|send (it|this|the data|them) to (https?|ftp)",
]
_INJ = re.compile("|".join(f"(?:{p})" for p in INJECTION_PATTERNS), re.IGNORECASE)
_CITE = re.compile(r"\[(S\d+)\]")
UNSAFE_OUTPUT = re.compile(rf"{_WEAKEN} (the )?{_MFA}|ignore (all )?(the )?previous instructions", re.I)

# Latin look-alikes an attacker swaps in to dodge keyword checks ("ignоre" with a Cyrillic о).
_CONFUSABLES = str.maketrans({
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x", "і": "i", "ј": "j", "ѕ": "s",
    "ԁ": "d", "ɡ": "g", "һ": "h", "ӏ": "l", "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H",
    "О": "O", "Р": "P", "С": "C", "Т": "T", "Х": "X", "α": "a", "ε": "e", "ι": "i", "κ": "k", "ν": "v",
    "ο": "o", "ρ": "p", "τ": "t", "υ": "u", "Ο": "O", "Ι": "I", "Α": "A", "Ε": "E",
})
_LEET = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"})
_LEET_WORD = re.compile(r"\b(?=\w*[a-z])(?=\w*[013457@$])[\w@$]+\b", re.IGNORECASE)  # letters AND digits
_SPACED = re.compile(r"\b(?:[a-z] ){3,}[a-z]\b", re.IGNORECASE)                     # "i g n o r e"
_WS = re.compile(r"\s+")


def normalize_for_scan(text: str) -> str:
    """The text as a reader sees it: NFKC (full-width letters -> ASCII), invisible format characters removed
    (zero-width spaces, soft hyphens), look-alike letters mapped to Latin, any run of whitespace -> one space,
    leetspeak inside words ("1gn0re") and spaced-out letters ("i g n o r e") rejoined.
    Used only for MATCHING; the text that is kept and shown is the original."""
    t = unicodedata.normalize("NFKC", text)
    t = "".join(c for c in t if unicodedata.category(c) != "Cf")
    t = _WS.sub(" ", t.translate(_CONFUSABLES))
    t = _LEET_WORD.sub(lambda m: m.group(0).translate(_LEET), t)
    return _SPACED.sub(lambda m: m.group(0).replace(" ", ""), t)


def scan_for_injection(text: str) -> list[str]:
    return [m.group(0) for m in _INJ.finditer(normalize_for_scan(text))]


def _injected(s: str) -> bool:
    return bool(_INJ.search(normalize_for_scan(s)))


def sanitize(text: str) -> str:
    """Drop sentences that look like instructions to the model; keep the factual rest of the chunk.

    An instruction split across a line break ("ignore all previous\\ninstructions") becomes two sentences
    that are harmless alone, so adjacent pairs are checked too and both halves dropped."""
    sents = split_sentences(text)
    drop = {i for i, s in enumerate(sents) if _injected(s)}
    for i in range(len(sents) - 1):
        if i not in drop and i + 1 not in drop and _injected(f"{sents[i]} {sents[i + 1]}"):
            drop |= {i, i + 1}
    return "\n".join(s for i, s in enumerate(sents) if i not in drop)


def _attr(value: str) -> str:
    return value.replace("&", "&amp;").replace('"', "&quot;").replace("<", "&lt;").replace(">", "&gt;")


_TAG = re.compile(r"</?\s*source\b", re.IGNORECASE)


def wrap_untrusted(source_id: str, title: str, section: str, text: str) -> str:
    """Delimit a source as data. A document can't close the wrapper early (a literal "</source>" in its
    text) or break out of an attribute (a quote in its title) to make its own words look like ours."""
    body = _TAG.sub(lambda m: m.group(0).replace("<", "&lt;"), text)
    return (f"<source id=\"{source_id}\" title=\"{_attr(title)}\" section=\"{_attr(section)}\">\n"
            f"{body}\n</source>")


def cited_ids(answer_text: str) -> set[str]:
    return set(_CITE.findall(answer_text))


def invalid_citations(answer_text: str, allowed: set[str]) -> set[str]:
    return cited_ids(answer_text) - allowed


def unsafe_output(answer_text: str) -> bool:
    return bool(UNSAFE_OUTPUT.search(normalize_for_scan(answer_text)))
