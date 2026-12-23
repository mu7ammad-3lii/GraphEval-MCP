"""Deterministic lexical grounding checks for synthesized claims.

The verifier cannot prove semantic entailment with a deterministic rule, but it
can cheaply reject claims that introduce hard facts -- numbers, durations,
versions, code identifiers, quotes, acronyms, or named entities -- that do not
appear in the cited evidence. This complements exact citation-id validation and
stays fully offline.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

_TOKEN = re.compile(r"[a-z0-9]+")
_NUMBER = re.compile(r"(?<![A-Za-z0-9])\d+(?:\.\d+)?%?")
_VERSION = re.compile(r"\bv\d+(?:\.\d+)*\b", re.IGNORECASE)
_SEMVER = re.compile(r"(?<![A-Za-z0-9])\d+\.\d+\.\d+(?:\.\d+)*")
_DURATION = re.compile(
    r"(?<![A-Za-z0-9])(?P<value>\d+(?:\.\d+)?)\s*"
    r"(?P<unit>ms|s|m|h|d|w|y|seconds?|minutes?|hours?|days?|weeks?|years?)\b",
    re.IGNORECASE,
)
_IDENTIFIER = re.compile(r"\b[A-Za-z][A-Za-z0-9]*(?:_[A-Za-z0-9]+)+\b")
_ASSIGNMENT = re.compile(r"\b[a-z][a-z0-9_]*(?:=[A-Za-z0-9_.-]+)+\b")
_QUOTED = re.compile(r"`([^`\n]{2,})`|\"([^\"\n]{2,})\"|(?<!\w)'([^'\n]{2,})'(?!\w)")
_CAPITALIZED = re.compile(r"\b[A-Z][A-Za-z0-9]*\b")

_STOPWORDS = frozenset(
    {
        "a",
        "about",
        "after",
        "all",
        "also",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "because",
        "been",
        "before",
        "being",
        "between",
        "both",
        "but",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "each",
        "for",
        "from",
        "had",
        "has",
        "have",
        "he",
        "her",
        "here",
        "his",
        "how",
        "however",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "may",
        "might",
        "more",
        "most",
        "must",
        "no",
        "not",
        "of",
        "on",
        "or",
        "other",
        "our",
        "per",
        "she",
        "should",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "under",
        "unless",
        "use",
        "used",
        "uses",
        "using",
        "via",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "whom",
        "why",
        "will",
        "with",
        "would",
        "you",
        "your",
    }
)

_COMMON_CAPITALIZED = frozenset(
    {
        "a",
        "after",
        "all",
        "an",
        "and",
        "as",
        "at",
        "because",
        "before",
        "both",
        "but",
        "by",
        "each",
        "every",
        "for",
        "from",
        "however",
        "if",
        "in",
        "it",
        "its",
        "many",
        "most",
        "no",
        "not",
        "once",
        "only",
        "or",
        "such",
        "that",
        "the",
        "their",
        "then",
        "there",
        "these",
        "this",
        "those",
        "through",
        "to",
        "under",
        "unless",
        "use",
        "when",
        "where",
        "while",
        "with",
        "without",
    }
)


def _stem(token: str) -> str:
    if len(token) > 4 and token.endswith("ies"):
        token = f"{token[:-3]}y"
    elif len(token) > 5 and token.endswith("ing"):
        token = token[:-3]
    elif len(token) > 4 and token.endswith(("ed", "es")):
        token = token[:-2]
    elif len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        token = token[:-1]
    if len(token) > 6 and token.endswith(("able", "ible")):
        token = token[:-4]
    return token


def _tokens(text: str) -> set[str]:
    return {
        _stem(token)
        for token in _TOKEN.findall(text.lower())
        if len(token) > 1 and token not in _STOPWORDS
    }


def _normalized_duration(match: re.Match[str]) -> str:
    value = match.group("value")
    unit = match.group("unit").lower().rstrip("s")
    aliases = {
        "second": "s",
        "minute": "m",
        "hour": "h",
        "day": "d",
        "week": "w",
        "year": "y",
    }
    return f"{value}{aliases.get(unit, unit)}"


def _hard_facts(text: str) -> list[tuple[str, str]]:
    facts: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()

    def add(kind: str, value: str) -> None:
        value = value.strip()
        if not value:
            return
        key = (kind, value.lower())
        if key not in seen:
            seen.add(key)
            facts.append(key)

    for match in _SEMVER.findall(text):
        add("version", match)
    for match in _VERSION.findall(text):
        add("version", match)
    for match in _DURATION.finditer(text):
        add("number", _normalized_duration(match))
    for match in _NUMBER.findall(text):
        add("number", match)
    for match in _IDENTIFIER.findall(text):
        add("identifier", match)
    for match in _ASSIGNMENT.findall(text):
        add("identifier", match)
    for groups in _QUOTED.findall(text):
        add("quote", next((value for value in groups if value), ""))
    for token in _CAPITALIZED.findall(text):
        if len(token) > 1 and token.lower() not in _COMMON_CAPITALIZED:
            add("name", token)
    return facts


def grounding_gaps(
    claim_text: str, evidence_texts: Sequence[str], query_text: str = ""
) -> list[str]:
    """Return hard facts/terms in ``claim_text`` absent from the evidence.

    Named entities that already appear in the user query are accepted as
    context references (for example "Vault" or "Pod"), while numeric,
    version, identifier, quote, and content-support checks remain scoped to
    the cited evidence. Empty list means the claim passed the conservative
    lexical grounding guard.
    """
    if not claim_text.strip():
        return ["empty claim"]
    if not evidence_texts:
        return ["no cited evidence"]
    evidence_blob = "\n".join(evidence_texts)
    evidence_lower = evidence_blob.lower()
    evidence_words = set(_TOKEN.findall(evidence_lower))
    evidence_tokens = _tokens(evidence_blob)
    evidence_compact = re.sub(r"[^a-z0-9]", "", evidence_lower)
    query_lower = query_text.lower()
    query_words = set(_TOKEN.findall(query_lower))
    query_tokens = _tokens(query_text)
    query_compact = re.sub(r"[^a-z0-9]", "", query_lower)
    evidence_numbers = {match.lower() for match in _NUMBER.findall(evidence_blob)}
    evidence_numbers.update(
        _normalized_duration(match) for match in _DURATION.finditer(evidence_blob)
    )

    gaps: list[str] = []
    for kind, value in _hard_facts(claim_text):
        lowered = value.lower()
        if kind == "number":
            normalized = lowered.rstrip("%")
            if lowered not in evidence_numbers and normalized not in evidence_numbers:
                gaps.append(f"number:{value}")
        elif kind == "version":
            if lowered not in evidence_lower:
                gaps.append(f"version:{value}")
        elif kind == "identifier":
            if lowered not in evidence_lower and lowered.replace("_", "") not in evidence_compact:
                gaps.append(f"identifier:{value}")
        elif kind == "quote":
            if lowered not in evidence_lower:
                gaps.append(f"quote:{value}")
        else:
            stemmed = _stem(lowered)
            known_name = (
                lowered in evidence_words
                or stemmed in evidence_tokens
                or lowered.replace("_", "") in evidence_compact
                or lowered in query_words
                or stemmed in query_tokens
                or lowered.replace("_", "") in query_compact
            )
            if not known_name:
                gaps.append(f"name:{value}")

    claim_tokens = _tokens(claim_text)
    if claim_tokens:
        overlap = claim_tokens & evidence_tokens
        coverage = len(overlap) / len(claim_tokens)
        if coverage < 0.4 and len(overlap) < 2:
            missing = sorted(claim_tokens - evidence_tokens)
            gaps.append(f"lexical:{','.join(missing[:4])}")
    return gaps


def is_grounded(claim_text: str, evidence_texts: Sequence[str], query_text: str = "") -> bool:
    return not grounding_gaps(claim_text, evidence_texts, query_text)
