"""Unit tests for synthesis parsing and citation normalization."""

from __future__ import annotations

from src.agent.llm import Claim, _normalize_claim_citations, extract_json
from src.retrieval.models import EvidenceItem


def evidence(evidence_id: str) -> EvidenceItem:
    return EvidenceItem(
        evidence_id=evidence_id,
        source_type="chunk",
        text="evidence text",
        score=1.0,
    )


def test_normalize_claim_citations_restores_missing_prefix() -> None:
    items = [evidence("chunk:abc-123"), evidence("path:def-456")]
    claims = [
        Claim(text="first", citation_ids=["abc-123", "path:def-456"]),
    ]

    normalized = _normalize_claim_citations(claims, items)

    assert normalized[0].citation_ids == ["chunk:abc-123", "path:def-456"]


def test_normalize_claim_citations_leaves_unknown_and_colliding_suffixes() -> None:
    items = [evidence("chunk:same"), evidence("edge:same")]
    claims = [
        Claim(text="first", citation_ids=["same", "unknown"]),
    ]

    normalized = _normalize_claim_citations(claims, items)

    assert normalized[0].citation_ids == ["same", "unknown"]


def test_extract_json_accepts_fenced_and_embedded_objects() -> None:
    assert extract_json('```json\n{"answer": "ok"}\n```') == {"answer": "ok"}
    assert extract_json('prefix {"answer": "ok", "nested": {"x": 1}} suffix') == {
        "answer": "ok",
        "nested": {"x": 1},
    }
