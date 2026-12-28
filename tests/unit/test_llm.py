"""Unit tests for synthesis parsing and citation normalization."""

from __future__ import annotations

from src.agent.llm import (
    Claim,
    SynthesisOutput,
    _claims_from_generated,
    _messages,
    _normalize_claim_citations,
    extract_json,
)
from src.retrieval.models import EvidenceItem


def evidence(evidence_id: str, text: str = "evidence text") -> EvidenceItem:
    return EvidenceItem(
        evidence_id=evidence_id,
        source_type="chunk",
        text=text,
        score=1.0,
    )


def test_synthesis_output_coerces_legacy_claim_objects() -> None:
    output = SynthesisOutput.model_validate(
        {
            "claims": [
                "Alpha is governed [E1].",
                {"text": "Beta is linked.", "citation_ids": ["E2"]},
            ],
            "confidence": 0.8,
        }
    )

    assert output.claims == ["Alpha is governed [E1].", "Beta is linked. [E2]"]


def test_claims_from_generated_resolves_aliases_to_canonical_ids() -> None:
    chunk_id = "11111111-1111-1111-1111-111111111111"
    path_id = "a" * 24
    items = [evidence(f"chunk:{chunk_id}"), evidence(f"path:{path_id}")]
    claims = _claims_from_generated(
        [
            "Alpha is governed [E1].",
            "Beta reaches gamma [E2][e1].",
            f"Legacy marker [chunk:{chunk_id}].",
            f"Literal id [path:{path_id}].",
        ],
        items,
    )

    assert claims[0].text == "Alpha is governed."
    assert claims[0].citation_ids == [f"chunk:{chunk_id}"]
    assert claims[1].citation_ids == [f"path:{path_id}", f"chunk:{chunk_id}"]
    assert claims[2].citation_ids == [f"chunk:{chunk_id}"]
    assert claims[3].citation_ids == [f"path:{path_id}"]


def test_claims_from_generated_accepts_grouped_alias_lists() -> None:
    items = [evidence("chunk:a"), evidence("chunk:b"), evidence("chunk:c")]
    claims = _claims_from_generated(
        [
            "Alpha links to beta [E1, E2].",
            "Gamma links to alpha [e3; e1].",
            "Missing alias stays flagged [E2, E9].",
        ],
        items,
    )

    assert claims[0].text == "Alpha links to beta."
    assert claims[0].citation_ids == ["chunk:a", "chunk:b"]
    assert claims[1].citation_ids == ["chunk:c", "chunk:a"]
    assert claims[2].citation_ids == ["chunk:b", f"path:{'0' * 24}"]


def test_claims_from_generated_marks_missing_or_invented_aliases_invalid() -> None:
    items = [evidence("chunk:abc-123")]
    claims = _claims_from_generated(
        ["Uncited claim.", "Invented claim [E9]."],
        items,
    )

    assert claims[0].citation_ids == [f"path:{'0' * 24}"]
    assert claims[1].citation_ids == [f"path:{'0' * 24}"]


def test_messages_use_compact_aliases_and_claims_only_schema() -> None:
    messages = _messages("what governs alpha?", [evidence("chunk:abc-123", "Alpha text.")])
    system = str(messages[0].content)
    human = str(messages[1].content)

    assert "[E1] Alpha text." in human
    assert "chunk:abc-123" not in human
    assert '"claims"' in system
    assert '"answer"' not in system
    assert "confidence" in system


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
