"""Unit tests for strict ontology validation (v3)."""

from __future__ import annotations

from uuid import UUID, uuid4

import pytest
from pydantic import ValidationError
from src.ingestion.schemas import ExtractedEdge, ExtractedEntity, IngestionDocument


def _tenant() -> UUID:
    return uuid4()


def test_duplicate_entity_declaration_rejected() -> None:
    with pytest.raises(ValidationError):
        IngestionDocument(
            tenant_id=_tenant(),
            title="doc",
            text="body",
            entities=[
                ExtractedEntity(name="Acme", entity_type="Entity"),
                ExtractedEntity(name="ACME", entity_type="Entity"),
            ],
        )


def test_edge_to_undeclared_entity_rejected() -> None:
    with pytest.raises(ValidationError):
        IngestionDocument(
            tenant_id=_tenant(),
            title="doc",
            text="body",
            entities=[ExtractedEntity(name="Acme", entity_type="Entity")],
            edges=[
                ExtractedEdge(
                    source="Acme",
                    target="Ghost",
                    rel_type="DEPENDS_ON",
                    source_type="Entity",
                    target_type="Entity",
                )
            ],
        )


def test_edge_type_mismatch_rejected() -> None:
    with pytest.raises(ValidationError):
        IngestionDocument(
            tenant_id=_tenant(),
            title="doc",
            text="body",
            entities=[ExtractedEntity(name="Acme", entity_type="Entity")],
            edges=[
                ExtractedEdge(
                    source="Acme",
                    target="Acme",
                    rel_type="DEPENDS_ON",
                    source_type="Component",
                    target_type="Entity",
                )
            ],
        )


def test_unknown_relation_type_rejected() -> None:
    with pytest.raises(ValidationError):
        ExtractedEdge(
            source="A",
            target="B",
            rel_type="HATES",  # type: ignore[arg-type]
            source_type="Entity",
            target_type="Entity",
        )


def test_self_loop_rejected() -> None:
    with pytest.raises(ValidationError):
        ExtractedEdge(
            source="Acme",
            target="ACME",
            rel_type="DEPENDS_ON",
            source_type="Entity",
            target_type="Entity",
        )


def test_negative_evidence_index_rejected() -> None:
    with pytest.raises(ValidationError):
        ExtractedEdge(
            source="A",
            target="B",
            rel_type="DEPENDS_ON",
            source_type="Entity",
            target_type="Entity",
            evidence_chunk_index=-1,
        )


def test_valid_document_accepted() -> None:
    doc = IngestionDocument(
        tenant_id=_tenant(),
        document_id="doc-1",
        doc_version=2,
        title="doc",
        text="body",
        entities=[
            ExtractedEntity(name="Alpha", entity_type="Component"),
            ExtractedEntity(name="Policy", entity_type="Policy"),
        ],
        edges=[
            ExtractedEdge(
                source="Alpha",
                target="Policy",
                rel_type="GOVERNED_BY",
                source_type="Component",
                target_type="Policy",
                evidence_chunk_index=1,
                weight=3.0,
            )
        ],
    )
    assert len(doc.entities) == 2
    assert doc.doc_version == 2
    assert doc.edges[0].weight == 3.0
