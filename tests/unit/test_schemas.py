"""Unit tests for strict ontology validation."""

from __future__ import annotations

import pytest
from pydantic import ValidationError
from src.ingestion.schemas import (
    ExtractedEdge,
    ExtractedEntity,
    IngestionDocument,
)


def test_duplicate_entity_declaration_rejected() -> None:
    with pytest.raises(ValidationError):
        IngestionDocument(
            tenant_id="t",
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
            tenant_id="t",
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
            tenant_id="t",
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


def test_valid_document_accepted() -> None:
    doc = IngestionDocument(
        tenant_id="t",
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
            )
        ],
    )
    assert len(doc.entities) == 2
