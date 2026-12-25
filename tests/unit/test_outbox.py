"""Unit tests for outbox event payloads (v3)."""

from __future__ import annotations

from uuid import uuid4

from src.ingestion.models import CanonicalEntity, EdgeRecord
from src.ingestion.outbox import (
    DELETE,
    EDGE,
    ENTITY,
    UPSERT,
    edge_delete_event,
    edge_event,
    entity_delete_event,
    entity_event,
)


def test_entity_event_payload() -> None:
    tenant, canonical_id = uuid4(), uuid4()
    entity = CanonicalEntity(
        canonical_id=canonical_id,
        tenant_id=tenant,
        entity_type="Component",
        canonical_name="Alpha Service",
        normalized_name="alpha service",
        name_embedding=[0.0, 1.0],
        metadata={"decision": "new"},
        needs_review=True,
        merge_parent_id=None,
    )

    event = entity_event(entity)

    assert event.aggregate_type == ENTITY
    assert event.operation == UPSERT
    assert event.aggregate_id == canonical_id
    assert event.tenant_id == tenant
    assert event.payload["canonical_id"] == str(canonical_id)
    assert event.payload["entity_type"] == "Component"
    assert event.payload["needs_review"] is True
    assert event.payload["metadata"] == {"decision": "new"}


def test_edge_event_payload() -> None:
    tenant, src, dst, edge_id, chunk_id = uuid4(), uuid4(), uuid4(), uuid4(), uuid4()
    edge = EdgeRecord(
        edge_id=edge_id,
        tenant_id=tenant,
        document_id="doc-1",
        doc_version=2,
        source_id=src,
        target_id=dst,
        relation_type="DEPENDS_ON",
        evidence_chunk_id=chunk_id,
        weight=2.5,
        properties={"note": "x"},
    )

    event = edge_event(edge)

    assert event.aggregate_type == EDGE
    assert event.operation == UPSERT
    assert event.aggregate_id == edge_id
    assert event.payload["document_id"] == "doc-1"
    assert event.payload["doc_version"] == 2
    assert event.payload["source_id"] == str(src)
    assert event.payload["target_id"] == str(dst)
    assert event.payload["relation_type"] == "DEPENDS_ON"
    assert event.payload["weight"] == 2.5
    assert event.payload["properties"] == {"note": "x"}


def test_delete_events() -> None:
    tenant, canonical_id, edge_id = uuid4(), uuid4(), uuid4()

    entity_delete = entity_delete_event(tenant, canonical_id)
    edge_delete = edge_delete_event(tenant, edge_id, "AFFECTS")

    assert entity_delete.operation == DELETE
    assert entity_delete.payload["canonical_id"] == str(canonical_id)
    assert edge_delete.operation == DELETE
    assert edge_delete.payload["relation_type"] == "AFFECTS"
