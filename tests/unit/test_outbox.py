"""Unit tests for outbox event payloads."""

from __future__ import annotations

from uuid import uuid4

from src.ingestion.models import CanonicalEntity, EdgeRecord
from src.ingestion.outbox import EDGE_UPSERT, ENTITY_UPSERT, edge_event, entity_event


def test_entity_event_payload() -> None:
    entity_id = uuid4()
    entity = CanonicalEntity(
        id=entity_id,
        tenant_id="t1",
        entity_type="Component",
        canonical_name="Alpha Service",
        normalized_name="alpha service",
        needs_review=True,
        lineage={},
    )

    event = entity_event(entity)

    assert event.event_type == ENTITY_UPSERT
    assert event.aggregate_id == entity_id
    assert event.payload["canonical_id"] == str(entity_id)
    assert event.payload["entity_type"] == "Component"
    assert event.payload["needs_review"] is True


def test_edge_event_payload() -> None:
    src, dst = uuid4(), uuid4()
    edge = EdgeRecord(
        id=uuid4(),
        tenant_id="t1",
        src_id=src,
        dst_id=dst,
        rel_type="DEPENDS_ON",
        properties={"weight": 2},
    )

    event = edge_event(edge)

    assert event.event_type == EDGE_UPSERT
    assert event.payload["src_id"] == str(src)
    assert event.payload["dst_id"] == str(dst)
    assert event.payload["rel_type"] == "DEPENDS_ON"
    assert event.payload["properties"] == {"weight": 2}
