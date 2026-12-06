"""Outbox event construction for the Postgres -> Neo4j projection."""

from __future__ import annotations

from src.ingestion.models import CanonicalEntity, EdgeRecord, OutboxEvent

ENTITY_UPSERT = "entity.upsert"
EDGE_UPSERT = "edge.upsert"


def entity_event(entity: CanonicalEntity) -> OutboxEvent:
    """Build an idempotent entity-upsert event payload."""
    return OutboxEvent(
        tenant_id=entity.tenant_id,
        aggregate_type="canonical_entity",
        aggregate_id=entity.id,
        event_type=ENTITY_UPSERT,
        payload={
            "tenant_id": entity.tenant_id,
            "canonical_id": str(entity.id),
            "entity_type": entity.entity_type,
            "canonical_name": entity.canonical_name,
            "normalized_name": entity.normalized_name,
            "needs_review": entity.needs_review,
        },
    )


def edge_event(edge: EdgeRecord) -> OutboxEvent:
    """Build an idempotent edge-upsert event payload."""
    return OutboxEvent(
        tenant_id=edge.tenant_id,
        aggregate_type="edge",
        aggregate_id=edge.id,
        event_type=EDGE_UPSERT,
        payload={
            "tenant_id": edge.tenant_id,
            "edge_id": str(edge.id),
            "src_id": str(edge.src_id),
            "dst_id": str(edge.dst_id),
            "rel_type": edge.rel_type,
            "properties": edge.properties,
        },
    )
