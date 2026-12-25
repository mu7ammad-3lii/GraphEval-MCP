"""Outbox event construction for the Postgres -> Neo4j projection (v3)."""

from __future__ import annotations

from uuid import UUID

from src.ingestion.models import (
    AggregateType,
    CanonicalEntity,
    EdgeRecord,
    Operation,
    OutboxEvent,
)

ENTITY: AggregateType = "ENTITY"
EDGE: AggregateType = "EDGE"
UPSERT: Operation = "UPSERT"
DELETE: Operation = "DELETE"


def entity_event(entity: CanonicalEntity) -> OutboxEvent:
    """Build an idempotent entity UPSERT event."""
    return OutboxEvent(
        tenant_id=entity.tenant_id,
        aggregate_type=ENTITY,
        aggregate_id=entity.canonical_id,
        operation=UPSERT,
        payload={
            "tenant_id": str(entity.tenant_id),
            "canonical_id": str(entity.canonical_id),
            "entity_type": entity.entity_type,
            "canonical_name": entity.canonical_name,
            "normalized_name": entity.normalized_name,
            "needs_review": entity.needs_review,
            "metadata": entity.metadata,
        },
    )


def edge_event(edge: EdgeRecord) -> OutboxEvent:
    """Build an idempotent edge UPSERT event."""
    return OutboxEvent(
        tenant_id=edge.tenant_id,
        aggregate_type=EDGE,
        aggregate_id=edge.edge_id,
        operation=UPSERT,
        payload={
            "tenant_id": str(edge.tenant_id),
            "edge_id": str(edge.edge_id),
            "document_id": edge.document_id,
            "doc_version": edge.doc_version,
            "source_id": str(edge.source_id),
            "target_id": str(edge.target_id),
            "relation_type": edge.relation_type,
            "evidence_chunk_id": str(edge.evidence_chunk_id),
            "weight": edge.weight,
            "properties": edge.properties,
        },
    )


def entity_delete_event(tenant_id: UUID, canonical_id: UUID) -> OutboxEvent:
    """Build an entity DELETE event (used for explicit entity removal)."""
    return OutboxEvent(
        tenant_id=tenant_id,
        aggregate_type=ENTITY,
        aggregate_id=canonical_id,
        operation=DELETE,
        payload={"tenant_id": str(tenant_id), "canonical_id": str(canonical_id)},
    )


def edge_delete_event(tenant_id: UUID, edge_id: UUID, relation_type: str) -> OutboxEvent:
    """Build an edge DELETE event (used for explicit edge removal)."""
    return OutboxEvent(
        tenant_id=tenant_id,
        aggregate_type=EDGE,
        aggregate_id=edge_id,
        operation=DELETE,
        payload={
            "tenant_id": str(tenant_id),
            "edge_id": str(edge_id),
            "relation_type": relation_type,
        },
    )
