"""Internal data-transfer objects shared across the ingestion pipeline (v3)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal
from uuid import UUID

NodeLabel = Literal["Entity", "Component", "Policy", "Record"]
RelationType = Literal["DEPENDS_ON", "GOVERNED_BY", "CONTAINS", "AFFECTS"]
AggregateType = Literal["ENTITY", "EDGE"]
Operation = Literal["UPSERT", "DELETE"]

NODE_LABELS: frozenset[str] = frozenset({"Entity", "Component", "Policy", "Record"})
RELATION_TYPES: frozenset[str] = frozenset({"DEPENDS_ON", "GOVERNED_BY", "CONTAINS", "AFFECTS"})
ALIAS_SOURCES: frozenset[str] = frozenset({"exact", "ann_auto", "human_approved"})


@dataclass(frozen=True, slots=True)
class CanonicalEntity:
    """A tenant-scoped canonical entity (source of truth in PostgreSQL)."""

    canonical_id: UUID
    tenant_id: UUID
    entity_type: NodeLabel
    canonical_name: str
    normalized_name: str
    name_embedding: list[float] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    needs_review: bool = False
    merge_parent_id: UUID | None = None


@dataclass(frozen=True, slots=True)
class EntityMatch:
    """A nearest-neighbour hit returned by the vector index."""

    entity: CanonicalEntity
    similarity: float


@dataclass(frozen=True, slots=True)
class ResolvedEntity:
    """Outcome of running a single candidate through the resolver."""

    entity: CanonicalEntity
    created: bool
    merged: bool
    similarity: float | None = None


@dataclass(frozen=True, slots=True)
class DocumentRecord:
    """A versioned document identity; chunk rows hang off this."""

    tenant_id: UUID
    document_id: str
    doc_version: int
    title: str
    source_uri: str | None
    content_hash: str
    text: str


@dataclass(frozen=True, slots=True)
class ChunkRecord:
    chunk_id: UUID
    tenant_id: UUID
    document_id: str
    doc_version: int
    chunk_index: int
    content: str
    content_hash: str
    embedding: list[float]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class EdgeRecord:
    edge_id: UUID
    tenant_id: UUID
    document_id: str
    doc_version: int
    source_id: UUID
    target_id: UUID
    relation_type: RelationType
    evidence_chunk_id: UUID
    weight: float = 1.0
    properties: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class OutboxEvent:
    tenant_id: UUID
    aggregate_type: AggregateType
    aggregate_id: UUID
    operation: Operation
    payload: dict[str, Any]


@dataclass(frozen=True, slots=True)
class IngestResult:
    tenant_id: UUID
    document_id: str
    doc_version: int
    chunk_count: int
    entity_count: int
    edge_count: int
    duplicate: bool = False
