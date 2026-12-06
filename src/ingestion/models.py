"""Internal data-transfer objects shared across the ingestion pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal
from uuid import UUID

NodeLabel = Literal["Entity", "Component", "Policy", "Record"]
RelationType = Literal["DEPENDS_ON", "GOVERNED_BY", "CONTAINS", "AFFECTS"]

NODE_LABELS: frozenset[str] = frozenset({"Entity", "Component", "Policy", "Record"})
RELATION_TYPES: frozenset[str] = frozenset({"DEPENDS_ON", "GOVERNED_BY", "CONTAINS", "AFFECTS"})


@dataclass(frozen=True, slots=True)
class CanonicalEntity:
    """A tenant-scoped canonical entity (source of truth in PostgreSQL)."""

    id: UUID
    tenant_id: str
    entity_type: NodeLabel
    canonical_name: str
    normalized_name: str
    needs_review: bool = False
    merged_into: UUID | None = None
    lineage: dict[str, Any] = field(default_factory=dict)
    embedding: list[float] | None = None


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
    id: UUID
    tenant_id: str
    title: str
    source_uri: str | None
    content_hash: str
    text: str


@dataclass(frozen=True, slots=True)
class ChunkRecord:
    id: UUID
    document_id: UUID
    tenant_id: str
    chunk_index: int
    text: str
    embedding: list[float]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class EdgeRecord:
    id: UUID
    tenant_id: str
    src_id: UUID
    dst_id: UUID
    rel_type: RelationType
    properties: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class OutboxEvent:
    tenant_id: str
    aggregate_type: str
    aggregate_id: UUID
    event_type: str
    payload: dict[str, Any]


@dataclass(frozen=True, slots=True)
class IngestResult:
    document_id: UUID
    chunk_count: int
    entity_count: int
    edge_count: int
    duplicate: bool = False
