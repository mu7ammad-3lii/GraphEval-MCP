"""Internal retrieval data-transfer objects (Phase 2)."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Literal
from uuid import UUID

from src.ingestion.models import CanonicalEntity

RetrievalKind = Literal["chunk", "path"]
EvidenceSource = Literal["chunk", "edge"]
LinkMethod = Literal["exact", "ann", "none"]


@dataclass(frozen=True, slots=True)
class ChunkHit:
    """A semantically ranked document chunk."""

    chunk_id: UUID
    document_id: str
    doc_version: int
    chunk_index: int
    content: str
    similarity: float
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class GraphNode:
    """A canonical graph node returned by a traversal."""

    canonical_id: UUID
    entity_type: str
    canonical_name: str


@dataclass(frozen=True, slots=True)
class GraphEdge:
    """A typed relationship between two canonical nodes."""

    source_id: UUID
    target_id: UUID
    relation_type: str
    weight: float = 1.0
    evidence_chunk_id: UUID | None = None
    edge_id: UUID | None = None


@dataclass(frozen=True, slots=True)
class GraphPath:
    """An ordered chain of nodes joined by typed relationships."""

    nodes: tuple[GraphNode, ...]
    edges: tuple[GraphEdge, ...]

    @property
    def path_id(self) -> str:
        parts: list[str] = []
        for index, node in enumerate(self.nodes):
            parts.append(str(node.canonical_id))
            if index < len(self.edges):
                parts.append(self.edges[index].relation_type)
        digest = hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()
        return digest[:24]

    def serialize(self) -> str:
        if not self.nodes:
            return ""
        text = self.nodes[0].canonical_name
        for edge, node in zip(self.edges, self.nodes[1:], strict=False):
            text += f" --{edge.relation_type}--> {node.canonical_name}"
        return text


@dataclass(frozen=True, slots=True)
class RetrievalItem:
    """A fused context item used internally by RRF and token packing."""

    item_id: str
    kind: RetrievalKind
    text: str
    score: float
    source: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class EvidenceItem:
    """A normalized evidence unit with citation identifiers."""

    evidence_id: str
    source_type: EvidenceSource
    text: str
    score: float
    node_ids: tuple[UUID, ...] = ()
    chunk_ids: tuple[UUID, ...] = ()
    edge_ids: tuple[UUID, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "evidence_id": self.evidence_id,
            "source_type": self.source_type,
            "text": self.text,
            "score": round(self.score, 6),
            "node_ids": [str(item) for item in self.node_ids],
            "chunk_ids": [str(item) for item in self.chunk_ids],
            "edge_ids": [str(item) for item in self.edge_ids],
            "metadata": self.metadata,
        }


@dataclass(frozen=True, slots=True)
class LinkResult:
    """Entities resolved from a query, with the linking confidence."""

    entities: tuple[CanonicalEntity, ...]
    confidence: float
    method: LinkMethod


@dataclass(frozen=True, slots=True)
class HybridContext:
    """A token-budgeted, RRF-fused context window."""

    query: str
    items: tuple[EvidenceItem, ...]
    linked_entities: tuple[GraphNode, ...]
    token_estimate: int
    truncated: bool
    link_confidence: float = 0.0
    retrieval_mode: str = "HYBRID_GRAPH"
    max_vector_similarity: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "linked_entities": [
                {
                    "canonical_id": str(node.canonical_id),
                    "entity_type": node.entity_type,
                    "canonical_name": node.canonical_name,
                }
                for node in self.linked_entities
            ],
            "context": [item.to_dict() for item in self.items],
            "token_estimate": self.token_estimate,
            "truncated": self.truncated,
            "link_confidence": round(self.link_confidence, 6),
            "retrieval_mode": self.retrieval_mode,
            "max_vector_similarity": round(self.max_vector_similarity, 6),
        }
