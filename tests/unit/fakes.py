"""In-memory test doubles for the resolver and ingestion pipeline (v3)."""

from __future__ import annotations

from types import TracebackType
from uuid import UUID, uuid4

from src.config import Settings
from src.ingestion.models import (
    CanonicalEntity,
    ChunkRecord,
    DocumentRecord,
    EdgeRecord,
    EntityMatch,
    NodeLabel,
    OutboxEvent,
)
from src.providers.base import EmbeddingProvider


class StaticEmbeddingProvider:
    """Returns a fixed, short vector per text; dimensions are irrelevant in-memory."""

    def __init__(self, dims: int = 4) -> None:
        self._dims = dims

    @property
    def model_id(self) -> str:
        return "static"

    @property
    def dims(self) -> int:
        return self._dims

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [[float(len(text)), 1.0, 0.0, 0.0][: self._dims] for text in texts]


class AliasRecord:
    def __init__(self, canonical_id: UUID, confidence: float, source: str) -> None:
        self.canonical_id = canonical_id
        self.confidence = confidence
        self.source = source


class FakeEntityRepository:
    """Dict-backed :class:`EntityRepository` with configurable neighbour hits."""

    def __init__(self) -> None:
        self.entities: dict[UUID, CanonicalEntity] = {}
        self.aliases: dict[tuple[UUID, NodeLabel, str], AliasRecord] = {}
        self.nearest_matches: list[EntityMatch] = []

    def find_alias(
        self, tenant_id: UUID, entity_type: NodeLabel, normalized_name: str
    ) -> CanonicalEntity | None:
        record = self.aliases.get((tenant_id, entity_type, normalized_name))
        return self.entities.get(record.canonical_id) if record else None

    def get_by_id(self, tenant_id: UUID, canonical_id: UUID) -> CanonicalEntity | None:
        entity = self.entities.get(canonical_id)
        if entity is not None and entity.tenant_id == tenant_id:
            return entity
        return None

    def nearest(
        self,
        tenant_id: UUID,
        entity_type: NodeLabel,
        embedding: list[float],
        *,
        limit: int = 1,
    ) -> list[EntityMatch]:
        return self.nearest_matches[:limit]

    def insert_entity(self, entity: CanonicalEntity) -> None:
        self.entities[entity.canonical_id] = entity

    def upsert_alias(
        self,
        tenant_id: UUID,
        entity_type: NodeLabel,
        alias_normalized: str,
        canonical_id: UUID,
        *,
        confidence: float,
        source: str,
    ) -> None:
        self.aliases.setdefault(
            (tenant_id, entity_type, alias_normalized),
            AliasRecord(canonical_id, confidence, source),
        )


class FakeStore:
    """Shared mutable state backing a sequence of fake units of work."""

    def __init__(self) -> None:
        self.entities = FakeEntityRepository()
        self.documents: dict[tuple[UUID, str, int], DocumentRecord] = {}
        self.chunks: dict[UUID, ChunkRecord] = {}
        self.edges: dict[UUID, EdgeRecord] = {}
        self.events: list[OutboxEvent] = []


class FakeUnitOfWork:
    def __init__(self, store: FakeStore) -> None:
        self._store = store
        self.committed = False
        self.rolled_back = False

    @property
    def entities(self) -> FakeEntityRepository:
        return self._store.entities

    def document_version_exists(self, tenant_id: UUID, document_id: str, doc_version: int) -> bool:
        return (tenant_id, document_id, doc_version) in self._store.documents

    def latest_document_version(self, tenant_id: UUID, document_id: str) -> int:
        versions = [
            version
            for (tenant, document, version) in self._store.documents
            if tenant == tenant_id and document == document_id
        ]
        return max(versions, default=0)

    def insert_document(self, document: DocumentRecord) -> None:
        key = (document.tenant_id, document.document_id, document.doc_version)
        self._store.documents.setdefault(key, document)

    def insert_chunk(self, chunk: ChunkRecord) -> None:
        self._store.chunks.setdefault(chunk.chunk_id, chunk)

    def find_chunk_embedding(
        self, tenant_id: UUID, document_id: str, content_hash: str
    ) -> list[float] | None:
        matches = [
            chunk
            for chunk in self._store.chunks.values()
            if chunk.tenant_id == tenant_id
            and chunk.document_id == document_id
            and chunk.content_hash == content_hash
        ]
        if not matches:
            return None
        latest = max(matches, key=lambda chunk: chunk.doc_version)
        return list(latest.embedding)

    def list_document_edges(self, tenant_id: UUID, document_id: str) -> list[EdgeRecord]:
        return [
            edge
            for edge in self._store.edges.values()
            if edge.tenant_id == tenant_id and edge.document_id == document_id
        ]

    def insert_edge(self, edge: EdgeRecord) -> bool:
        existing = self._store.edges.get(edge.edge_id)
        if existing is None:
            for other in self._store.edges.values():
                if (
                    other.tenant_id == edge.tenant_id
                    and other.source_id == edge.source_id
                    and other.target_id == edge.target_id
                    and other.relation_type == edge.relation_type
                ):
                    return False
            self._store.edges[edge.edge_id] = edge
            return True
        if (
            existing.tenant_id == edge.tenant_id
            and existing.document_id == edge.document_id
            and existing.doc_version < edge.doc_version
        ):
            self._store.edges[edge.edge_id] = edge
            return True
        return False

    def delete_edge(self, tenant_id: UUID, edge_id: UUID) -> bool:
        existing = self._store.edges.get(edge_id)
        if existing is None or existing.tenant_id != tenant_id:
            return False
        del self._store.edges[edge_id]
        return True

    def enqueue_event(self, event: OutboxEvent) -> None:
        self._store.events.append(event)

    def commit(self) -> None:
        self.committed = True

    def rollback(self) -> None:
        self.rolled_back = True

    def __enter__(self) -> FakeUnitOfWork:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> bool | None:
        if exc_type is not None:
            self.rollback()
        return None


class FakeUnitOfWorkFactory:
    def __init__(self, store: FakeStore | None = None) -> None:
        self.store = store or FakeStore()
        self.units: list[FakeUnitOfWork] = []

    def __call__(self) -> FakeUnitOfWork:
        unit = FakeUnitOfWork(self.store)
        self.units.append(unit)
        return unit


def make_settings(**overrides: object) -> Settings:
    values: dict[str, object] = {
        "_env_file": None,
        "embedding_provider": "fake",
        "embedding_dims": 4,
        "chunk_size_tokens": 4,
        "chunk_overlap_tokens": 1,
        "merge_threshold": 0.92,
        "review_threshold": 0.85,
    }
    values.update(overrides)
    return Settings(**values)  # type: ignore[arg-type]


def make_match(entity: CanonicalEntity, similarity: float) -> EntityMatch:
    return EntityMatch(entity=entity, similarity=similarity)


def make_entity(
    *,
    tenant_id: UUID | None = None,
    entity_type: NodeLabel = "Entity",
    name: str = "Acme",
    normalized: str | None = None,
    needs_review: bool = False,
    merge_parent_id: UUID | None = None,
    canonical_id: UUID | None = None,
) -> CanonicalEntity:
    return CanonicalEntity(
        canonical_id=canonical_id or uuid4(),
        tenant_id=tenant_id or uuid4(),
        entity_type=entity_type,
        canonical_name=name,
        normalized_name=normalized or name.casefold(),
        name_embedding=[0.0, 1.0, 0.0, 0.0],
        metadata={},
        needs_review=needs_review,
        merge_parent_id=merge_parent_id,
    )


__all__ = [
    "EmbeddingProvider",
    "FakeEntityRepository",
    "FakeStore",
    "FakeUnitOfWork",
    "FakeUnitOfWorkFactory",
    "StaticEmbeddingProvider",
    "make_entity",
    "make_match",
    "make_settings",
]
