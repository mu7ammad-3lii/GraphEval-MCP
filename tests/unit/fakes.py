"""In-memory test doubles for the resolver and ingestion pipeline."""

from __future__ import annotations

from types import TracebackType
from uuid import UUID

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


class FakeEntityRepository:
    """Dict-backed :class:`EntityRepository` with configurable neighbour hits."""

    def __init__(self) -> None:
        self.entities: dict[UUID, CanonicalEntity] = {}
        self.aliases: dict[tuple[str, NodeLabel, str], UUID] = {}
        self.nearest_matches: list[EntityMatch] = []

    def find_alias(
        self, tenant_id: str, entity_type: NodeLabel, normalized_name: str
    ) -> CanonicalEntity | None:
        canonical_id = self.aliases.get((tenant_id, entity_type, normalized_name))
        return self.entities.get(canonical_id) if canonical_id else None

    def get_by_id(self, tenant_id: str, canonical_id: UUID) -> CanonicalEntity | None:
        entity = self.entities.get(canonical_id)
        if entity is not None and entity.tenant_id == tenant_id:
            return entity
        return None

    def nearest(
        self,
        tenant_id: str,
        entity_type: NodeLabel,
        embedding: list[float],
        *,
        limit: int = 1,
    ) -> list[EntityMatch]:
        return self.nearest_matches[:limit]

    def insert_entity(self, entity: CanonicalEntity) -> None:
        self.entities[entity.id] = entity

    def upsert_alias(
        self,
        tenant_id: str,
        entity_type: NodeLabel,
        alias_normalized: str,
        canonical_id: UUID,
    ) -> None:
        self.aliases.setdefault((tenant_id, entity_type, alias_normalized), canonical_id)


class FakeStore:
    """Shared mutable state backing a sequence of fake units of work."""

    def __init__(self) -> None:
        self.entities = FakeEntityRepository()
        self.documents: dict[UUID, DocumentRecord] = {}
        self.chunks: dict[UUID, ChunkRecord] = {}
        self.edges: dict[UUID, EdgeRecord] = {}
        self.events: list[OutboxEvent] = []
        self.links: set[tuple[UUID, UUID]] = set()


class FakeUnitOfWork:
    def __init__(self, store: FakeStore) -> None:
        self._store = store
        self.committed = False
        self.rolled_back = False

    @property
    def entities(self) -> FakeEntityRepository:
        return self._store.entities

    def document_exists(self, tenant_id: str, content_hash: str) -> bool:
        return any(
            doc.tenant_id == tenant_id and doc.content_hash == content_hash
            for doc in self._store.documents.values()
        )

    def insert_document(self, document: DocumentRecord) -> None:
        self._store.documents.setdefault(document.id, document)

    def insert_chunk(self, chunk: ChunkRecord) -> None:
        self._store.chunks.setdefault(chunk.id, chunk)

    def link_chunk_entity(self, chunk_id: UUID, canonical_id: UUID) -> None:
        self._store.links.add((chunk_id, canonical_id))

    def insert_edge(self, edge: EdgeRecord) -> None:
        self._store.edges.setdefault(edge.id, edge)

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


__all__ = [
    "EmbeddingProvider",
    "FakeEntityRepository",
    "FakeStore",
    "FakeUnitOfWork",
    "FakeUnitOfWorkFactory",
    "StaticEmbeddingProvider",
]


def make_settings(**overrides: object) -> object:
    from src.config import Settings

    values: dict[str, object] = {
        "_env_file": None,
        "embedding_provider": "fake",
        "embedding_dims": 4,
        "chunk_size": 10,
        "chunk_overlap": 2,
        "merge_threshold": 0.92,
        "review_threshold": 0.85,
    }
    values.update(overrides)
    return Settings(**values)  # type: ignore[arg-type]


def make_match(entity: CanonicalEntity, similarity: float) -> EntityMatch:
    return EntityMatch(entity=entity, similarity=similarity)


def make_entity(
    *,
    tenant_id: str = "t",
    entity_type: NodeLabel = "Entity",
    name: str = "Acme",
    normalized: str | None = None,
    needs_review: bool = False,
    canonical_id: UUID | None = None,
) -> CanonicalEntity:
    from uuid import uuid4

    return CanonicalEntity(
        id=canonical_id or uuid4(),
        tenant_id=tenant_id,
        entity_type=entity_type,
        canonical_name=name,
        normalized_name=normalized or name.casefold(),
        needs_review=needs_review,
        lineage={},
        embedding=None,
    )
