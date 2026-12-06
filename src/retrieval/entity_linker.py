"""Deterministic query->entity linking (no writes).

The linker first looks for canonical names / aliases literally present in the
normalized query (cheap and exact). Only when none are found does it fall back
to a tenant-wide embedding nearest-neighbour search gated by
``link_threshold``. This keeps query-time behaviour predictable and avoids
inventing entities from the query itself.
"""

from __future__ import annotations

from typing import Protocol
from uuid import UUID

from src.config import Settings
from src.ingestion.models import CanonicalEntity, EntityMatch
from src.ingestion.normalization import normalize_name
from src.providers.base import EmbeddingProvider


class EntityDirectory(Protocol):
    """Read-only entity lookups needed for query linking."""

    def find_by_text(
        self, tenant_id: UUID, normalized_query: str, *, limit: int = 10
    ) -> list[CanonicalEntity]: ...

    def nearest(
        self,
        tenant_id: UUID,
        embedding: list[float],
        *,
        min_similarity: float,
        limit: int = 10,
    ) -> list[EntityMatch]: ...


class QueryEntityLinker:
    """Resolves entities mentioned in a natural-language query."""

    def __init__(self, *, embedder: EmbeddingProvider, settings: Settings) -> None:
        self._embedder = embedder
        self._link_threshold = settings.link_threshold

    def link(
        self,
        directory: EntityDirectory,
        *,
        tenant_id: UUID,
        query: str,
        limit: int = 10,
    ) -> list[CanonicalEntity]:
        normalized = normalize_name(query)
        if not normalized:
            return []

        exact = directory.find_by_text(tenant_id, normalized, limit=limit)
        if exact:
            return _dedupe(exact)[:limit]

        embedding = self._embedder.embed([query])[0]
        matches = directory.nearest(
            tenant_id,
            embedding,
            min_similarity=self._link_threshold,
            limit=limit,
        )
        return _dedupe([match.entity for match in matches])[:limit]


def _dedupe(entities: list[CanonicalEntity]) -> list[CanonicalEntity]:
    seen: set[UUID] = set()
    ordered: list[CanonicalEntity] = []
    for entity in entities:
        if entity.canonical_id in seen:
            continue
        seen.add(entity.canonical_id)
        ordered.append(entity)
    return ordered
