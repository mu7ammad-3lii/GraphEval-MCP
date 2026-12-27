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
from src.ingestion.identity import query_version_identities, version_identity_allowed
from src.ingestion.models import CanonicalEntity, EntityMatch
from src.ingestion.normalization import normalize_name
from src.providers.base import EmbeddingProvider
from src.retrieval.models import LinkResult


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

    def link_query(
        self,
        directory: EntityDirectory,
        *,
        tenant_id: UUID,
        query: str,
        limit: int = 10,
        embedding: list[float] | None = None,
    ) -> LinkResult:
        normalized = normalize_name(query)
        if not normalized:
            return LinkResult(entities=(), confidence=0.0, method="none")

        query_identities = query_version_identities(query)
        exact = [
            entity
            for entity in directory.find_by_text(tenant_id, normalized, limit=limit)
            if version_identity_allowed(query_identities, entity.canonical_name)
        ]
        if exact:
            return LinkResult(
                entities=tuple(_dedupe(exact)[:limit]),
                confidence=1.0,
                method="exact",
            )

        vector = embedding if embedding is not None else self._embedder.embed([query])[0]
        matches = [
            match
            for match in directory.nearest(
                tenant_id,
                vector,
                min_similarity=self._link_threshold,
                limit=limit,
            )
            if version_identity_allowed(query_identities, match.entity.canonical_name)
        ]
        if not matches:
            return LinkResult(entities=(), confidence=0.0, method="none")

        confidence = max(match.similarity for match in matches)
        entities = _dedupe([match.entity for match in matches])[:limit]
        return LinkResult(
            entities=tuple(entities),
            confidence=max(0.0, min(1.0, confidence)),
            method="ann",
        )

    def link(
        self,
        directory: EntityDirectory,
        *,
        tenant_id: UUID,
        query: str,
        limit: int = 10,
    ) -> list[CanonicalEntity]:
        return list(
            self.link_query(directory, tenant_id=tenant_id, query=query, limit=limit).entities
        )


def _dedupe(entities: list[CanonicalEntity]) -> list[CanonicalEntity]:
    seen: set[UUID] = set()
    ordered: list[CanonicalEntity] = []
    for entity in entities:
        if entity.canonical_id in seen:
            continue
        seen.add(entity.canonical_id)
        ordered.append(entity)
    return ordered
