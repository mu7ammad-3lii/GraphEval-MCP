"""Two-stage, tenant-scoped entity resolution (v3).

Stage 1 is an exact alias lookup (O(1)). Stage 2 is a type-scoped nearest
neighbour search over pgvector embeddings (top-3). The confidence bands map to:

* ``similarity >= merge_threshold``  -> auto-link, record alias (``ann_auto``)
* ``review_threshold <= similarity`` -> mint a review entity whose
  ``merge_parent_id`` points at the candidate for operator confirmation
* otherwise                          -> mint a fresh, deterministic entity
"""

from __future__ import annotations

from typing import Protocol
from uuid import UUID, uuid5

from src.config import Settings
from src.ingestion.identity import (
    structured_identities_conflict,
    version_identities_conflict,
)
from src.ingestion.models import (
    CanonicalEntity,
    EntityMatch,
    NodeLabel,
    ResolvedEntity,
)
from src.ingestion.normalization import normalize_name
from src.providers.base import EmbeddingProvider


class EntityRepository(Protocol):
    """Persistence operations required by the resolver."""

    def find_alias(
        self, tenant_id: UUID, entity_type: NodeLabel, normalized_name: str
    ) -> CanonicalEntity | None: ...

    def get_by_id(self, tenant_id: UUID, canonical_id: UUID) -> CanonicalEntity | None: ...

    def nearest(
        self,
        tenant_id: UUID,
        entity_type: NodeLabel,
        embedding: list[float],
        *,
        limit: int = 1,
    ) -> list[EntityMatch]: ...

    def insert_entity(self, entity: CanonicalEntity) -> None: ...

    def upsert_alias(
        self,
        tenant_id: UUID,
        entity_type: NodeLabel,
        alias_normalized: str,
        canonical_id: UUID,
        *,
        confidence: float,
        source: str,
    ) -> None: ...


class EntityResolver:
    """Resolves candidate names into canonical, deterministic entity IDs."""

    def __init__(self, *, embedder: EmbeddingProvider, settings: Settings) -> None:
        self._embedder = embedder
        self._merge_threshold = settings.merge_threshold
        self._review_threshold = settings.review_threshold
        self._namespace = settings.uuid_namespace

    def mint_id(self, tenant_id: UUID, entity_type: NodeLabel, normalized_name: str) -> UUID:
        """Deterministically derive an entity id from its identity tuple."""
        return uuid5(self._namespace, f"{tenant_id}|{entity_type}:{normalized_name}")

    def resolve(
        self,
        repo: EntityRepository,
        *,
        tenant_id: UUID,
        entity_type: NodeLabel,
        name: str,
        aliases: list[str] | None = None,
    ) -> ResolvedEntity:
        """Resolve ``name`` to a canonical entity, creating/merging as needed."""
        normalized = normalize_name(name)
        if not normalized:
            raise ValueError(f"entity name {name!r} normalizes to an empty string")

        declared_aliases = self._normalized_aliases(normalized, aliases or [])

        # Stage 1: exact alias lookup (primary name first).
        for alias in declared_aliases:
            existing = repo.find_alias(tenant_id, entity_type, alias)
            if existing is not None:
                self._register_aliases(
                    repo,
                    tenant_id,
                    entity_type,
                    declared_aliases,
                    existing.canonical_id,
                    confidence=1.0,
                    source="exact",
                )
                return ResolvedEntity(entity=existing, created=False, merged=False, similarity=1.0)

        # Deterministic mint (also enables safe idempotent re-ingestion).
        candidate_id = self.mint_id(tenant_id, entity_type, normalized)
        existing = repo.get_by_id(tenant_id, candidate_id)
        if existing is not None:
            self._register_aliases(
                repo,
                tenant_id,
                entity_type,
                declared_aliases,
                existing.canonical_id,
                confidence=1.0,
                source="exact",
            )
            return ResolvedEntity(entity=existing, created=False, merged=False, similarity=1.0)

        # Stage 2: type-scoped embedding nearest neighbour (top-3).
        embedding = self._embedder.embed([normalized])[0]
        matches = repo.nearest(tenant_id, entity_type, embedding, limit=3)
        best = matches[0] if matches else None
        version_conflict = best is not None and version_identities_conflict(
            name, best.entity.canonical_name
        )
        identifier_conflict = best is not None and structured_identities_conflict(
            name, best.entity.canonical_name
        )
        hard_conflict = version_conflict or identifier_conflict

        if (
            best is not None
            and not hard_conflict
            and best.similarity >= self._merge_threshold
        ):
            self._register_aliases(
                repo,
                tenant_id,
                entity_type,
                declared_aliases,
                best.entity.canonical_id,
                confidence=best.similarity,
                source="ann_auto",
            )
            return ResolvedEntity(
                entity=best.entity,
                created=False,
                merged=True,
                similarity=best.similarity,
            )

        needs_review = (
            best is not None
            and not hard_conflict
            and best.similarity >= self._review_threshold
        )
        decision = (
            "version_conflict"
            if version_conflict
            else "identifier_conflict"
            if identifier_conflict
            else "review"
            if needs_review
            else "new"
        )
        entity = CanonicalEntity(
            canonical_id=candidate_id,
            tenant_id=tenant_id,
            entity_type=entity_type,
            canonical_name=name.strip(),
            normalized_name=normalized,
            name_embedding=embedding,
            needs_review=needs_review,
            merge_parent_id=best.entity.canonical_id if needs_review and best else None,
            metadata={
                "decision": decision,
                "nearest_similarity": best.similarity if best else None,
                "nearest_ids": [str(match.entity.canonical_id) for match in matches],
            },
        )
        repo.insert_entity(entity)
        self._register_aliases(
            repo,
            tenant_id,
            entity_type,
            declared_aliases,
            entity.canonical_id,
            confidence=1.0,
            source="exact",
        )
        return ResolvedEntity(
            entity=entity,
            created=True,
            merged=False,
            similarity=best.similarity if best else None,
        )

    @staticmethod
    def _normalized_aliases(primary: str, aliases: list[str]) -> list[str]:
        ordered: list[str] = [primary]
        seen = {primary}
        for alias in aliases:
            normalized = normalize_name(alias)
            if normalized and normalized not in seen:
                seen.add(normalized)
                ordered.append(normalized)
        return ordered

    @staticmethod
    def _register_aliases(
        repo: EntityRepository,
        tenant_id: UUID,
        entity_type: NodeLabel,
        aliases: list[str],
        canonical_id: UUID,
        *,
        confidence: float,
        source: str,
    ) -> None:
        for alias in aliases:
            repo.upsert_alias(
                tenant_id,
                entity_type,
                alias,
                canonical_id,
                confidence=confidence,
                source=source,
            )
