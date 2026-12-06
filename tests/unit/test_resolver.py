"""Unit tests for two-stage entity resolution."""

from __future__ import annotations

from src.config import Settings
from src.ingestion.models import EntityMatch
from src.ingestion.resolver import EntityResolver

from tests.unit.fakes import (
    FakeEntityRepository,
    StaticEmbeddingProvider,
    make_entity,
    make_match,
    make_settings,
)


def build_resolver(settings: Settings | None = None) -> EntityResolver:
    resolved_settings = settings or make_settings()  # type: ignore[assignment]
    return EntityResolver(embedder=StaticEmbeddingProvider(), settings=resolved_settings)


def test_exact_alias_returns_existing_entity() -> None:
    repo = FakeEntityRepository()
    existing = make_entity(name="Acme Corp", normalized="acme corp")
    repo.entities[existing.id] = existing
    repo.aliases[("t", "Entity", "acme corp")] = existing.id

    result = build_resolver().resolve(repo, tenant_id="t", entity_type="Entity", name="ACME CORP")

    assert result.created is False
    assert result.merged is False
    assert result.entity.id == existing.id


def test_high_similarity_merges() -> None:
    repo = FakeEntityRepository()
    existing = make_entity(name="Acme Corp")
    repo.nearest_matches = [make_match(existing, 0.92)]

    result = build_resolver().resolve(
        repo, tenant_id="t", entity_type="Entity", name="ACME Corporation"
    )

    assert result.created is False
    assert result.merged is True
    assert result.entity.id == existing.id
    # The new spelling is recorded as an alias of the existing entity.
    assert repo.aliases[("t", "Entity", "acme corporation")] == existing.id


def test_just_below_merge_threshold_needs_review() -> None:
    repo = FakeEntityRepository()
    repo.nearest_matches = [make_match(make_entity(name="Acme Corp"), 0.9199)]

    result = build_resolver().resolve(
        repo, tenant_id="t", entity_type="Entity", name="ACME Corporation"
    )

    assert result.created is True
    assert result.entity.needs_review is True
    assert result.entity.id in repo.entities


def test_review_threshold_lower_bound() -> None:
    repo = FakeEntityRepository()
    repo.nearest_matches = [make_match(make_entity(name="Acme Corp"), 0.85)]

    result = build_resolver().resolve(repo, tenant_id="t", entity_type="Entity", name="Acme Inc")

    assert result.created is True
    assert result.entity.needs_review is True


def test_below_review_threshold_creates_clean_entity() -> None:
    repo = FakeEntityRepository()
    repo.nearest_matches = [make_match(make_entity(name="Acme Corp"), 0.8499)]

    result = build_resolver().resolve(repo, tenant_id="t", entity_type="Entity", name="Globex")

    assert result.created is True
    assert result.entity.needs_review is False


def test_minted_ids_are_deterministic() -> None:
    resolver = build_resolver()
    first = resolver.resolve(
        FakeEntityRepository(), tenant_id="t", entity_type="Component", name="Alpha Service"
    ).entity.id
    second = resolver.resolve(
        FakeEntityRepository(), tenant_id="t", entity_type="Component", name="Alpha Service"
    ).entity.id
    other_tenant = resolver.resolve(
        FakeEntityRepository(), tenant_id="other", entity_type="Component", name="Alpha Service"
    ).entity.id

    assert first == second
    assert first != other_tenant


def test_reingestion_is_idempotent() -> None:
    repo = FakeEntityRepository()
    resolver = build_resolver()
    first = resolver.resolve(repo, tenant_id="t", entity_type="Entity", name="Acme")
    second = resolver.resolve(repo, tenant_id="t", entity_type="Entity", name="Acme")

    assert first.created is True
    assert second.created is False
    assert first.entity.id == second.entity.id
    assert len(repo.entities) == 1


def test_entity_type_scoping_is_isolated() -> None:
    repo = FakeEntityRepository()
    resolver = build_resolver()
    entity = resolver.resolve(repo, tenant_id="t", entity_type="Entity", name="Apple")
    component = resolver.resolve(repo, tenant_id="t", entity_type="Component", name="Apple")

    assert entity.entity.id != component.entity.id
    assert len(repo.entities) == 2


def test_alias_registration_includes_declared_aliases() -> None:
    repo = FakeEntityRepository()
    result = build_resolver().resolve(
        repo,
        tenant_id="t",
        entity_type="Entity",
        name="Acme Corporation",
        aliases=["ACME", "Acme Corp"],
    )

    assert repo.aliases[("t", "Entity", "acme")] == result.entity.id
    assert repo.aliases[("t", "Entity", "acme corp")] == result.entity.id


def test_similarity_for_merged_entity_is_reported() -> None:
    repo = FakeEntityRepository()
    existing = make_entity(name="Acme")
    repo.nearest_matches = [EntityMatch(entity=existing, similarity=0.99)]

    result = build_resolver().resolve(repo, tenant_id="t", entity_type="Entity", name="Acme!")

    assert result.similarity == 0.99


def test_blank_name_raises() -> None:
    repo = FakeEntityRepository()
    try:
        build_resolver().resolve(repo, tenant_id="t", entity_type="Entity", name="!!!")
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("expected ValueError for blank normalized name")
