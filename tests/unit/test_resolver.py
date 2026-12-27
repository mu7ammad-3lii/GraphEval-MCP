"""Unit tests for two-stage entity resolution (v3)."""

from __future__ import annotations

from uuid import uuid4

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
    tenant = uuid4()
    repo = FakeEntityRepository()
    resolver = build_resolver()
    seeded = resolver.resolve(repo, tenant_id=tenant, entity_type="Entity", name="Acme Corp")

    result = resolver.resolve(repo, tenant_id=tenant, entity_type="Entity", name="ACME CORP")

    assert result.created is False
    assert result.merged is False
    assert result.entity.canonical_id == seeded.entity.canonical_id
    alias = repo.aliases[(tenant, "Entity", "acme corp")]
    assert alias.confidence == 1.0
    assert alias.source == "exact"


def test_high_similarity_merges() -> None:
    tenant = uuid4()
    repo = FakeEntityRepository()
    existing = make_entity(name="Acme Corp", tenant_id=tenant)
    repo.nearest_matches = [make_match(existing, 0.92)]

    result = build_resolver().resolve(
        repo, tenant_id=tenant, entity_type="Entity", name="ACME Corporation"
    )

    assert result.created is False
    assert result.merged is True
    assert result.entity.canonical_id == existing.canonical_id
    alias = repo.aliases[(tenant, "Entity", "acme corporation")]
    assert alias.source == "ann_auto"
    assert alias.confidence == 0.92


def test_just_below_merge_threshold_needs_review_with_parent() -> None:
    tenant = uuid4()
    repo = FakeEntityRepository()
    candidate = make_entity(name="Acme Corp", tenant_id=tenant)
    repo.nearest_matches = [make_match(candidate, 0.9199)]

    result = build_resolver().resolve(
        repo, tenant_id=tenant, entity_type="Entity", name="ACME Corporation"
    )

    assert result.created is True
    assert result.entity.needs_review is True
    assert result.entity.merge_parent_id == candidate.canonical_id
    assert result.entity.canonical_id in repo.entities


def test_review_threshold_lower_bound() -> None:
    tenant = uuid4()
    repo = FakeEntityRepository()
    candidate = make_entity(name="Acme Corp", tenant_id=tenant)
    repo.nearest_matches = [make_match(candidate, 0.85)]

    result = build_resolver().resolve(repo, tenant_id=tenant, entity_type="Entity", name="Acme Inc")

    assert result.created is True
    assert result.entity.needs_review is True
    assert result.entity.merge_parent_id == candidate.canonical_id


def test_below_review_threshold_creates_clean_entity() -> None:
    tenant = uuid4()
    repo = FakeEntityRepository()
    repo.nearest_matches = [make_match(make_entity(tenant_id=tenant), 0.8499)]

    result = build_resolver().resolve(repo, tenant_id=tenant, entity_type="Entity", name="Globex")

    assert result.created is True
    assert result.entity.needs_review is False
    assert result.entity.merge_parent_id is None


def test_minted_ids_are_deterministic_and_tenant_scoped() -> None:
    resolver = build_resolver()
    tenant = uuid4()
    first = resolver.resolve(
        FakeEntityRepository(),
        tenant_id=tenant,
        entity_type="Component",
        name="Alpha Service",
    ).entity.canonical_id
    second = resolver.resolve(
        FakeEntityRepository(),
        tenant_id=tenant,
        entity_type="Component",
        name="Alpha Service",
    ).entity.canonical_id
    other_tenant = resolver.resolve(
        FakeEntityRepository(),
        tenant_id=uuid4(),
        entity_type="Component",
        name="Alpha Service",
    ).entity.canonical_id

    assert first == second
    assert first != other_tenant


def test_reingestion_is_idempotent() -> None:
    tenant = uuid4()
    repo = FakeEntityRepository()
    resolver = build_resolver()
    first = resolver.resolve(repo, tenant_id=tenant, entity_type="Entity", name="Acme")
    second = resolver.resolve(repo, tenant_id=tenant, entity_type="Entity", name="Acme")

    assert first.created is True
    assert second.created is False
    assert first.entity.canonical_id == second.entity.canonical_id
    assert len(repo.entities) == 1


def test_entity_type_scoping_is_isolated() -> None:
    tenant = uuid4()
    repo = FakeEntityRepository()
    resolver = build_resolver()
    entity = resolver.resolve(repo, tenant_id=tenant, entity_type="Entity", name="Apple")
    component = resolver.resolve(repo, tenant_id=tenant, entity_type="Component", name="Apple")

    assert entity.entity.canonical_id != component.entity.canonical_id
    assert len(repo.entities) == 2


def test_alias_registration_includes_declared_aliases() -> None:
    tenant = uuid4()
    repo = FakeEntityRepository()
    result = build_resolver().resolve(
        repo,
        tenant_id=tenant,
        entity_type="Entity",
        name="Acme Corporation",
        aliases=["ACME", "Acme Corp"],
    )

    assert repo.aliases[(tenant, "Entity", "acme")].canonical_id == result.entity.canonical_id
    assert repo.aliases[(tenant, "Entity", "acme corp")].canonical_id == result.entity.canonical_id


def test_similarity_for_merged_entity_is_reported() -> None:
    tenant = uuid4()
    repo = FakeEntityRepository()
    existing = make_entity(name="Acme", tenant_id=tenant)
    repo.nearest_matches = [EntityMatch(entity=existing, similarity=0.99)]

    result = build_resolver().resolve(repo, tenant_id=tenant, entity_type="Entity", name="Acme!")

    assert result.similarity == 0.99


def test_high_similarity_sibling_versions_do_not_merge_or_enter_review() -> None:
    tenant = uuid4()
    repo = FakeEntityRepository()
    existing = make_entity(name="npm:axios@1.19.0", tenant_id=tenant)
    repo.nearest_matches = [make_match(existing, 0.999)]

    result = build_resolver().resolve(
        repo, tenant_id=tenant, entity_type="Component", name="npm:axios@1.18.0"
    )

    assert result.created is True
    assert result.merged is False
    assert result.entity.canonical_id != existing.canonical_id
    assert result.entity.needs_review is False
    assert result.entity.merge_parent_id is None
    assert result.entity.metadata["decision"] == "version_conflict"
    assert (tenant, "Component", "npm axios 1 18 0") in repo.aliases
    assert (tenant, "Component", "npm axios 1 19 0") not in repo.aliases


def test_one_sided_version_does_not_merge_or_enter_review() -> None:
    tenant = uuid4()
    repo = FakeEntityRepository()
    existing = make_entity(name="npm:axios@1.19.0", tenant_id=tenant)
    repo.nearest_matches = [make_match(existing, 0.999)]

    result = build_resolver().resolve(
        repo, tenant_id=tenant, entity_type="Component", name="npm:axios"
    )

    assert result.created is True
    assert result.merged is False
    assert result.entity.needs_review is False
    assert result.entity.merge_parent_id is None
    assert result.entity.metadata["decision"] == "version_conflict"


def test_high_similarity_sibling_cve_ids_do_not_merge_or_enter_review() -> None:
    tenant = uuid4()
    repo = FakeEntityRepository()
    existing = make_entity(name="CVE-2022-22965", tenant_id=tenant)
    repo.nearest_matches = [make_match(existing, 0.99)]

    result = build_resolver().resolve(
        repo, tenant_id=tenant, entity_type="Record", name="CVE-2022-22970"
    )

    assert result.created is True
    assert result.merged is False
    assert result.entity.canonical_id != existing.canonical_id
    assert result.entity.needs_review is False
    assert result.entity.merge_parent_id is None
    assert result.entity.metadata["decision"] == "identifier_conflict"


def test_blank_name_raises() -> None:
    repo = FakeEntityRepository()
    try:
        build_resolver().resolve(repo, tenant_id=uuid4(), entity_type="Entity", name="!!!")
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("expected ValueError for blank normalized name")
