"""Unit tests for deterministic query entity linking."""

from __future__ import annotations

from uuid import uuid4

from src.retrieval.entity_linker import QueryEntityLinker

from tests.unit.fakes import StaticEmbeddingProvider, make_entity, make_match, make_settings
from tests.unit.retrieval_fakes import FakeDirectory


def build_linker() -> QueryEntityLinker:
    return QueryEntityLinker(
        embedder=StaticEmbeddingProvider(),
        settings=make_settings(link_threshold=0.85),
    )


def test_exact_text_match_wins_without_embedding() -> None:
    tenant = uuid4()
    entity = make_entity(tenant_id=tenant, name="Alpha Service")
    directory = FakeDirectory(exact=[entity])

    result = build_linker().link(
        directory, tenant_id=tenant, query="what depends on Alpha Service?"
    )

    assert result == [entity]


def test_falls_back_to_embedding_above_threshold() -> None:
    tenant = uuid4()
    entity = make_entity(tenant_id=tenant, name="Alpha Service")
    directory = FakeDirectory(nearest=[make_match(entity, 0.9)])

    result = build_linker().link(directory, tenant_id=tenant, query="which service xyz")

    assert result == [entity]


def test_embedding_below_threshold_is_ignored() -> None:
    tenant = uuid4()
    entity = make_entity(tenant_id=tenant)
    directory = FakeDirectory(nearest=[make_match(entity, 0.4)])

    result = build_linker().link(directory, tenant_id=tenant, query="unrelated words")

    assert result == []


def test_exact_version_query_filters_mismatched_sibling_versions() -> None:
    tenant = uuid4()
    matching = make_entity(tenant_id=tenant, name="npm:axios@1.18.0")
    sibling = make_entity(tenant_id=tenant, name="npm:axios@1.19.0")
    directory = FakeDirectory(exact=[sibling, matching])

    result = build_linker().link(
        directory,
        tenant_id=tenant,
        query="Which advisory affects npm:axios@1.18.0?",
    )

    assert result == [matching]


def test_ann_version_query_rejects_mismatched_candidate() -> None:
    tenant = uuid4()
    matching = make_entity(tenant_id=tenant, name="npm:next@16.3.1")
    sibling = make_entity(tenant_id=tenant, name="npm:next@16.3.0")
    directory = FakeDirectory(
        nearest=[make_match(sibling, 0.98), make_match(matching, 0.97)]
    )

    result = build_linker().link(
        directory,
        tenant_id=tenant,
        query="Summarize the risk for npm:next@16.3.1",
    )

    assert result == [matching]


def test_unresolved_explicit_version_links_nothing_instead_of_sibling() -> None:
    tenant = uuid4()
    sibling = make_entity(tenant_id=tenant, name="npm:next@16.3.1")
    directory = FakeDirectory(
        exact=[sibling],
        nearest=[make_match(sibling, 0.99)],
    )

    result = build_linker().link(
        directory,
        tenant_id=tenant,
        query="Summarize the risk for npm:next@16.3.0",
    )

    assert result == []


def test_blank_query_links_nothing() -> None:
    directory = FakeDirectory(exact=[make_entity()])

    result = build_linker().link(directory, tenant_id=uuid4(), query="!!!")

    assert result == []
