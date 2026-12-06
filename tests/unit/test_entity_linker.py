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


def test_blank_query_links_nothing() -> None:
    directory = FakeDirectory(exact=[make_entity()])

    result = build_linker().link(directory, tenant_id=uuid4(), query="!!!")

    assert result == []
