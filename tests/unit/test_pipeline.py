"""Unit tests for transactional ingestion (using in-memory fixtures)."""

from __future__ import annotations

from src.config import Settings
from src.ingestion.pipeline import IngestionPipeline
from src.ingestion.resolver import EntityResolver
from src.ingestion.schemas import (
    ExtractedEdge,
    ExtractedEntity,
    IngestionDocument,
)

from tests.unit.fakes import (
    FakeUnitOfWorkFactory,
    StaticEmbeddingProvider,
    make_settings,
)


def build_pipeline(
    factory: FakeUnitOfWorkFactory, settings: Settings | None = None
) -> IngestionPipeline:
    resolved = settings or make_settings()  # type: ignore[assignment]
    embedder = StaticEmbeddingProvider()
    resolver = EntityResolver(embedder=embedder, settings=resolved)
    return IngestionPipeline(
        uow_factory=factory,
        resolver=resolver,
        embedder=embedder,
        settings=resolved,
    )


def sample_document(tenant_id: str = "tenant-a") -> IngestionDocument:
    return IngestionDocument(
        tenant_id=tenant_id,
        title="Dependency brief",
        source_uri="s3://docs/brief.md",
        text="alpha beta gamma delta epsilon zeta eta theta iota kappa",
        entities=[
            ExtractedEntity(
                name="Alpha Service",
                entity_type="Component",
                aliases=["alpha"],
            ),
            ExtractedEntity(name="Data Policy", entity_type="Policy"),
        ],
        edges=[
            ExtractedEdge(
                source="Alpha Service",
                target="Data Policy",
                rel_type="GOVERNED_BY",
                source_type="Component",
                target_type="Policy",
            )
        ],
    )


def test_ingest_writes_document_graph_and_outbox() -> None:
    factory = FakeUnitOfWorkFactory()
    pipeline = build_pipeline(factory, make_settings(chunk_size=4, chunk_overlap=1))  # type: ignore[arg-type]

    result = pipeline.ingest(sample_document())

    store = factory.store
    assert result.duplicate is False
    assert result.entity_count == 2
    assert result.edge_count == 1
    assert result.chunk_count >= 2

    assert len(store.documents) == 1
    assert len(store.chunks) == result.chunk_count
    assert len(store.edges) == 1
    # 2 entity upserts + 1 edge upsert
    assert len(store.events) == 3
    assert {event.event_type for event in store.events} == {"entity.upsert", "edge.upsert"}
    # Every chunk is linked to both canonical entities.
    assert len(store.links) == result.chunk_count * 2
    assert factory.units[-1].committed is True


def test_reingesting_same_text_is_idempotent() -> None:
    factory = FakeUnitOfWorkFactory()
    pipeline = build_pipeline(factory)

    first = pipeline.ingest(sample_document())
    second = pipeline.ingest(sample_document())

    assert first.duplicate is False
    assert second.duplicate is True
    assert second.chunk_count == 0
    assert len(factory.store.documents) == 1
    assert len(factory.store.events) == 3


def test_document_id_is_deterministic_across_runs() -> None:
    first = build_pipeline(FakeUnitOfWorkFactory()).ingest(sample_document())
    second = build_pipeline(FakeUnitOfWorkFactory()).ingest(sample_document())

    assert first.document_id == second.document_id


def test_tenant_isolation_creates_distinct_entities() -> None:
    factory = FakeUnitOfWorkFactory()
    pipeline = build_pipeline(factory)

    pipeline.ingest(sample_document(tenant_id="tenant-a"))
    pipeline.ingest(sample_document(tenant_id="tenant-b"))

    tenants = {entity.tenant_id for entity in factory.store.entities.entities.values()}
    assert tenants == {"tenant-a", "tenant-b"}
    # Same names in different tenants must not collide.
    assert len(factory.store.entities.entities) == 4


def test_events_carry_tenant_id() -> None:
    factory = FakeUnitOfWorkFactory()
    build_pipeline(factory).ingest(sample_document(tenant_id="tenant-x"))

    assert all(event.tenant_id == "tenant-x" for event in factory.store.events)
