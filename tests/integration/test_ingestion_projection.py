"""End-to-end ingestion -> outbox -> Neo4j projection (needs live services)."""

from __future__ import annotations

import os
from collections.abc import Iterator
from typing import Any
from uuid import UUID

import pytest
from src.config import Settings
from src.db.postgres import create_pool, make_uow_factory
from src.ingestion.neo4j_client import create_driver
from src.ingestion.pipeline import IngestionPipeline
from src.ingestion.projector import Projector
from src.ingestion.resolver import EntityResolver
from src.ingestion.schemas import ExtractedEdge, ExtractedEntity, IngestionDocument
from src.providers.fake import FakeEmbeddingProvider

pytestmark = pytest.mark.integration

TENANT_A = UUID("00000000-0000-0000-0000-00000000000a")
TENANT_B = UUID("00000000-0000-0000-0000-00000000000b")

_TRUNCATE = """
TRUNCATE outbox_events, canonical_edges, document_chunks, documents,
         canonical_entity_aliases, canonical_entities, tool_audit_log
RESTART IDENTITY CASCADE
"""


def build_settings() -> Settings:
    return Settings(
        _env_file=None,
        database_url=os.environ.get(
            "DATABASE_URL", "postgresql://grapheval:grapheval@localhost:5432/grapheval"
        ),
        neo4j_uri=os.environ.get("NEO4J_URI", "bolt://localhost:7687"),
        neo4j_user=os.environ.get("NEO4J_USER", "neo4j"),
        neo4j_password=os.environ.get("NEO4J_PASSWORD", "grapheval-secret"),
        embedding_provider="fake",
        embedding_dims=1536,
        chunk_size_tokens=20,
        chunk_overlap_tokens=5,
    )


def sample_document(tenant_id: UUID = TENANT_A, doc_version: int = 1) -> IngestionDocument:
    return IngestionDocument(
        tenant_id=tenant_id,
        document_id="doc-1",
        doc_version=doc_version,
        title="Integration brief",
        text=" ".join(f"token{i}" for i in range(60)),
        entities=[
            ExtractedEntity(name="Alpha Service", entity_type="Component"),
            ExtractedEntity(name="Data Policy", entity_type="Policy"),
        ],
        edges=[
            ExtractedEdge(
                source="Alpha Service",
                target="Data Policy",
                rel_type="GOVERNED_BY",
                source_type="Component",
                target_type="Policy",
                evidence_chunk_index=0,
            )
        ],
    )


@pytest.fixture()
def settings() -> Settings:
    return build_settings()


@pytest.fixture()
def pool(settings: Settings) -> Iterator[Any]:
    connection_pool = create_pool(settings)
    with connection_pool.connection() as conn:
        conn.execute(_TRUNCATE)
    yield connection_pool
    with connection_pool.connection() as conn:
        conn.execute(_TRUNCATE)
    connection_pool.close()


@pytest.fixture()
def driver(settings: Settings) -> Iterator[Any]:
    created = create_driver(settings)
    yield created
    with created.session(database=settings.neo4j_database) as session:
        for tenant in (TENANT_A, TENANT_B):
            session.run(
                "MATCH (n:OntologyNode {tenant_id: $t}) DETACH DELETE n", t=str(tenant)
            ).consume()
    created.close()


def build_pipeline(settings: Settings, pool: Any) -> IngestionPipeline:
    embedder = FakeEmbeddingProvider(dims=settings.embedding_dims)
    resolver = EntityResolver(embedder=embedder, settings=settings)
    return IngestionPipeline(
        uow_factory=make_uow_factory(pool),
        resolver=resolver,
        embedder=embedder,
        settings=settings,
    )


def test_ingest_projects_into_neo4j(settings: Settings, pool: Any, driver: Any) -> None:
    pipeline = build_pipeline(settings, pool)
    result = pipeline.ingest(sample_document())

    assert result.entity_count == 2
    assert result.edge_count == 1

    projector = Projector(pool=pool, driver=driver, settings=settings)
    assert projector.run_once() == 3

    with pool.connection() as conn:
        done = conn.execute(
            "SELECT count(*) AS done FROM outbox_events WHERE status = 'SYNCED'"
        ).fetchone()
        assert done is not None and done["done"] == 3

    with driver.session(database=settings.neo4j_database) as session:
        nodes = session.run(
            "MATCH (n:OntologyNode {tenant_id: $t}) RETURN count(n) AS c",
            t=str(TENANT_A),
        ).single()
        rels = session.run(
            "MATCH (:OntologyNode {tenant_id: $t})-[r]->(:OntologyNode {tenant_id: $t}) "
            "RETURN count(r) AS c",
            t=str(TENANT_A),
        ).single()

    assert nodes is not None and nodes["c"] == 2
    assert rels is not None and rels["c"] == 1


def test_projection_is_idempotent(settings: Settings, pool: Any, driver: Any) -> None:
    pipeline = build_pipeline(settings, pool)
    document = sample_document()
    pipeline.ingest(document)
    duplicate = pipeline.ingest(document)
    assert duplicate.duplicate is True

    projector = Projector(pool=pool, driver=driver, settings=settings)
    assert projector.run_once() == 3
    assert projector.run_once() == 0

    with driver.session(database=settings.neo4j_database) as session:
        nodes = session.run(
            "MATCH (n:OntologyNode {tenant_id: $t}) RETURN count(n) AS c",
            t=str(TENANT_A),
        ).single()
    assert nodes is not None and nodes["c"] == 2


def test_tenant_isolation(settings: Settings, pool: Any, driver: Any) -> None:
    pipeline = build_pipeline(settings, pool)
    pipeline.ingest(sample_document(TENANT_A))
    pipeline.ingest(sample_document(TENANT_B))

    projector = Projector(pool=pool, driver=driver, settings=settings)
    assert projector.run_once() == 6

    with driver.session(database=settings.neo4j_database) as session:
        for tenant in (TENANT_A, TENANT_B):
            record = session.run(
                "MATCH (n:OntologyNode {tenant_id: $t}) RETURN count(n) AS c",
                t=str(tenant),
            ).single()
            assert record is not None and record["c"] == 2
        cross = session.run(
            "MATCH (a:OntologyNode {tenant_id: $a})-[r]->(b:OntologyNode {tenant_id: $b}) "
            "RETURN count(r) AS c",
            a=str(TENANT_A),
            b=str(TENANT_B),
        ).single()
    assert cross is not None and cross["c"] == 0


def test_version_bump_supersedes_projected_edge(settings: Settings, pool: Any, driver: Any) -> None:
    pipeline = build_pipeline(settings, pool)
    projector = Projector(pool=pool, driver=driver, settings=settings)
    pipeline.ingest(sample_document(doc_version=1))
    assert projector.run_once() == 3

    updated = sample_document(doc_version=2)
    updated.edges[0].weight = 2.0
    result = pipeline.ingest(updated)
    assert result.edge_count == 1

    duplicate = pipeline.ingest(updated)
    assert duplicate.duplicate is True
    assert projector.run_once() == 3
    assert projector.run_once() == 0

    with pool.connection() as conn:
        rows = conn.execute(
            "SELECT document_id, doc_version, weight, evidence_chunk_id "
            "FROM canonical_edges WHERE tenant_id = %s",
            (TENANT_A,),
        ).fetchall()
        v2_chunks = conn.execute(
            "SELECT chunk_id FROM document_chunks "
            "WHERE tenant_id = %s AND document_id = %s AND doc_version = 2",
            (TENANT_A, "doc-1"),
        ).fetchall()
        outbox = conn.execute("SELECT count(*) AS c FROM outbox_events").fetchone()
    assert len(rows) == 1
    assert rows[0]["document_id"] == "doc-1"
    assert rows[0]["doc_version"] == 2
    assert rows[0]["weight"] == pytest.approx(2.0)
    assert rows[0]["evidence_chunk_id"] in {row["chunk_id"] for row in v2_chunks}
    assert outbox is not None and outbox["c"] == 6

    with driver.session(database=settings.neo4j_database) as session:
        rels = session.run(
            "MATCH (:OntologyNode {tenant_id: $t})-[r]->(:OntologyNode {tenant_id: $t}) "
            "RETURN count(r) AS c, collect({document_id: r.document_id, "
            "doc_version: r.doc_version, weight: r.weight}) AS rels",
            t=str(TENANT_A),
        ).single()
    assert rels is not None
    assert rels["c"] == 1
    assert rels["rels"][0]["document_id"] == "doc-1"
    assert rels["rels"][0]["doc_version"] == 2
    assert rels["rels"][0]["weight"] == pytest.approx(2.0)


def test_version_bump_removes_projected_edge(settings: Settings, pool: Any, driver: Any) -> None:
    pipeline = build_pipeline(settings, pool)
    projector = Projector(pool=pool, driver=driver, settings=settings)
    pipeline.ingest(sample_document(doc_version=1))
    assert projector.run_once() == 3

    updated = sample_document(doc_version=2)
    updated.edges = []
    result = pipeline.ingest(updated)
    assert result.edge_count == 0
    assert projector.run_once() == 3
    assert projector.run_once() == 0

    with pool.connection() as conn:
        edges = conn.execute(
            "SELECT count(*) AS c FROM canonical_edges WHERE tenant_id = %s",
            (TENANT_A,),
        ).fetchone()
        deletes = conn.execute(
            "SELECT count(*) AS c FROM outbox_events WHERE operation = 'DELETE'"
        ).fetchone()
    assert edges is not None and edges["c"] == 0
    assert deletes is not None and deletes["c"] == 1

    with driver.session(database=settings.neo4j_database) as session:
        rels = session.run(
            "MATCH (:OntologyNode {tenant_id: $t})-[r]->(:OntologyNode {tenant_id: $t}) "
            "RETURN count(r) AS c",
            t=str(TENANT_A),
        ).single()
        nodes = session.run(
            "MATCH (n:OntologyNode {tenant_id: $t}) RETURN count(n) AS c",
            t=str(TENANT_A),
        ).single()
    assert rels is not None and rels["c"] == 0
    assert nodes is not None and nodes["c"] == 2
