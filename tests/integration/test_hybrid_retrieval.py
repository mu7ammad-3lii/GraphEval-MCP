"""End-to-end hybrid retrieval and MCP tool tests (needs live services)."""

from __future__ import annotations

import os
from collections.abc import Iterator
from typing import Any
from uuid import UUID

import pytest
import redis
from src.config import Settings
from src.db.postgres import create_pool, make_uow_factory
from src.ingestion.neo4j_client import create_driver
from src.ingestion.pipeline import IngestionPipeline
from src.ingestion.projector import Projector
from src.ingestion.resolver import EntityResolver
from src.ingestion.schemas import ExtractedEdge, ExtractedEntity, IngestionDocument
from src.mcp_server.server import build_tool_service
from src.providers.fake import FakeEmbeddingProvider
from src.retrieval.entity_directory import PostgresEntityDirectory
from src.retrieval.entity_linker import QueryEntityLinker
from src.retrieval.graph_store import Neo4jGraphStore
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.vector_store import PostgresVectorStore

pytestmark = pytest.mark.integration

TENANT = UUID("00000000-0000-0000-0000-0000000000c1")

_TRUNCATE = """
TRUNCATE decision_requests, impact_alerts, outbox_events, canonical_edges,
         document_chunks, documents, canonical_entity_aliases, canonical_entities,
         tool_audit_log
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
        redis_url=os.environ.get("REDIS_URL", "redis://localhost:6379/0"),
        embedding_provider="fake",
        embedding_dims=1536,
        chunk_size_tokens=20,
        chunk_overlap_tokens=5,
        tool_rate_limit_per_minute=1000,
    )


def sample_document() -> IngestionDocument:
    return IngestionDocument(
        tenant_id=TENANT,
        document_id="doc-hybrid",
        doc_version=1,
        title="Hybrid brief",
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
        session.run(
            "MATCH (n:OntologyNode {tenant_id: $t}) DETACH DELETE n", t=str(TENANT)
        ).consume()
    created.close()


@pytest.fixture()
def redis_client(settings: Settings) -> Iterator[redis.Redis]:
    client = redis.Redis.from_url(settings.redis_url)
    for pattern in ("idem:*", "rl:*"):
        for key in client.scan_iter(match=pattern):
            client.delete(key)
    yield client
    client.close()


def ingest_and_project(settings: Settings, pool: Any, driver: Any) -> None:
    embedder = FakeEmbeddingProvider(dims=settings.embedding_dims)
    resolver = EntityResolver(embedder=embedder, settings=settings)
    pipeline = IngestionPipeline(
        uow_factory=make_uow_factory(pool),
        resolver=resolver,
        embedder=embedder,
        settings=settings,
    )
    pipeline.ingest(sample_document())
    Projector(pool=pool, driver=driver, settings=settings).run_once()


def build_retriever(settings: Settings, pool: Any, driver: Any) -> HybridRetriever:
    embedder = FakeEmbeddingProvider(dims=settings.embedding_dims)
    return HybridRetriever(
        vector_store=PostgresVectorStore(pool),
        graph_store=Neo4jGraphStore(driver, database=settings.neo4j_database),
        linker=QueryEntityLinker(embedder=embedder, settings=settings),
        directory=PostgresEntityDirectory(pool),
        embedder=embedder,
        settings=settings,
    )


def test_hybrid_search_links_entities_and_fuses_paths(
    settings: Settings, pool: Any, driver: Any
) -> None:
    ingest_and_project(settings, pool, driver)
    context = build_retriever(settings, pool, driver).search(
        TENANT, "what does Alpha Service govern?", hops=2
    )

    names = {node.canonical_name for node in context.linked_entities}
    assert "Alpha Service" in names
    assert context.items
    assert any(item.source_type == "chunk" for item in context.items)
    assert all(item.score > 0 for item in context.items)
    assert context.retrieval_mode == "HYBRID_GRAPH"
    assert context.link_confidence > 0
    assert context.token_estimate <= settings.max_context_tokens


def test_tools_persist_alerts_and_audit(
    settings: Settings, pool: Any, driver: Any, redis_client: redis.Redis
) -> None:
    ingest_and_project(settings, pool, driver)
    service = build_tool_service(
        settings=settings,
        pool=pool,
        driver=driver,
        redis_client=redis_client,
        embedder=FakeEmbeddingProvider(dims=settings.embedding_dims),
    )

    search = service.search_hybrid_context("Alpha Service", tenant_id=TENANT, caller_id="test")
    linked = search["linked_entities"][0]["canonical_id"]

    trace = service.trace_downstream_impact(linked, 2, tenant_id=TENANT, caller_id="test")
    assert trace["paths"]

    alert_args = {
        "target_id": linked,
        "severity": "low",
        "summary": "policy drift detected",
        "idempotency_key_value": "integration-key-1",
        "tenant_id": TENANT,
        "caller_id": "test",
    }
    first = service.create_impact_alert(**alert_args)  # type: ignore[arg-type]
    second = service.create_impact_alert(**alert_args)  # type: ignore[arg-type]

    assert first["status"] == "created"
    assert second == first

    with pool.connection() as conn:
        alerts = conn.execute(
            "SELECT count(*) AS c FROM impact_alerts WHERE tenant_id = %s", (TENANT,)
        ).fetchone()
        audits = conn.execute(
            "SELECT count(*) AS c FROM tool_audit_log WHERE tenant_id = %s", (TENANT,)
        ).fetchone()
    assert alerts is not None and alerts["c"] == 1
    assert audits is not None and audits["c"] >= 4


def test_pending_decision_is_approved_and_becomes_alert(
    settings: Settings, pool: Any, driver: Any, redis_client: redis.Redis
) -> None:
    ingest_and_project(settings, pool, driver)
    service = build_tool_service(
        settings=settings,
        pool=pool,
        driver=driver,
        redis_client=redis_client,
        embedder=FakeEmbeddingProvider(dims=settings.embedding_dims),
    )

    search = service.search_hybrid_context("Alpha Service", tenant_id=TENANT, caller_id="test")
    linked = UUID(search["linked_entities"][0]["canonical_id"])

    pending = service.create_impact_alert(
        target_id=linked,
        severity="medium",
        summary="needs human review",
        idempotency_key_value="integration-approval-1",
        tenant_id=TENANT,
        caller_id="test",
    )

    assert pending["status"] == "pending_approval"
    approved = service.approve_decision(
        tenant_id=TENANT,
        decision_id=UUID(pending["decision_id"]),
        action="approve",
        approved_by="reviewer",
    )
    assert approved["status"] == "APPROVED"
    assert approved["alert"]["summary"] == "needs human review"

    with pool.connection() as conn:
        alert = conn.execute(
            "SELECT count(*) AS c FROM impact_alerts WHERE tenant_id = %s", (TENANT,)
        ).fetchone()
        decision = conn.execute(
            "SELECT status, approved_by FROM decision_requests WHERE tenant_id = %s",
            (TENANT,),
        ).fetchone()
    assert alert is not None and alert["c"] == 1
    assert decision is not None
    assert decision["status"] == "APPROVED"
    assert decision["approved_by"] == "reviewer"


def test_hybrid_search_is_tenant_scoped(settings: Settings, pool: Any, driver: Any) -> None:
    ingest_and_project(settings, pool, driver)
    other = UUID("00000000-0000-0000-0000-0000000000c2")

    context = build_retriever(settings, pool, driver).search(other, "Alpha Service")

    assert context.linked_entities == ()
    assert context.items == ()
