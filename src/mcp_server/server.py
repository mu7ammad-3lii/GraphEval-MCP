"""FastMCP (mcp 2.x ``MCPServer``) entrypoint exposing the GraphEval tools."""

from __future__ import annotations

import hmac
from typing import Any

import redis
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from neo4j import Driver
from psycopg_pool import ConnectionPool

from src.agent.decision import DecisionProvider, build_decision_provider
from src.config import Settings, get_settings
from src.db.decisions import PostgresDecisionRepository
from src.db.postgres import create_pool
from src.db.tools import PostgresToolRepository
from src.guards.idempotency import IdempotencyGuard
from src.guards.rate_limit import RateLimiter
from src.ingestion.neo4j_client import create_driver
from src.mcp_server.tools import Severity, ToolService
from src.providers.base import EmbeddingProvider
from src.providers.factory import build_embedding_provider
from src.retrieval.entity_directory import PostgresEntityDirectory
from src.retrieval.entity_linker import QueryEntityLinker
from src.retrieval.graph_store import Neo4jGraphStore
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.vector_store import PostgresVectorStore
from src.telemetry.otel import setup_telemetry


def build_tool_service(
    *,
    settings: Settings,
    pool: ConnectionPool,
    driver: Driver,
    redis_client: Any,
    embedder: EmbeddingProvider | None = None,
    decision: DecisionProvider | None = None,
) -> ToolService:
    """Wire the retrieval, governance and guard dependencies into a tool service."""
    embedder = embedder or build_embedding_provider(settings)
    graph_store = Neo4jGraphStore(
        driver,
        database=settings.neo4j_database,
        timeout_seconds=settings.retrieval_graph_timeout_seconds,
    )
    retriever = HybridRetriever(
        vector_store=PostgresVectorStore(pool),
        graph_store=graph_store,
        linker=QueryEntityLinker(embedder=embedder, settings=settings),
        directory=PostgresEntityDirectory(pool),
        embedder=embedder,
        settings=settings,
    )
    return ToolService(
        retriever=retriever,
        graph_store=graph_store,
        tools_repo=PostgresToolRepository(pool),
        decisions_repo=PostgresDecisionRepository(pool),
        decision=decision or build_decision_provider(settings),
        idempotency=IdempotencyGuard(redis_client, ttl_seconds=settings.idempotency_ttl_seconds),
        limiter=RateLimiter(redis_client, limit=settings.tool_rate_limit_per_minute),
        settings=settings,
    )


def build_server(
    settings: Settings | None = None,
    *,
    service: ToolService | None = None,
) -> MCPServer:
    """Create an ``MCPServer`` with the three GraphEval tools registered."""
    settings = settings or get_settings()
    if service is None:
        pool = create_pool(settings)
        driver = create_driver(settings)
        redis_client = redis.Redis.from_url(settings.redis_url)
        service = build_tool_service(
            settings=settings, pool=pool, driver=driver, redis_client=redis_client
        )

    server = MCPServer(
        name="grapheval-mcp",
        version="0.3.0",
        instructions=(
            "Hybrid GraphRAG over a tenant-scoped ontology. Read tools return "
            "cited evidence and dependency paths. create_impact_alert is governed "
            "by the decision engine and may require human approval."
        ),
    )
    tenant_id = settings.mcp_caller_tenant_id or settings.default_tenant_id

    def authenticate(caller_token: str | None) -> str:
        expected = settings.mcp_caller_token
        if expected is None:
            if settings.environment != "local":
                raise ToolError("invalid or missing caller token")
            return settings.mcp_caller_id
        supplied = caller_token or ""
        if not hmac.compare_digest(supplied, expected.get_secret_value()):
            raise ToolError("invalid or missing caller token")
        return settings.mcp_caller_id

    @server.tool(
        name="search_hybrid_context",
        description="Hybrid pgvector + Neo4j retrieval fused with weighted RRF (read-only).",
    )
    def search_hybrid_context(
        query: str,
        hops: int = 2,
        caller_token: str | None = None,
    ) -> dict[str, Any]:
        caller_id = authenticate(caller_token)
        return service.search_hybrid_context(query, hops, tenant_id=tenant_id, caller_id=caller_id)

    @server.tool(
        name="trace_downstream_impact",
        description="Bounded downstream dependency traversal from one entity (read-only).",
    )
    def trace_downstream_impact(
        entity_id: str,
        max_depth: int = 3,
        caller_token: str | None = None,
    ) -> dict[str, Any]:
        caller_id = authenticate(caller_token)
        return service.trace_downstream_impact(
            entity_id, max_depth, tenant_id=tenant_id, caller_id=caller_id
        )

    @server.tool(
        name="create_impact_alert",
        description=(
            "Create an idempotent impact alert for a target entity (mutating, "
            "governed, rate-limited, audited)."
        ),
    )
    def create_impact_alert(
        target_id: str,
        severity: Severity,
        summary: str,
        idempotency_key: str,
        caller_token: str | None = None,
    ) -> dict[str, Any]:
        caller_id = authenticate(caller_token)
        return service.create_impact_alert(
            target_id=target_id,
            severity=severity,
            summary=summary,
            idempotency_key_value=idempotency_key,
            tenant_id=tenant_id,
            caller_id=caller_id,
        )

    return server


def main() -> None:  # pragma: no cover - entrypoint
    settings = get_settings()
    setup_telemetry(settings)
    pool = create_pool(settings)
    driver = create_driver(settings)
    redis_client = redis.Redis.from_url(settings.redis_url)
    try:
        service = build_tool_service(
            settings=settings, pool=pool, driver=driver, redis_client=redis_client
        )
        build_server(settings, service=service).run(transport="stdio")
    finally:
        pool.close()
        driver.close()
        redis_client.close()


if __name__ == "__main__":
    main()
