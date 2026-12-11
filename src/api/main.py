"""FastAPI application exposing ingestion, query and approval endpoints."""

from __future__ import annotations

import hmac
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
from typing import Any
from uuid import UUID

import redis
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from neo4j import Driver
from psycopg_pool import ConnectionPool

from src.agent.decision import DecisionProvider, build_decision_provider
from src.agent.graph import AgentResponse, HybridAgent
from src.agent.llm import build_synthesis_provider
from src.api.schemas import DecisionActionRequest, IngestRequest, QueryRequest
from src.config import Settings, get_settings
from src.db.decisions import PostgresDecisionRepository
from src.db.postgres import create_pool, make_uow_factory
from src.db.tools import PostgresToolRepository
from src.guards.idempotency import IdempotencyConflict, IdempotencyGuard, IdempotencyMismatch
from src.guards.rate_limit import RateLimiter
from src.ingestion.neo4j_client import create_driver
from src.ingestion.pipeline import IngestionPipeline
from src.ingestion.projector import Projector
from src.ingestion.resolver import EntityResolver
from src.mcp_server.tools import DecisionNotFoundError, ToolService
from src.providers.base import EmbeddingProvider
from src.providers.factory import build_embedding_provider
from src.retrieval.entity_directory import PostgresEntityDirectory
from src.retrieval.entity_linker import QueryEntityLinker
from src.retrieval.graph_store import Neo4jGraphStore
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.vector_store import PostgresVectorStore
from src.telemetry.otel import setup_telemetry


@dataclass
class Services:
    settings: Settings
    pool: ConnectionPool
    driver: Driver
    redis_client: Any
    embedder: EmbeddingProvider
    retriever: HybridRetriever
    decision: DecisionProvider
    decisions_repo: PostgresDecisionRepository
    tool_service: ToolService
    agent: HybridAgent
    pipeline: IngestionPipeline
    projector: Projector

    def close(self) -> None:
        self.pool.close()
        self.driver.close()
        self.redis_client.close()


def build_services(settings: Settings) -> Services:
    pool = create_pool(settings)
    driver = create_driver(settings)
    redis_client = redis.Redis.from_url(settings.redis_url)
    embedder = build_embedding_provider(settings)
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
    decision = build_decision_provider(settings)
    decisions_repo = PostgresDecisionRepository(pool)
    tool_service = ToolService(
        retriever=retriever,
        graph_store=graph_store,
        tools_repo=PostgresToolRepository(pool),
        decisions_repo=decisions_repo,
        decision=decision,
        idempotency=IdempotencyGuard(redis_client, ttl_seconds=settings.idempotency_ttl_seconds),
        limiter=RateLimiter(redis_client, limit=settings.tool_rate_limit_per_minute),
        settings=settings,
    )
    agent = HybridAgent(
        retriever=retriever,
        decision=decision,
        synthesis=build_synthesis_provider(settings),
        settings=settings,
    )
    pipeline = IngestionPipeline(
        uow_factory=make_uow_factory(pool),
        resolver=EntityResolver(embedder=embedder, settings=settings),
        embedder=embedder,
        settings=settings,
    )
    return Services(
        settings=settings,
        pool=pool,
        driver=driver,
        redis_client=redis_client,
        embedder=embedder,
        retriever=retriever,
        decision=decision,
        decisions_repo=decisions_repo,
        tool_service=tool_service,
        agent=agent,
        pipeline=pipeline,
        projector=Projector(pool=pool, driver=driver, settings=settings),
    )


def create_app(
    settings: Settings | None = None,
    *,
    services: Services | None = None,
) -> FastAPI:
    settings = settings or get_settings()
    owns_services = services is None

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        setup_telemetry(settings)
        app.state.services = services or build_services(settings)
        try:
            yield
        finally:
            if owns_services:
                app.state.services.close()

    app = FastAPI(
        title="GraphEval-MCP",
        version="0.3.0",
        description="Hybrid GraphRAG with governed tooling and verified citations.",
        lifespan=lifespan,
    )

    @app.exception_handler(IdempotencyConflict)
    async def _conflict(_: Request, exc: IdempotencyConflict) -> JSONResponse:
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @app.exception_handler(IdempotencyMismatch)
    async def _mismatch(_: Request, exc: IdempotencyMismatch) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.exception_handler(DecisionNotFoundError)
    async def _not_found(_: Request, exc: DecisionNotFoundError) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    @app.get("/health")
    def health(request: Request) -> JSONResponse:
        current: Services = request.app.state.services
        statuses = {"postgres": "ok", "neo4j": "ok", "redis": "ok"}
        try:
            with current.pool.connection() as conn:
                conn.execute("SELECT 1")
        except Exception:
            statuses["postgres"] = "error"
        try:
            with current.driver.session(database=current.settings.neo4j_database) as session:
                session.run("RETURN 1").consume()
        except Exception:
            statuses["neo4j"] = "error"
        try:
            current.redis_client.ping()
        except Exception:
            statuses["redis"] = "error"
        healthy = all(value == "ok" for value in statuses.values())
        return JSONResponse(
            status_code=200 if healthy else 503,
            content={"status": "ok" if healthy else "degraded", **statuses},
        )

    @app.post("/v1/ingest")
    def ingest(
        payload: IngestRequest,
        request: Request,
        tenant_id: UUID = Depends(authenticated_tenant),
    ) -> dict[str, Any]:
        if payload.document.tenant_id != tenant_id:
            raise HTTPException(status_code=403, detail="tenant mismatch")
        current: Services = request.app.state.services
        result = current.pipeline.ingest(payload.document)
        projected = 0
        if payload.project and not result.duplicate:
            for _ in range(10):
                processed = current.projector.run_once()
                projected += processed
                if processed == 0:
                    break
        return {**asdict(result), "projected": projected}

    @app.post("/v1/query", response_model=AgentResponse)
    async def query(
        payload: QueryRequest,
        request: Request,
        tenant_id: UUID = Depends(authenticated_tenant),
    ) -> AgentResponse:
        current: Services = request.app.state.services
        if payload.hops is not None and payload.hops > current.settings.retrieval_max_hops:
            raise HTTPException(
                status_code=422,
                detail=f"hops must be <= {current.settings.retrieval_max_hops}",
            )
        return await current.agent.aquery(
            tenant_id,
            payload.query,
            hops=payload.hops,
            top_k=payload.top_k,
            caller_id="api",
        )

    @app.post("/v1/decisions/{decision_id}/approve")
    def approve(
        decision_id: UUID,
        payload: DecisionActionRequest,
        request: Request,
        tenant_id: UUID = Depends(authenticated_tenant),
    ) -> dict[str, Any]:
        current: Services = request.app.state.services
        return current.tool_service.approve_decision(
            tenant_id=tenant_id,
            decision_id=decision_id,
            action=payload.action,
            approved_by="api",
        )

    return app


def authenticated_tenant(request: Request) -> UUID:
    settings: Settings = request.app.state.services.settings
    if settings.api_key is None:
        if settings.environment != "local":
            raise HTTPException(status_code=401, detail="invalid API key")
    else:
        supplied = request.headers.get("x-api-key", "")
        if not hmac.compare_digest(supplied, settings.api_key.get_secret_value()):
            raise HTTPException(status_code=401, detail="invalid API key")
    tenant_header = request.headers.get("x-tenant-id")
    if tenant_header:
        try:
            return UUID(tenant_header)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="invalid X-Tenant-Id") from exc
    if settings.environment == "local":
        return settings.default_tenant_id
    raise HTTPException(status_code=400, detail="X-Tenant-Id header is required")


def main() -> None:  # pragma: no cover - entrypoint
    import uvicorn

    uvicorn.run("src.api.main:create_app", factory=True, host="0.0.0.0", port=8000)


app = create_app()


if __name__ == "__main__":
    main()
