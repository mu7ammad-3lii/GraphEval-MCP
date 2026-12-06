"""Unit tests for MCP tool validation, guardrails and audit."""

from __future__ import annotations

import asyncio
from uuid import uuid4

import pytest
from pydantic import ValidationError
from src.guards.idempotency import IdempotencyGuard
from src.guards.rate_limit import RateLimiter
from src.mcp_server.server import build_server
from src.mcp_server.tools import ToolService
from src.retrieval.models import GraphPath

from tests.unit.fakes import make_settings
from tests.unit.retrieval_fakes import (
    FakeGraphStore,
    FakeRedis,
    FakeRetriever,
    FakeToolRepository,
    make_path,
)


def build_service(
    *,
    paths: list[GraphPath] | None = None,
    rate_limit: int = 100,
    settings=None,
) -> tuple[ToolService, FakeToolRepository]:
    settings = settings or make_settings()
    redis = FakeRedis()
    repo = FakeToolRepository()
    service = ToolService(
        retriever=FakeRetriever(),
        graph_store=FakeGraphStore(paths or [make_path()]),
        tools_repo=repo,
        idempotency=IdempotencyGuard(redis, ttl_seconds=60),
        limiter=RateLimiter(redis, limit=rate_limit, clock=lambda: 1.0),
        settings=settings,
    )
    return service, repo


def test_search_hybrid_context_returns_context_and_audits() -> None:
    service, repo = build_service()
    tenant = uuid4()

    response = service.search_hybrid_context("alpha dependents", tenant_id=tenant)

    assert response["query"] == "alpha dependents"
    assert response["context"]
    assert repo.audits[-1]["tool_name"] == "search_hybrid_context"
    assert repo.audits[-1]["decision_outcome"] == "allow"


def test_trace_downstream_impact_serializes_paths() -> None:
    service, _ = build_service()

    response = service.trace_downstream_impact(uuid4(), tenant_id=uuid4())

    assert response["paths"][0]["text"].startswith("Alpha")
    assert response["paths"][0]["edges"][0]["relation_type"] == "GOVERNED_BY"


def test_create_alert_is_idempotent() -> None:
    service, repo = build_service()
    tenant = uuid4()
    kwargs = {
        "target_id": uuid4(),
        "severity": "high",
        "summary": "upstream policy changed",
        "idempotency_key_value": "abcdefgh",
        "tenant_id": tenant,
    }

    first = service.create_impact_alert(**kwargs)  # type: ignore[arg-type]
    second = service.create_impact_alert(**kwargs)  # type: ignore[arg-type]

    assert first["status"] == "created"
    assert second == first
    assert len(repo.alerts) == 1
    assert [audit["decision_outcome"] for audit in repo.audits] == ["allow", "duplicate"]


def test_mutating_tool_is_rate_limited() -> None:
    service, _ = build_service(rate_limit=1)
    tenant = uuid4()
    kwargs = {
        "target_id": uuid4(),
        "severity": "low",
        "summary": "note",
        "idempotency_key_value": "abcdefgh",
        "tenant_id": tenant,
    }
    service.create_impact_alert(**kwargs)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="rate limit"):
        service.create_impact_alert(**kwargs)  # type: ignore[arg-type]


def test_empty_query_is_rejected() -> None:
    service, _ = build_service()

    with pytest.raises(ValidationError):
        service.search_hybrid_context("", tenant_id=uuid4())


def test_hops_above_configured_max_rejected() -> None:
    service, _ = build_service(
        settings=make_settings(retrieval_max_hops=2, retrieval_default_hops=2)
    )

    with pytest.raises(ValueError, match="hops"):
        service.search_hybrid_context("alpha", hops=3, tenant_id=uuid4())


def test_server_registers_and_calls_tool() -> None:
    service, _ = build_service()
    server = build_server(make_settings(), service=service)

    result = asyncio.run(server.call_tool("search_hybrid_context", {"query": "alpha"}))

    assert result.is_error is False
    assert "context" in result.content[0].text  # type: ignore[union-attr]
