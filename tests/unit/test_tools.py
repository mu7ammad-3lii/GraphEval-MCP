"""Unit tests for MCP tool validation, governance and guardrails."""

from __future__ import annotations

import asyncio
from uuid import uuid4

import fakeredis
import pytest
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import SecretStr, ValidationError
from src.guards.idempotency import IdempotencyGuard
from src.guards.rate_limit import RateLimiter, RateLimitExceeded
from src.mcp_server.server import build_server
from src.mcp_server.tools import ToolService
from src.retrieval.models import GraphPath

from tests.unit.fakes import make_settings
from tests.unit.retrieval_fakes import (
    FakeDecisionRepository,
    FakeGraphStore,
    FakeRetriever,
    FakeToolRepository,
    StaticDecisionProvider,
    make_decision,
    make_path,
)


def build_service(
    *,
    paths: list[GraphPath] | None = None,
    rate_limit: int = 100,
    settings=None,
    decision=None,
    decisions: FakeDecisionRepository | None = None,
) -> tuple[ToolService, FakeToolRepository, FakeDecisionRepository]:
    settings = settings or make_settings()
    redis = fakeredis.FakeRedis()
    repo = FakeToolRepository()
    decisions_repo = decisions or FakeDecisionRepository()
    service = ToolService(
        retriever=FakeRetriever(),
        graph_store=FakeGraphStore(paths or [make_path()]),
        tools_repo=repo,
        decisions_repo=decisions_repo,  # type: ignore[arg-type]
        decision=decision or StaticDecisionProvider(make_decision()),
        idempotency=IdempotencyGuard(redis, ttl_seconds=60),
        limiter=RateLimiter(redis, limit=rate_limit, clock=lambda: 1.0),
        settings=settings,
    )
    return service, repo, decisions_repo


def test_search_hybrid_context_returns_context_and_audits() -> None:
    service, repo, _ = build_service()
    tenant = uuid4()

    response = service.search_hybrid_context("alpha dependents", tenant_id=tenant)

    assert response["query"] == "alpha dependents"
    assert response["context"]
    assert response["decision"]["governance"] == "AUTO_APPROVE"
    assert repo.audits[-1]["tool_name"] == "search_hybrid_context"
    assert repo.audits[-1]["decision_outcome"] == "AUTO_APPROVE"


def test_trace_downstream_impact_serializes_paths() -> None:
    service, _, _ = build_service()

    response = service.trace_downstream_impact(uuid4(), tenant_id=uuid4())

    assert response["paths"][0]["text"].startswith("Alpha")
    assert response["paths"][0]["edges"][0]["relation_type"] == "GOVERNED_BY"


def test_create_alert_is_idempotent() -> None:
    service, repo, _ = build_service()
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
    assert [audit["decision_outcome"] for audit in repo.audits] == [
        "AUTO_APPROVE",
        "AUTO_APPROVE",
    ]


def test_mutating_tool_is_rate_limited() -> None:
    service, _, _ = build_service(rate_limit=1)
    tenant = uuid4()
    kwargs = {
        "target_id": uuid4(),
        "severity": "low",
        "summary": "note",
        "idempotency_key_value": "abcdefgh",
        "tenant_id": tenant,
    }
    service.create_impact_alert(**kwargs)  # type: ignore[arg-type]

    with pytest.raises(RateLimitExceeded, match="rate limit"):
        service.create_impact_alert(**kwargs)  # type: ignore[arg-type]


def test_mutation_requiring_approval_is_persisted() -> None:
    decision = StaticDecisionProvider(make_decision(governance="REQUIRE_HUMAN_APPROVAL"))
    service, repo, decisions = build_service(decision=decision)
    tenant = uuid4()

    response = service.create_impact_alert(
        target_id=uuid4(),
        severity="high",
        summary="requires review",
        idempotency_key_value="approval-key-1",
        tenant_id=tenant,
    )

    assert response["status"] == "pending_approval"
    assert response["decision_id"]
    assert not repo.alerts
    assert len(decisions.records) == 1
    assert repo.audits[-1]["decision_outcome"] == "REQUIRE_HUMAN_APPROVAL"


def test_rejected_mutation_creates_no_alert() -> None:
    decision = StaticDecisionProvider(make_decision(governance="REJECT_INSUFFICIENT_EVIDENCE"))
    service, repo, _ = build_service(decision=decision)

    response = service.create_impact_alert(
        target_id=uuid4(),
        severity="critical",
        summary="blocked",
        idempotency_key_value="rejected-key-1",
        tenant_id=uuid4(),
    )

    assert response["status"] == "rejected"
    assert not repo.alerts


def test_approving_pending_decision_creates_alert() -> None:
    decision = StaticDecisionProvider(make_decision(governance="REQUIRE_HUMAN_APPROVAL"))
    service, repo, _ = build_service(decision=decision)
    tenant = uuid4()

    pending = service.create_impact_alert(
        target_id=uuid4(),
        severity="medium",
        summary="needs approval",
        idempotency_key_value="approval-key-2",
        tenant_id=tenant,
    )

    approved = service.approve_decision(
        tenant_id=tenant,
        decision_id=pending["decision_id"],
        action="approve",
        approved_by="tester",
    )

    assert approved["status"] == "APPROVED"
    assert approved["alert"]["summary"] == "needs approval"
    assert len(repo.alerts) == 1


def test_empty_query_is_rejected() -> None:
    service, _, _ = build_service()

    with pytest.raises(ValidationError):
        service.search_hybrid_context("", tenant_id=uuid4())


def test_hops_above_configured_max_rejected() -> None:
    service, _, _ = build_service(
        settings=make_settings(retrieval_max_hops=2, retrieval_default_hops=2)
    )

    with pytest.raises(ValueError, match="hops"):
        service.search_hybrid_context("alpha", hops=3, tenant_id=uuid4())


def test_server_registers_and_calls_tool() -> None:
    service, _, _ = build_service()
    server = build_server(make_settings(), service=service)

    result = asyncio.run(server.call_tool("search_hybrid_context", {"query": "alpha"}))

    assert result.is_error is False
    assert "context" in result.content[0].text  # type: ignore[union-attr]


def test_server_requires_caller_token_when_configured() -> None:
    service, _, _ = build_service()
    settings = make_settings(mcp_caller_token=SecretStr("secret-token"))
    server = build_server(settings, service=service)

    with pytest.raises(ToolError, match="caller token"):
        asyncio.run(server.call_tool("search_hybrid_context", {"query": "alpha"}))

    allowed = asyncio.run(
        server.call_tool(
            "search_hybrid_context",
            {"query": "alpha", "caller_token": "secret-token"},
        )
    )
    assert allowed.is_error is False
