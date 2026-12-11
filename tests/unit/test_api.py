"""Unit tests for HTTP authentication, tenant scoping and approval routing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from uuid import UUID, uuid4

from fastapi.testclient import TestClient
from pydantic import SecretStr
from src.agent.graph import AgentResponse
from src.api.main import create_app
from src.config import Settings
from src.mcp_server.server import build_server
from src.mcp_server.tools import DecisionNotFoundError

from tests.unit.fakes import make_settings


class StubAgent:
    def __init__(self) -> None:
        self.calls: list[tuple[UUID, str]] = []

    async def aquery(
        self,
        tenant_id: UUID,
        query: str,
        *,
        hops: int | None = None,
        top_k: int | None = None,
        caller_id: str = "api",
    ) -> AgentResponse:
        self.calls.append((tenant_id, query))
        return AgentResponse(answer="ok", decision={})


class StubToolService:
    def __init__(self) -> None:
        self.approvals: list[dict[str, Any]] = []

    def approve_decision(self, **kwargs: Any) -> dict[str, Any]:
        self.approvals.append(kwargs)
        return {"status": "APPROVED", "decision_id": str(kwargs["decision_id"])}


@dataclass
class StubServices:
    settings: Settings
    agent: StubAgent
    tool_service: StubToolService

    def close(self) -> None:
        return None


def build(settings: Settings) -> tuple[TestClient, StubServices]:
    services = StubServices(settings=settings, agent=StubAgent(), tool_service=StubToolService())
    return TestClient(create_app(settings, services=services)), services  # type: ignore[arg-type]


def test_local_requests_default_to_configured_tenant() -> None:
    settings = make_settings(environment="local")
    client, services = build(settings)

    with client:
        response = client.post("/v1/query", json={"query": "alpha"})

    assert response.status_code == 200
    assert response.json()["answer"] == "ok"
    assert services.agent.calls == [(settings.default_tenant_id, "alpha")]


def test_production_requires_api_key_fail_closed() -> None:
    settings = make_settings(environment="production", api_key=None)
    client, _ = build(settings)

    with client:
        response = client.post(
            "/v1/query",
            json={"query": "alpha"},
            headers={"X-Tenant-Id": str(uuid4())},
        )

    assert response.status_code == 401


def test_production_requires_tenant_header() -> None:
    settings = make_settings(environment="production", api_key=SecretStr("secret"))
    client, _ = build(settings)

    with client:
        response = client.post(
            "/v1/query",
            json={"query": "alpha"},
            headers={"X-API-Key": "secret"},
        )

    assert response.status_code == 400
    assert "X-Tenant-Id" in response.json()["detail"]


def test_api_key_is_enforced_when_configured() -> None:
    settings = make_settings(environment="production", api_key=SecretStr("secret"))
    client, _ = build(settings)
    tenant = uuid4()

    with client:
        denied = client.post("/v1/query", json={"query": "alpha"})
        allowed = client.post(
            "/v1/query",
            json={"query": "alpha"},
            headers={"X-API-Key": "secret", "X-Tenant-Id": str(tenant)},
        )

    assert denied.status_code == 401
    assert allowed.status_code == 200


def test_invalid_tenant_header_is_rejected() -> None:
    settings = make_settings(environment="local")
    client, _ = build(settings)

    with client:
        response = client.post(
            "/v1/query",
            json={"query": "alpha"},
            headers={"X-Tenant-Id": "not-a-uuid"},
        )

    assert response.status_code == 400


def test_hop_limit_is_enforced() -> None:
    settings = make_settings(environment="local", retrieval_max_hops=2)
    client, _ = build(settings)

    with client:
        response = client.post("/v1/query", json={"query": "alpha", "hops": 3})

    assert response.status_code == 422


def test_approval_endpoint_routes_to_tool_service() -> None:
    settings = make_settings(environment="local")
    client, services = build(settings)
    decision_id = uuid4()

    with client:
        response = client.post(
            f"/v1/decisions/{decision_id}/approve",
            json={"action": "reject", "reason": "insufficient"},
        )

    assert response.status_code == 200
    assert response.json()["status"] == "APPROVED"
    assert services.tool_service.approvals[-1]["decision_id"] == decision_id
    assert services.tool_service.approvals[-1]["action"] == "reject"


def test_decision_not_found_returns_404() -> None:
    settings = make_settings(environment="local")
    client, services = build(settings)

    def _missing(**_: Any) -> dict[str, Any]:
        raise DecisionNotFoundError("decision not found")

    services.tool_service.approve_decision = _missing  # type: ignore[method-assign]
    with client:
        response = client.post(f"/v1/decisions/{uuid4()}/approve", json={"action": "approve"})

    assert response.status_code == 404


def test_health_returns_503_when_degraded() -> None:
    class BrokenPool:
        def connection(self) -> Any:
            raise RuntimeError("pg down")

    class BrokenDriver:
        def session(self, **_: Any) -> Any:
            raise RuntimeError("neo4j down")

    class BrokenRedis:
        def ping(self) -> None:
            raise RuntimeError("redis down")

    @dataclass
    class HealthServices(StubServices):
        pool: Any = None
        driver: Any = None
        redis_client: Any = None

    settings = make_settings(environment="local")
    services = HealthServices(
        settings=settings,
        agent=StubAgent(),
        tool_service=StubToolService(),
        pool=BrokenPool(),
        driver=BrokenDriver(),
        redis_client=BrokenRedis(),
    )
    client = TestClient(create_app(settings, services=services))  # type: ignore[arg-type]

    with client:
        response = client.get("/health")

    assert response.status_code == 503
    assert response.json()["status"] == "degraded"


def test_mcp_server_fails_closed_without_token_in_production() -> None:
    import asyncio

    from mcp.server.mcpserver.exceptions import ToolError

    settings = make_settings(environment="production", mcp_caller_token=None)
    server = build_server(settings, service=StubToolService())  # type: ignore[arg-type]

    async def _call() -> Any:
        return await server.call_tool("search_hybrid_context", {"query": "alpha"})

    try:
        asyncio.run(_call())
    except ToolError as exc:
        assert "caller token" in str(exc)
    else:
        raise AssertionError("expected ToolError when mcp_caller_token is missing in production")
