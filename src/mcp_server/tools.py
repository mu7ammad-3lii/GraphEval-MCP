"""Deterministic MCP tool implementations with strict validation and guardrails."""

from __future__ import annotations

import logging
from typing import Any, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field

from src.config import Settings
from src.db.tools import PostgresToolRepository
from src.guards.idempotency import IdempotencyGuard, idempotency_key, payload_hash
from src.guards.rate_limit import RateLimiter
from src.retrieval.graph_store import Neo4jGraphStore
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.models import GraphPath

logger = logging.getLogger("grapheval.tools")

Severity = Literal["low", "medium", "high", "critical"]

_RISK_BY_SEVERITY: dict[str, float] = {
    "low": 0.2,
    "medium": 0.5,
    "high": 0.8,
    "critical": 1.0,
}


class SearchHybridContextInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=4000)
    hops: int = Field(default=2, ge=1, le=5)


class TraceDownstreamImpactInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    entity_id: UUID
    max_depth: int = Field(default=3, ge=1, le=5)


class CreateImpactAlertInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_id: UUID
    severity: Severity
    summary: str = Field(min_length=1, max_length=2000)
    idempotency_key: str = Field(min_length=8, max_length=128)


class ToolService:
    """Executes MCP tools against the retrieval, alert and audit layers."""

    def __init__(
        self,
        *,
        retriever: HybridRetriever,
        graph_store: Neo4jGraphStore,
        tools_repo: PostgresToolRepository,
        idempotency: IdempotencyGuard,
        limiter: RateLimiter,
        settings: Settings,
    ) -> None:
        self._retriever = retriever
        self._graph_store = graph_store
        self._repo = tools_repo
        self._idempotency = idempotency
        self._limiter = limiter
        self._settings = settings

    def search_hybrid_context(
        self,
        query: str,
        hops: int | None = None,
        *,
        tenant_id: UUID,
        caller_id: str = "mcp",
    ) -> dict[str, Any]:
        payload = SearchHybridContextInput(
            query=query,
            hops=(hops if hops is not None else self._settings.retrieval_default_hops),
        )
        if payload.hops > self._settings.retrieval_max_hops:
            raise ValueError(f"hops must be <= {self._settings.retrieval_max_hops}")
        self._enforce_rate("search_hybrid_context", tenant_id, caller_id)

        context = self._retriever.search(tenant_id, payload.query, hops=payload.hops)
        response = context.to_dict()
        self._audit(
            tenant_id,
            caller_id,
            "search_hybrid_context",
            None,
            payload,
            "allow",
            0.0,
            ["read_only"],
            response,
        )
        return response

    def trace_downstream_impact(
        self,
        entity_id: UUID | str,
        max_depth: int | None = None,
        *,
        tenant_id: UUID,
        caller_id: str = "mcp",
    ) -> dict[str, Any]:
        payload = TraceDownstreamImpactInput(
            entity_id=entity_id,
            max_depth=(max_depth if max_depth is not None else self._settings.trace_max_depth),
        )
        self._enforce_rate("trace_downstream_impact", tenant_id, caller_id)

        paths = self._graph_store.downstream(
            tenant_id,
            payload.entity_id,
            max_depth=payload.max_depth,
            limit=self._settings.retrieval_graph_limit,
        )
        response = {
            "entity_id": str(payload.entity_id),
            "max_depth": payload.max_depth,
            "paths": [_path_to_dict(path) for path in paths],
        }
        self._audit(
            tenant_id,
            caller_id,
            "trace_downstream_impact",
            None,
            payload,
            "allow",
            0.0,
            ["read_only"],
            response,
        )
        return response

    def create_impact_alert(
        self,
        *,
        target_id: UUID | str,
        severity: Severity,
        summary: str,
        idempotency_key_value: str,
        tenant_id: UUID,
        caller_id: str = "mcp",
    ) -> dict[str, Any]:
        payload = CreateImpactAlertInput(
            target_id=target_id,
            severity=severity,
            summary=summary,
            idempotency_key=idempotency_key_value,
        )
        self._enforce_rate("create_impact_alert", tenant_id, caller_id)

        key = idempotency_key(str(tenant_id), "create_impact_alert", payload.idempotency_key)
        if not self._idempotency.reserve(key):
            cached = self._idempotency.load(key)
            if cached is not None:
                self._audit(
                    tenant_id,
                    caller_id,
                    "create_impact_alert",
                    payload.idempotency_key,
                    payload,
                    "duplicate",
                    _RISK_BY_SEVERITY[payload.severity],
                    ["idempotent_replay"],
                    cached,
                )
                return cached
            raise RuntimeError("an identical request is currently in progress")

        try:
            record, created = self._repo.create_alert(
                alert_id=uuid4(),
                tenant_id=tenant_id,
                target_id=payload.target_id,
                severity=payload.severity,
                summary=payload.summary,
                idempotency_key=payload.idempotency_key,
            )
        except Exception:
            self._idempotency.release(key)
            raise

        response = {
            "status": "created" if created else "duplicate",
            **record,
        }
        self._idempotency.store(key, response)
        self._audit(
            tenant_id,
            caller_id,
            "create_impact_alert",
            payload.idempotency_key,
            payload,
            "allow",
            _RISK_BY_SEVERITY[payload.severity],
            ["mutating_tool", f"severity:{payload.severity}"],
            response,
        )
        return response

    def _enforce_rate(self, tool: str, tenant_id: UUID, caller_id: str) -> None:
        scope = f"{tenant_id}:{caller_id}:{tool}"
        if not self._limiter.allow(scope):
            raise ValueError(f"rate limit exceeded for {tool}")

    def _audit(
        self,
        tenant_id: UUID,
        caller_id: str,
        tool: str,
        client_key: str | None,
        payload: BaseModel,
        outcome: str,
        risk_score: float,
        reason_codes: list[str],
        response: dict[str, Any],
    ) -> None:
        self._repo.record_audit(
            audit_id=uuid4(),
            tenant_id=tenant_id,
            caller_id=caller_id,
            tool_name=tool,
            idempotency_key=client_key,
            payload_hash=payload_hash(payload.model_dump(mode="json")),
            decision_outcome=outcome,
            risk_score=risk_score,
            reason_codes=reason_codes,
            response_body=response,
        )


def _path_to_dict(path: GraphPath) -> dict[str, Any]:
    return {
        "path_id": path.path_id,
        "text": path.serialize(),
        "nodes": [
            {
                "canonical_id": str(node.canonical_id),
                "entity_type": node.entity_type,
                "canonical_name": node.canonical_name,
            }
            for node in path.nodes
        ],
        "edges": [
            {
                "source_id": str(edge.source_id),
                "target_id": str(edge.target_id),
                "relation_type": edge.relation_type,
                "weight": edge.weight,
            }
            for edge in path.edges
        ],
    }
