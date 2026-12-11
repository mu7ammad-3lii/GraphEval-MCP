"""Deterministic MCP tool implementations with governance and guardrails."""

from __future__ import annotations

import logging
from typing import Any, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field

from src.agent.decision import DecisionContext, DecisionProvider
from src.config import Settings
from src.db.decisions import PostgresDecisionRepository
from src.db.tools import PostgresToolRepository
from src.guards.idempotency import (
    IdempotencyConflict,
    IdempotencyGuard,
    IdempotencyMismatch,
    idempotency_key,
    payload_hash,
)
from src.guards.rate_limit import RateLimiter
from src.retrieval.graph_store import Neo4jGraphStore
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.models import GraphPath
from src.telemetry.otel import span

logger = logging.getLogger("grapheval.tools")

Severity = Literal["low", "medium", "high", "critical"]


class DecisionNotFoundError(Exception):
    """Raised when a referenced decision request does not exist for the tenant."""


class SearchHybridContextInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=4000)
    hops: int = Field(default=2, ge=1, le=3)


class TraceDownstreamImpactInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    entity_id: UUID
    max_depth: int = Field(default=3, ge=1, le=3)


class CreateImpactAlertInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target_id: UUID
    severity: Severity
    summary: str = Field(min_length=1, max_length=2000)
    idempotency_key: str = Field(min_length=8, max_length=128)


class ToolService:
    """Executes MCP tools against the retrieval, governance and audit layers."""

    def __init__(
        self,
        *,
        retriever: HybridRetriever,
        graph_store: Neo4jGraphStore,
        tools_repo: PostgresToolRepository,
        decisions_repo: PostgresDecisionRepository,
        decision: DecisionProvider,
        idempotency: IdempotencyGuard,
        limiter: RateLimiter,
        settings: Settings,
    ) -> None:
        self._retriever = retriever
        self._graph_store = graph_store
        self._repo = tools_repo
        self._decisions_repo = decisions_repo
        self._decision = decision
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
        self._limiter.check(f"{tenant_id}:{caller_id}:search_hybrid_context")

        with span(
            "mcp.tool_execute",
            attributes={"tool.name": "search_hybrid_context", "tenant.id": str(tenant_id)},
        ):
            linked = self._retriever.link(tenant_id, payload.query)
            decision = self._decision.evaluate(
                DecisionContext(
                    tenant_id=tenant_id,
                    query=payload.query,
                    intent_type="lookup",
                    entity_link_confidence=linked.confidence,
                    resolved_entity_count=len(linked.entities),
                    hops_requested=payload.hops,
                    caller_id=caller_id,
                )
            )
            context = self._retriever.search(
                tenant_id,
                payload.query,
                hops=payload.hops,
                vector_only=decision.retrieval_mode == "VECTOR_ONLY",
                alpha=decision.alpha,
                linked=linked,
            )
            response = {**context.to_dict(), "decision": decision.to_dict()}
            self._audit(
                tenant_id,
                caller_id,
                "search_hybrid_context",
                None,
                payload,
                decision.governance,
                decision.risk_score,
                decision.reason_codes,
                response,
                decision.retrieval_mode,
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
        self._limiter.check(f"{tenant_id}:{caller_id}:trace_downstream_impact")

        with span(
            "mcp.tool_execute",
            attributes={"tool.name": "trace_downstream_impact", "tenant.id": str(tenant_id)},
        ):
            decision = self._decision.evaluate(
                DecisionContext(
                    tenant_id=tenant_id,
                    intent_type="impact_analysis",
                    entity_link_confidence=1.0,
                    resolved_entity_count=1,
                    hops_requested=payload.max_depth,
                    caller_id=caller_id,
                )
            )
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
                "decision": decision.to_dict(),
            }
            self._audit(
                tenant_id,
                caller_id,
                "trace_downstream_impact",
                None,
                payload,
                decision.governance,
                decision.risk_score,
                decision.reason_codes,
                response,
                decision.retrieval_mode,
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
        self._limiter.check(f"{tenant_id}:{caller_id}:create_impact_alert")

        request_hash = payload_hash(payload.model_dump(mode="json"))
        key = idempotency_key(str(tenant_id), "create_impact_alert", payload.idempotency_key)
        outcome = self._idempotency.begin(key, request_hash)
        if outcome.state == "replay":
            response = outcome.response or {}
            self._audit(
                tenant_id,
                caller_id,
                "create_impact_alert",
                payload.idempotency_key,
                payload,
                "AUTO_APPROVE",
                0.0,
                ["idempotent_replay"],
                response,
                None,
            )
            return response
        if outcome.state == "in_progress":
            raise IdempotencyConflict("an identical request is currently in progress")
        if outcome.state == "mismatch":
            raise IdempotencyMismatch("idempotency key reused with a different payload")

        decision = self._decision.evaluate(
            DecisionContext(
                tenant_id=tenant_id,
                intent_type="mutation",
                mutating=True,
                entity_link_confidence=1.0,
                resolved_entity_count=0,
                hops_requested=0,
                severity=payload.severity,
                caller_id=caller_id,
            )
        )
        try:
            response = self._run_mutation(payload, tenant_id, caller_id, decision.to_dict())
        except Exception:
            self._idempotency.release(key, request_hash)
            raise

        self._idempotency.complete(key, request_hash, response)
        self._audit(
            tenant_id,
            caller_id,
            "create_impact_alert",
            payload.idempotency_key,
            payload,
            decision.governance,
            decision.risk_score,
            decision.reason_codes,
            response,
            decision.retrieval_mode,
        )
        return response

    def _run_mutation(
        self,
        payload: CreateImpactAlertInput,
        tenant_id: UUID,
        caller_id: str,
        decision: dict[str, Any],
    ) -> dict[str, Any]:
        governance = decision["governance"]
        if governance == "REJECT_INSUFFICIENT_EVIDENCE":
            return {"status": "rejected", "decision": decision}

        request_context = {
            "target_id": str(payload.target_id),
            "severity": payload.severity,
            "summary": payload.summary,
            "idempotency_key": payload.idempotency_key,
        }
        if governance == "REQUIRE_HUMAN_APPROVAL":
            decision_id = uuid4()
            record = self._decisions_repo.create_pending(
                decision_id=decision_id,
                tenant_id=tenant_id,
                caller_id=caller_id,
                tool_name="create_impact_alert",
                disposition=decision["governance"],
                retrieval_mode=decision["retrieval_mode"],
                risk_score=float(decision["risk_score"]),
                confidence=float(decision["confidence"]),
                reason_codes=list(decision["reason_codes"]),
                context=request_context,
                idempotency_key=payload.idempotency_key,
                payload_hash=payload_hash(payload.model_dump(mode="json")),
            )
            return {
                "status": "pending_approval",
                "decision_id": record["decision_id"],
                "decision": decision,
                "request": request_context,
            }

        record, created = self._repo.create_alert(
            alert_id=uuid4(),
            tenant_id=tenant_id,
            target_id=payload.target_id,
            severity=payload.severity,
            summary=payload.summary,
            idempotency_key=payload.idempotency_key,
        )
        return {
            "status": "created" if created else "duplicate",
            **record,
            "decision": decision,
        }

    def approve_decision(
        self,
        *,
        tenant_id: UUID,
        decision_id: UUID,
        action: Literal["approve", "reject"] = "approve",
        approved_by: str = "api",
    ) -> dict[str, Any]:
        record = self._decisions_repo.get(tenant_id, decision_id)
        if record is None:
            raise DecisionNotFoundError(f"decision {decision_id} not found")
        if record["status"] != "PENDING":
            raise IdempotencyConflict(f"decision {decision_id} is already {record['status']}")

        if action == "reject":
            updated = self._decisions_repo.decide(
                tenant_id, decision_id, status="REJECTED", approved_by=approved_by
            )
            if updated is None:  # pragma: no cover - race
                raise IdempotencyConflict(f"decision {decision_id} was already resolved")
            return {"decision_id": str(decision_id), "status": "REJECTED", "decision": updated}

        updated = self._decisions_repo.decide(
            tenant_id, decision_id, status="APPROVED", approved_by=approved_by
        )
        if updated is None:  # pragma: no cover - race
            raise IdempotencyConflict(f"decision {decision_id} was already resolved")

        context = updated["context"]
        alert, created = self._repo.create_alert(
            alert_id=uuid4(),
            tenant_id=tenant_id,
            target_id=UUID(str(context["target_id"])),
            severity=str(context["severity"]),
            summary=str(context["summary"]),
            idempotency_key=str(context["idempotency_key"]),
        )
        self._audit(
            tenant_id,
            approved_by,
            "approve_decision",
            updated["idempotency_key"],
            SearchHybridContextInput(query="decision approval"),
            "AUTO_APPROVE",
            0.0,
            ["human_approved"],
            {"alert": alert},
            updated["retrieval_mode"],
        )
        return {
            "decision_id": str(decision_id),
            "status": "APPROVED",
            "created": created,
            "alert": alert,
            "decision": updated,
        }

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
        retrieval_mode: str | None,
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
            retrieval_mode=retrieval_mode,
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
                "evidence_chunk_id": (
                    str(edge.evidence_chunk_id) if edge.evidence_chunk_id else None
                ),
                "edge_id": str(edge.edge_id) if edge.edge_id else None,
            }
            for edge in path.edges
        ],
    }
