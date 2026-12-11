"""In-memory doubles for retrieval, guards and governed MCP tools (Phase 3)."""

from __future__ import annotations

from typing import Any, Literal
from uuid import UUID, uuid4

from src.agent.decision import DecisionContext, DecisionResult
from src.ingestion.models import CanonicalEntity, EntityMatch
from src.retrieval.models import (
    ChunkHit,
    EvidenceItem,
    GraphEdge,
    GraphNode,
    GraphPath,
    HybridContext,
    LinkResult,
)


class FakeVectorStore:
    def __init__(self, hits: list[ChunkHit] | None = None) -> None:
        self.hits = hits or []
        self.calls = 0

    def search(self, tenant_id: UUID, embedding: list[float], *, top_k: int = 10) -> list[ChunkHit]:
        self.calls += 1
        return self.hits[:top_k]

    def fetch_by_ids(self, tenant_id: UUID, chunk_ids: list[UUID]) -> list[ChunkHit]:
        wanted = set(chunk_ids)
        return [hit for hit in self.hits if hit.chunk_id in wanted]


class FakeGraphStore:
    def __init__(self, paths: list[GraphPath] | None = None) -> None:
        self.paths = paths or []
        self.calls = 0

    def subgraph(
        self,
        tenant_id: UUID,
        canonical_ids: list[UUID],
        *,
        hops: int = 2,
        limit: int = 50,
    ) -> list[GraphPath]:
        self.calls += 1
        return self.paths[:limit]

    def downstream(
        self,
        tenant_id: UUID,
        canonical_id: UUID,
        *,
        max_depth: int = 3,
        limit: int = 50,
    ) -> list[GraphPath]:
        self.calls += 1
        return self.paths[:limit]

    def paths_by_edge_ids(
        self, tenant_id: UUID, edge_ids: list[UUID], *, limit: int = 50
    ) -> list[GraphPath]:
        wanted = set(edge_ids)
        return [path for path in self.paths if any(edge.edge_id in wanted for edge in path.edges)][
            :limit
        ]


class FakeDirectory:
    def __init__(
        self,
        exact: list[CanonicalEntity] | None = None,
        nearest: list[EntityMatch] | None = None,
    ) -> None:
        self.exact = exact or []
        self._nearest = nearest or []

    def find_by_text(
        self, tenant_id: UUID, normalized_query: str, *, limit: int = 10
    ) -> list[CanonicalEntity]:
        return self.exact[:limit]

    def nearest(
        self,
        tenant_id: UUID,
        embedding: list[float],
        *,
        min_similarity: float,
        limit: int = 10,
    ) -> list[EntityMatch]:
        return [match for match in self._nearest if match.similarity >= min_similarity][:limit]


class FakeToolRepository:
    def __init__(self) -> None:
        self.alerts: dict[tuple[UUID, str], dict[str, Any]] = {}
        self.audits: list[dict[str, Any]] = []

    def create_alert(
        self,
        *,
        alert_id: UUID,
        tenant_id: UUID,
        target_id: UUID,
        severity: str,
        summary: str,
        idempotency_key: str,
    ) -> tuple[dict[str, Any], bool]:
        key = (tenant_id, idempotency_key)
        if key in self.alerts:
            return self.alerts[key], False
        record = {
            "alert_id": str(alert_id),
            "tenant_id": str(tenant_id),
            "target_id": str(target_id),
            "severity": severity,
            "summary": summary,
            "idempotency_key": idempotency_key,
            "created_at": "2026-12-06T00:00:00+00:00",
        }
        self.alerts[key] = record
        return record, True

    def record_audit(self, **kwargs: Any) -> None:
        self.audits.append(kwargs)


class FakeDecisionRepository:
    def __init__(self) -> None:
        self.records: dict[tuple[UUID, UUID], dict[str, Any]] = {}

    @staticmethod
    def _key(tenant_id: UUID, decision_id: UUID) -> tuple[UUID, UUID]:
        return (UUID(str(tenant_id)), UUID(str(decision_id)))

    def create_pending(self, **kwargs: Any) -> dict[str, Any]:
        record = {
            **kwargs,
            "decision_id": str(kwargs["decision_id"]),
            "tenant_id": str(kwargs["tenant_id"]),
            "status": "PENDING",
            "approved_by": None,
            "approved_at": None,
            "created_at": "2026-12-06T00:00:00+00:00",
        }
        self.records[self._key(kwargs["tenant_id"], kwargs["decision_id"])] = record
        return record

    def get(self, tenant_id: UUID, decision_id: UUID) -> dict[str, Any] | None:
        return self.records.get(self._key(tenant_id, decision_id))

    def decide(
        self,
        tenant_id: UUID,
        decision_id: UUID,
        *,
        status: str,
        approved_by: str,
    ) -> dict[str, Any] | None:
        record = self.records.get(self._key(tenant_id, decision_id))
        if record is None or record["status"] != "PENDING":
            return None
        record["status"] = status
        record["approved_by"] = approved_by
        record["approved_at"] = "2026-12-06T00:00:00+00:00"
        return record


class StaticDecisionProvider:
    def __init__(self, result: DecisionResult) -> None:
        self.result = result
        self.contexts: list[DecisionContext] = []

    def evaluate(self, context: DecisionContext) -> DecisionResult:
        self.contexts.append(context)
        return self.result


class FakeRetriever:
    def __init__(
        self,
        context: HybridContext | None = None,
        link_result: LinkResult | None = None,
        fetch_items: tuple[EvidenceItem, ...] = (),
    ) -> None:
        self.context = context
        self.link_result = link_result or LinkResult(entities=(), confidence=0.0, method="none")
        self.fetch_items = fetch_items
        self.queries: list[tuple[UUID, str, int | None]] = []
        self.fetched: list[tuple[list[UUID], list[UUID]]] = []

    def link(self, tenant_id: UUID, query: str) -> LinkResult:
        return self.link_result

    def search(
        self,
        tenant_id: UUID,
        query: str,
        *,
        hops: int | None = None,
        top_k: int | None = None,
        vector_only: bool = False,
        alpha: float | None = None,
        linked: LinkResult | None = None,
    ) -> HybridContext:
        self.queries.append((tenant_id, query, hops))
        return self.context or make_context(
            query, retrieval_mode="VECTOR_ONLY" if vector_only else "HYBRID_GRAPH"
        )

    def fetch_evidence(
        self, tenant_id: UUID, *, chunk_ids: list[UUID], edge_ids: list[UUID]
    ) -> tuple[EvidenceItem, ...]:
        self.fetched.append((chunk_ids, edge_ids))
        return self.fetch_items


def make_node(name: str = "Alpha", entity_type: str = "Component") -> GraphNode:
    return GraphNode(canonical_id=uuid4(), entity_type=entity_type, canonical_name=name)


def make_path() -> GraphPath:
    first = make_node("Alpha", "Component")
    second = make_node("Policy", "Policy")
    edge_id = uuid4()
    chunk_id = uuid4()
    edge = GraphEdge(
        source_id=first.canonical_id,
        target_id=second.canonical_id,
        relation_type="GOVERNED_BY",
        weight=2.0,
        evidence_chunk_id=chunk_id,
        edge_id=edge_id,
    )
    return GraphPath(nodes=(first, second), edges=(edge,))


def make_context(query: str = "q", retrieval_mode: str = "HYBRID_GRAPH") -> HybridContext:
    chunk_id = uuid4()
    item = EvidenceItem(
        evidence_id=f"chunk:{chunk_id}",
        source_type="chunk",
        text="alpha beta",
        score=0.5,
        chunk_ids=(chunk_id,),
    )
    return HybridContext(
        query=query,
        items=(item,),
        linked_entities=(make_node(),),
        token_estimate=2,
        truncated=False,
        link_confidence=1.0,
        retrieval_mode=retrieval_mode,
        max_vector_similarity=0.5,
    )


def make_decision(
    governance: Literal[
        "AUTO_APPROVE", "REQUIRE_HUMAN_APPROVAL", "REJECT_INSUFFICIENT_EVIDENCE"
    ] = "AUTO_APPROVE",
    retrieval_mode: Literal["VECTOR_ONLY", "HYBRID_GRAPH"] = "HYBRID_GRAPH",
) -> DecisionResult:
    return DecisionResult(
        retrieval_mode=retrieval_mode,
        governance=governance,
        risk_score=0.1 if governance == "AUTO_APPROVE" else 0.9,
        confidence=0.9,
        reason_codes=["test"],
        alpha=0.5,
        provider="test",
    )
