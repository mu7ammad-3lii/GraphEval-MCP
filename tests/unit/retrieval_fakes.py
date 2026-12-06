"""In-memory doubles for retrieval, guards and MCP tools (Phase 2)."""

from __future__ import annotations

from typing import Any
from uuid import UUID, uuid4

from src.ingestion.models import CanonicalEntity, EntityMatch
from src.retrieval.models import (
    ChunkHit,
    GraphEdge,
    GraphNode,
    GraphPath,
    HybridContext,
    RetrievalItem,
)


class FakeRedis:
    """Tiny redis-py lookalike covering the guard commands we use."""

    def __init__(self) -> None:
        self.values: dict[str, str] = {}

    def set(self, name: str, value: str, *, nx: bool = False, ex: int | None = None) -> bool | None:
        if nx and name in self.values:
            return None
        self.values[name] = value
        return True

    def get(self, name: str) -> str | None:
        return self.values.get(name)

    def delete(self, *names: str) -> int:
        removed = 0
        for name in names:
            if name in self.values:
                del self.values[name]
                removed += 1
        return removed

    def pipeline(self) -> FakePipeline:
        return FakePipeline(self)


class FakePipeline:
    def __init__(self, redis: FakeRedis) -> None:
        self._redis = redis
        self._ops: list[tuple[Any, ...]] = []

    def incr(self, key: str) -> FakePipeline:
        self._ops.append(("incr", key))
        return self

    def expire(self, key: str, seconds: int) -> FakePipeline:
        self._ops.append(("expire", key, seconds))
        return self

    def execute(self) -> list[Any]:
        results: list[Any] = []
        for op in self._ops:
            if op[0] == "incr":
                key = op[1]
                value = int(self._redis.values.get(key, "0")) + 1
                self._redis.values[key] = str(value)
                results.append(value)
            else:
                results.append(True)
        return results


class FakeVectorStore:
    def __init__(self, hits: list[ChunkHit] | None = None) -> None:
        self.hits = hits or []
        self.calls = 0

    def search(self, tenant_id: UUID, embedding: list[float], *, top_k: int = 10) -> list[ChunkHit]:
        self.calls += 1
        return self.hits[:top_k]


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
        limit: int = 25,
    ) -> list[GraphPath]:
        self.calls += 1
        return self.paths[:limit]

    def downstream(
        self,
        tenant_id: UUID,
        canonical_id: UUID,
        *,
        max_depth: int = 3,
        limit: int = 25,
    ) -> list[GraphPath]:
        self.calls += 1
        return self.paths[:limit]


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


class FakeRetriever:
    def __init__(self, context: HybridContext | None = None) -> None:
        self.context = context
        self.queries: list[tuple[UUID, str, int | None]] = []

    def search(
        self,
        tenant_id: UUID,
        query: str,
        *,
        hops: int | None = None,
        top_k: int | None = None,
    ) -> HybridContext:
        self.queries.append((tenant_id, query, hops))
        return self.context or make_context(query)


def make_node(name: str = "Alpha", entity_type: str = "Component") -> GraphNode:
    return GraphNode(canonical_id=uuid4(), entity_type=entity_type, canonical_name=name)


def make_path() -> GraphPath:
    first = make_node("Alpha", "Component")
    second = make_node("Policy", "Policy")
    edge = GraphEdge(
        source_id=first.canonical_id,
        target_id=second.canonical_id,
        relation_type="GOVERNED_BY",
        weight=2.0,
    )
    return GraphPath(nodes=(first, second), edges=(edge,))


def make_context(query: str = "q") -> HybridContext:
    item = RetrievalItem(
        item_id="chunk:1",
        kind="chunk",
        text="alpha beta",
        score=0.5,
        source={"chunk_id": "1"},
    )
    return HybridContext(
        query=query,
        items=(item,),
        linked_entities=(make_node(),),
        token_estimate=2,
        truncated=False,
    )
