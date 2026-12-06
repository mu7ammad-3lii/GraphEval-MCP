"""Bounded, parameterized Neo4j traversals for retrieval (read-only)."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from neo4j import READ_ACCESS, Driver

from src.ingestion.models import RELATION_TYPES
from src.retrieval.models import GraphEdge, GraphNode, GraphPath

_ALLOWED_TYPES = sorted(RELATION_TYPES)
_MAX_BOUND = 3
_CYCLE_FREE = "all(n IN nodes(p) WHERE single(m IN nodes(p) WHERE m = n))"


class Neo4jGraphStore:
    """Executes bounded multi-hop traversals against the projection.

    Relationship types are a fixed, validated set and hop counts are clamped to
    a small integer, so the only interpolated Cypher fragments are trusted. All
    identifiers, tenants and limits remain query parameters. Every query runs in
    an explicit read transaction with a wall-clock timeout and rejects paths
    that revisit a node.
    """

    def __init__(
        self,
        driver: Driver,
        *,
        database: str = "neo4j",
        timeout_seconds: float = 2.0,
    ) -> None:
        self._driver = driver
        self._database = database
        self._timeout = timeout_seconds

    def subgraph(
        self,
        tenant_id: UUID,
        canonical_ids: list[UUID],
        *,
        hops: int = 2,
        limit: int = 50,
    ) -> list[GraphPath]:
        depth = _bounded(hops)
        if not canonical_ids:
            return []
        query = (
            "MATCH p = (a:OntologyNode {tenant_id: $tenant_id})"
            f"-[*1..{depth}]->(b:OntologyNode {{tenant_id: $tenant_id}}) "
            "WHERE a.canonical_id IN $ids "
            "AND all(rel IN relationships(p) WHERE type(rel) IN $types) "
            f"AND {_CYCLE_FREE} "
            "RETURN p ORDER BY length(p), b.canonical_name LIMIT $limit"
        )
        params = {
            "tenant_id": str(tenant_id),
            "ids": [str(item) for item in canonical_ids],
            "types": _ALLOWED_TYPES,
            "limit": limit,
        }
        return self._run_paths(query, params)

    def downstream(
        self,
        tenant_id: UUID,
        canonical_id: UUID,
        *,
        max_depth: int = 3,
        limit: int = 50,
    ) -> list[GraphPath]:
        depth = _bounded(max_depth)
        query = (
            "MATCH p = (a:OntologyNode {tenant_id: $tenant_id, canonical_id: $canonical_id})"
            f"-[*1..{depth}]->(b:OntologyNode {{tenant_id: $tenant_id}}) "
            "WHERE all(rel IN relationships(p) WHERE type(rel) IN $types) "
            f"AND {_CYCLE_FREE} "
            "RETURN p ORDER BY length(p), b.canonical_name LIMIT $limit"
        )
        params = {
            "tenant_id": str(tenant_id),
            "canonical_id": str(canonical_id),
            "types": _ALLOWED_TYPES,
            "limit": limit,
        }
        return self._run_paths(query, params)

    def paths_by_edge_ids(
        self,
        tenant_id: UUID,
        edge_ids: list[UUID],
        *,
        limit: int = 50,
    ) -> list[GraphPath]:
        if not edge_ids:
            return []
        query = (
            "MATCH p = (a:OntologyNode {tenant_id: $tenant_id})-[r]->"
            "(b:OntologyNode {tenant_id: $tenant_id}) "
            "WHERE r.tenant_id = $tenant_id AND r.edge_id IN $edge_ids "
            "RETURN p LIMIT $limit"
        )
        params = {
            "tenant_id": str(tenant_id),
            "edge_ids": [str(item) for item in edge_ids],
            "limit": limit,
        }
        return self._run_paths(query, params)

    def _run_paths(self, query: str, params: dict[str, Any]) -> list[GraphPath]:
        paths: list[GraphPath] = []
        seen: set[str] = set()
        with self._driver.session(
            database=self._database, default_access_mode=READ_ACCESS
        ) as session:
            tx = session.begin_transaction(timeout=self._timeout)
            try:
                for record in tx.run(query, **params):
                    path = _to_graph_path(record["p"])
                    if path.path_id in seen:
                        continue
                    seen.add(path.path_id)
                    paths.append(path)
                tx.commit()
            except Exception:
                tx.rollback()
                raise
        return paths


def _bounded(value: int) -> int:
    depth = int(value)
    if depth < 1 or depth > _MAX_BOUND:
        raise ValueError(f"hop/depth must be between 1 and {_MAX_BOUND}")
    return depth


def _to_graph_path(raw_path: Any) -> GraphPath:
    raw_nodes = list(raw_path.nodes)
    raw_edges = list(raw_path.relationships)
    nodes = tuple(_to_graph_node(node) for node in raw_nodes)
    edges = tuple(
        GraphEdge(
            source_id=nodes[index].canonical_id,
            target_id=nodes[index + 1].canonical_id,
            relation_type=relationship.type,
            weight=float(relationship.get("weight", 1.0)),
            evidence_chunk_id=_optional_uuid(relationship.get("evidence_chunk_id")),
            edge_id=_optional_uuid(relationship.get("edge_id")),
        )
        for index, relationship in enumerate(raw_edges)
        if index + 1 < len(nodes)
    )
    return GraphPath(nodes=nodes, edges=edges)


def _to_graph_node(node: Any) -> GraphNode:
    return GraphNode(
        canonical_id=UUID(str(node["canonical_id"])),
        entity_type=str(node.get("entity_type", "Entity")),
        canonical_name=str(node.get("canonical_name", "")),
    )


def _optional_uuid(value: Any) -> UUID | None:
    return UUID(str(value)) if value else None
