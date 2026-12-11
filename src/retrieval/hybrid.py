"""Hybrid GraphRAG retrieval: pgvector + Neo4j fused with weighted RRF."""

from __future__ import annotations

from dataclasses import replace
from uuid import UUID

from src.config import Settings
from src.providers.base import EmbeddingProvider
from src.retrieval.entity_linker import EntityDirectory, QueryEntityLinker
from src.retrieval.fusion import order_by_fusion, pack_within_budget, reciprocal_rank_fusion
from src.retrieval.graph_store import Neo4jGraphStore
from src.retrieval.models import (
    ChunkHit,
    EvidenceItem,
    GraphNode,
    GraphPath,
    HybridContext,
    LinkResult,
    RetrievalItem,
)
from src.retrieval.vector_store import PostgresVectorStore
from src.telemetry.otel import query_attributes, span


class HybridRetriever:
    """Runs both retrieval paths and returns a bounded, cited context window."""

    def __init__(
        self,
        *,
        vector_store: PostgresVectorStore,
        graph_store: Neo4jGraphStore,
        linker: QueryEntityLinker,
        directory: EntityDirectory,
        embedder: EmbeddingProvider,
        settings: Settings,
    ) -> None:
        self._vector_store = vector_store
        self._graph_store = graph_store
        self._linker = linker
        self._directory = directory
        self._embedder = embedder
        self._settings = settings

    def link(self, tenant_id: UUID, query: str) -> LinkResult:
        with span("retrieval.link_entities", attributes={"tenant.id": str(tenant_id)}):
            return self._linker.link_query(
                self._directory,
                tenant_id=tenant_id,
                query=query,
                limit=self._settings.retrieval_graph_limit,
            )

    def fetch_evidence(
        self,
        tenant_id: UUID,
        *,
        chunk_ids: list[UUID],
        edge_ids: list[UUID],
    ) -> tuple[EvidenceItem, ...]:
        """Fetch cited chunks/edges for one targeted re-retrieval pass."""
        items: dict[str, EvidenceItem] = {}
        for chunk in self._vector_store.fetch_by_ids(tenant_id, chunk_ids):
            item_id = f"chunk:{chunk.chunk_id}"
            items[item_id] = EvidenceItem(
                evidence_id=item_id,
                source_type="chunk",
                text=chunk.content,
                score=chunk.similarity,
                chunk_ids=(chunk.chunk_id,),
                metadata=_chunk_metadata(chunk),
            )
        for path in self._graph_store.paths_by_edge_ids(tenant_id, edge_ids):
            item_id = f"path:{path.path_id}"
            items[item_id] = EvidenceItem(
                evidence_id=item_id,
                source_type="edge",
                text=path.serialize(),
                score=0.0,
                node_ids=tuple(node.canonical_id for node in path.nodes),
                chunk_ids=tuple(
                    edge.evidence_chunk_id
                    for edge in path.edges
                    if edge.evidence_chunk_id is not None
                ),
                edge_ids=tuple(edge.edge_id for edge in path.edges if edge.edge_id is not None),
                metadata={"path_id": path.path_id},
            )
        return tuple(items.values())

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
        depth = hops if hops is not None else self._settings.retrieval_default_hops
        if depth > self._settings.retrieval_max_hops:
            raise ValueError(f"hops must be <= {self._settings.retrieval_max_hops}")
        k = top_k if top_k is not None else self._settings.retrieval_vector_top_k
        trust = self._settings.graph_fusion_weight if alpha is None else max(0.1, min(0.9, alpha))

        embedding = self._embedder.embed([query])[0]
        link_result = linked or self.link(tenant_id, query)

        with span(
            "retrieval.vector",
            attributes={"tenant.id": str(tenant_id), "retrieval.top_k": k},
        ):
            chunks = self._vector_store.search(tenant_id, embedding, top_k=k)
        max_vector_similarity = max((chunk.similarity for chunk in chunks), default=0.0)

        paths: list[GraphPath] = []
        if not vector_only and link_result.entities:
            with span(
                "retrieval.neo4j",
                attributes={
                    "tenant.id": str(tenant_id),
                    "retrieval.hops": depth,
                    "retrieval.entities": len(link_result.entities),
                },
            ):
                paths = self._graph_store.subgraph(
                    tenant_id,
                    [entity.canonical_id for entity in link_result.entities],
                    hops=depth,
                    limit=self._settings.retrieval_graph_limit,
                )

        items: dict[str, RetrievalItem] = {}
        evidence: dict[str, EvidenceItem] = {}
        for chunk in chunks:
            item_id = f"chunk:{chunk.chunk_id}"
            items[item_id] = RetrievalItem(
                item_id=item_id,
                kind="chunk",
                text=chunk.content,
                score=chunk.similarity,
                source={
                    "chunk_id": str(chunk.chunk_id),
                    "document_id": chunk.document_id,
                    "doc_version": chunk.doc_version,
                    "chunk_index": chunk.chunk_index,
                    "similarity": round(chunk.similarity, 6),
                    "metadata": chunk.metadata,
                },
            )
            evidence[item_id] = EvidenceItem(
                evidence_id=item_id,
                source_type="chunk",
                text=chunk.content,
                score=chunk.similarity,
                chunk_ids=(chunk.chunk_id,),
                metadata=_chunk_metadata(chunk),
            )

        for path in paths:
            item_id = f"path:{path.path_id}"
            items[item_id] = RetrievalItem(
                item_id=item_id,
                kind="path",
                text=path.serialize(),
                score=0.0,
                source=_path_source(path),
            )
            evidence[item_id] = EvidenceItem(
                evidence_id=item_id,
                source_type="edge",
                text=path.serialize(),
                score=0.0,
                node_ids=tuple(node.canonical_id for node in path.nodes),
                chunk_ids=tuple(
                    edge.evidence_chunk_id
                    for edge in path.edges
                    if edge.evidence_chunk_id is not None
                ),
                edge_ids=tuple(edge.edge_id for edge in path.edges if edge.edge_id is not None),
                metadata={"path_id": path.path_id},
            )

        vector_ranking = [f"chunk:{chunk.chunk_id}" for chunk in chunks]
        graph_ranking = [f"path:{path.path_id}" for path in paths]
        with span("retrieval.rrf", attributes={"rrf.k": self._settings.rrf_k}):
            scores = reciprocal_rank_fusion(
                [vector_ranking, graph_ranking],
                k=self._settings.rrf_k,
                weights=[1.0 - trust, trust],
            )
        ordered = order_by_fusion(items, scores)
        scored = [_with_score(item, scores[item.item_id]) for item in ordered]

        kept, used, truncated = pack_within_budget(
            scored,
            max_tokens=self._settings.max_context_tokens,
            encoding_name=self._settings.tokenizer_encoding,
        )
        kept_evidence = tuple(
            replace(evidence[item.item_id], score=scores[item.item_id]) for item in kept
        )

        linked_nodes = tuple(
            GraphNode(
                canonical_id=entity.canonical_id,
                entity_type=entity.entity_type,
                canonical_name=entity.canonical_name,
            )
            for entity in link_result.entities
        )
        retrieval_mode = "VECTOR_ONLY" if vector_only else "HYBRID_GRAPH"
        with span(
            "retrieval.context",
            attributes={
                **query_attributes(query),
                "retrieval.mode": retrieval_mode,
                "retrieval.items": len(kept_evidence),
                "retrieval.tokens": used,
            },
        ):
            pass
        return HybridContext(
            query=query,
            items=kept_evidence,
            linked_entities=linked_nodes,
            token_estimate=used,
            truncated=truncated,
            link_confidence=link_result.confidence,
            retrieval_mode=retrieval_mode,
            max_vector_similarity=max_vector_similarity,
        )


def _chunk_metadata(chunk: ChunkHit) -> dict[str, object]:
    return {
        **chunk.metadata,
        "document_id": chunk.document_id,
        "doc_version": chunk.doc_version,
        "chunk_index": chunk.chunk_index,
    }


def _with_score(item: RetrievalItem, score: float) -> RetrievalItem:
    return replace(item, score=score)


def _path_source(path: GraphPath) -> dict[str, object]:
    return {
        "path_id": path.path_id,
        "length": len(path.edges),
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
