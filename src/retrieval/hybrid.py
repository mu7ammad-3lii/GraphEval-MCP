"""Hybrid GraphRAG retrieval: pgvector + Neo4j fused with RRF."""

from __future__ import annotations

from uuid import UUID

from src.config import Settings
from src.providers.base import EmbeddingProvider
from src.retrieval.entity_linker import EntityDirectory, QueryEntityLinker
from src.retrieval.fusion import order_by_fusion, pack_within_budget, reciprocal_rank_fusion
from src.retrieval.graph_store import Neo4jGraphStore
from src.retrieval.models import (
    GraphNode,
    GraphPath,
    HybridContext,
    RetrievalItem,
)
from src.retrieval.vector_store import PostgresVectorStore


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

    def search(
        self,
        tenant_id: UUID,
        query: str,
        *,
        hops: int | None = None,
        top_k: int | None = None,
    ) -> HybridContext:
        depth = hops if hops is not None else self._settings.retrieval_default_hops
        k = top_k if top_k is not None else self._settings.retrieval_vector_top_k

        linked = self._linker.link(
            self._directory,
            tenant_id=tenant_id,
            query=query,
            limit=self._settings.retrieval_graph_limit,
        )
        embedding = self._embedder.embed([query])[0]
        chunks = self._vector_store.search(tenant_id, embedding, top_k=k)
        paths = self._graph_store.subgraph(
            tenant_id,
            [entity.canonical_id for entity in linked],
            hops=depth,
            limit=self._settings.retrieval_graph_limit,
        )

        items: dict[str, RetrievalItem] = {}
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
                    "similarity": round(chunk.similarity, 6),
                    "metadata": chunk.metadata,
                },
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

        vector_ranking = [f"chunk:{chunk.chunk_id}" for chunk in chunks]
        graph_ranking = [f"path:{path.path_id}" for path in paths]
        scores = reciprocal_rank_fusion([vector_ranking, graph_ranking], k=self._settings.rrf_k)
        ordered = order_by_fusion(items, scores)
        scored = [_with_score(item, scores[item.item_id]) for item in ordered]

        kept, used, truncated = pack_within_budget(
            scored,
            max_tokens=self._settings.max_context_tokens,
            encoding_name=self._settings.tokenizer_encoding,
        )

        linked_nodes = tuple(
            GraphNode(
                canonical_id=entity.canonical_id,
                entity_type=entity.entity_type,
                canonical_name=entity.canonical_name,
            )
            for entity in linked
        )
        return HybridContext(
            query=query,
            items=tuple(kept),
            linked_entities=linked_nodes,
            token_estimate=used,
            truncated=truncated,
        )


def _with_score(item: RetrievalItem, score: float) -> RetrievalItem:
    return RetrievalItem(
        item_id=item.item_id,
        kind=item.kind,
        text=item.text,
        score=score,
        source=item.source,
    )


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
