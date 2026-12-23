"""Hybrid GraphRAG retrieval: pgvector + Neo4j fused with weighted RRF."""

from __future__ import annotations

import re
from collections.abc import Sequence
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

_TOKEN = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "by",
        "can",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "here",
        "how",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "may",
        "must",
        "no",
        "not",
        "of",
        "on",
        "or",
        "per",
        "such",
        "than",
        "that",
        "the",
        "their",
        "then",
        "there",
        "these",
        "this",
        "those",
        "to",
        "use",
        "used",
        "uses",
        "using",
        "via",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "why",
        "will",
        "with",
    }
)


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
        candidates: list[GraphPath] = []
        if not vector_only and link_result.entities:
            with span(
                "retrieval.neo4j",
                attributes={
                    "tenant.id": str(tenant_id),
                    "retrieval.hops": depth,
                    "retrieval.entities": len(link_result.entities),
                },
            ):
                candidates = self._graph_store.subgraph(
                    tenant_id,
                    [entity.canonical_id for entity in link_result.entities],
                    hops=depth,
                    limit=self._settings.retrieval_graph_limit,
                )
            paths = _select_paths(
                candidates,
                query=query,
                chunks=chunks,
                max_paths=self._settings.retrieval_max_paths,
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
            max_items=self._settings.retrieval_max_evidence_items,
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
                "retrieval.path_candidates": len(candidates),
                "retrieval.paths": len(paths),
                "retrieval.max_paths": self._settings.retrieval_max_paths,
                "retrieval.max_items": self._settings.retrieval_max_evidence_items,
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


def _content_tokens(text: str) -> set[str]:
    tokens = {_singular(token) for token in _TOKEN.findall(text.lower())}
    return {token for token in tokens if len(token) > 1 and token not in _STOPWORDS}


def _singular(token: str) -> str:
    if len(token) > 3 and token.endswith("ies"):
        return f"{token[:-3]}y"
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def _path_rank(
    path: GraphPath,
    *,
    query_tokens: set[str],
    chunk_similarity: dict[UUID, float],
) -> tuple[int, float, float, int, str]:
    overlap = len(query_tokens & _content_tokens(path.serialize()))
    support = max(
        (
            chunk_similarity.get(edge.evidence_chunk_id, 0.0)
            for edge in path.edges
            if edge.evidence_chunk_id is not None
        ),
        default=0.0,
    )
    edge_count = max(len(path.edges), 1)
    average_weight = sum(edge.weight for edge in path.edges) / edge_count
    return (-overlap, -round(support, 6), -average_weight, -edge_count, path.path_id)


def _is_subpath(candidate: GraphPath, selected: GraphPath) -> bool:
    def edge_chain(path: GraphPath) -> list[tuple[UUID, UUID, str]]:
        return [(edge.source_id, edge.target_id, edge.relation_type) for edge in path.edges]

    candidate_chain = edge_chain(candidate)
    selected_chain = edge_chain(selected)
    if not candidate_chain or len(candidate_chain) > len(selected_chain):
        return False
    width = len(candidate_chain)
    return any(
        selected_chain[index : index + width] == candidate_chain
        for index in range(len(selected_chain) - width + 1)
    )


def _select_paths(
    paths: Sequence[GraphPath],
    *,
    query: str,
    chunks: Sequence[ChunkHit],
    max_paths: int,
) -> list[GraphPath]:
    """Rank graph paths by query relevance and keep non-redundant chains.

    Path score combines lexical relevance to the query, support from the
    vector-ranked chunks backing the edges, edge weight, and path length.
    Shorter paths already contained in a selected longer chain are dropped so
    the context does not repeat the same relationships at several depths.
    """
    query_tokens = _content_tokens(query)
    chunk_similarity = {chunk.chunk_id: chunk.similarity for chunk in chunks}
    ordered = sorted(
        paths,
        key=lambda path: _path_rank(
            path, query_tokens=query_tokens, chunk_similarity=chunk_similarity
        ),
    )
    groups: dict[UUID, list[GraphPath]] = {}
    for path in ordered:
        if not path.nodes:
            continue
        groups.setdefault(path.nodes[0].canonical_id, []).append(path)

    selected: list[GraphPath] = []
    positions = {group_id: 0 for group_id in groups}
    while len(selected) < max_paths:
        progressed = False
        for group_id, group in groups.items():
            index = positions[group_id]
            while index < len(group):
                candidate = group[index]
                index += 1
                if any(_is_subpath(candidate, existing) for existing in selected):
                    continue
                selected.append(candidate)
                progressed = True
                break
            positions[group_id] = index
            if len(selected) >= max_paths:
                break
        if not progressed:
            break
    return selected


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
