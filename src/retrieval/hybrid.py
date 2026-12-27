"""Hybrid GraphRAG retrieval: pgvector + Neo4j fused with weighted RRF."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import replace
from uuid import UUID

from src.config import Settings
from src.ingestion.identity import parse_version_identity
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

_CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z]|\d|\b)|[A-Z]?[a-z]+|[0-9]+|[a-z0-9]+")
_SPLIT = re.compile(r"[^a-z0-9]+")
_FOCUS_CLAUSE = re.compile(r"\b(?:which|what|who)\b(.{0,120})")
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
                metadata=_path_evidence_metadata(path),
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
                max_paths_per_entity=self._settings.retrieval_max_paths_per_entity,
                linked_ids={entity.canonical_id for entity in link_result.entities},
                linked_names=[entity.canonical_name for entity in link_result.entities],
            )

        if vector_only:
            evidence_chunks = list(chunks)
        elif paths:
            backing_ids: list[UUID] = []
            seen_backing: set[UUID] = set()
            for path in paths:
                for edge in path.edges:
                    chunk_id = edge.evidence_chunk_id
                    if chunk_id is None or chunk_id in seen_backing:
                        continue
                    seen_backing.add(chunk_id)
                    backing_ids.append(chunk_id)
            by_id = {chunk.chunk_id: chunk for chunk in chunks}
            missing_ids = [chunk_id for chunk_id in backing_ids if chunk_id not in by_id]
            if missing_ids:
                for fetched in self._vector_store.fetch_by_ids(tenant_id, missing_ids):
                    by_id[fetched.chunk_id] = fetched
            evidence_chunks = [by_id[chunk_id] for chunk_id in backing_ids if chunk_id in by_id]
        else:
            evidence_chunks = list(chunks[: self._settings.retrieval_fallback_chunks])

        items: dict[str, RetrievalItem] = {}
        evidence: dict[str, EvidenceItem] = {}
        for chunk in evidence_chunks:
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
                metadata=_path_evidence_metadata(path),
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


def _stem(token: str) -> str:
    if len(token) > 4 and token.endswith("ies"):
        return f"{token[:-3]}y"
    if len(token) > 5 and token.endswith("ing"):
        return token[:-3]
    if len(token) > 4 and token.endswith("ed"):
        return token[:-2]
    if len(token) > 5 and token.endswith("es"):
        return token[:-2]
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def _content_tokens(text: str) -> set[str]:
    tokens: set[str] = set()
    for chunk in _CAMEL.findall(text):
        for piece in _SPLIT.split(chunk.lower()):
            if not piece:
                continue
            token = _stem(piece)
            if len(token) > 1 and token not in _STOPWORDS:
                tokens.add(token)
    return tokens


def _focus_tokens(query: str) -> set[str]:
    focus: set[str] = set()
    for match in _FOCUS_CLAUSE.finditer(query.lower()):
        clause = re.split(r"[?.!]", match.group(1))[0]
        for piece in _SPLIT.split(clause):
            if not piece:
                continue
            token = _stem(piece)
            if len(token) > 1 and token not in _STOPWORDS:
                focus.add(token)
    return focus


def _path_rank(
    path: GraphPath,
    *,
    query_tokens: set[str],
    residual_tokens: set[str],
    focus_tokens: set[str],
    linked_ids: set[UUID],
    chunk_similarity: dict[UUID, float],
    distinct_backing_support: bool = False,
    length_penalty: float = 2.0,
    preferred_terminal_relations: frozenset[str] = frozenset(),
) -> tuple[float, int, str]:
    if not path.nodes:
        return (0.0, 0, path.path_id)
    start = path.nodes[0]
    end = path.nodes[-1]
    end_tokens = _content_tokens(end.canonical_name)
    path_tokens = _content_tokens(path.serialize())
    backing_chunk_ids = [
        edge.evidence_chunk_id for edge in path.edges if edge.evidence_chunk_id is not None
    ]
    if distinct_backing_support:
        support = sum(
            chunk_similarity.get(chunk_id, 0.0) for chunk_id in set(backing_chunk_ids)
        )
    else:
        support = max(
            (chunk_similarity.get(chunk_id, 0.0) for chunk_id in backing_chunk_ids),
            default=0.0,
        )
    terminal_bonus = (
        25.0
        if path.edges and path.edges[-1].relation_type in preferred_terminal_relations
        else 0.0
    )
    score = (
        (100.0 if start.canonical_id in linked_ids else 0.0)
        + (
            40.0
            if path.edges
            and end.canonical_id in linked_ids
            and end.canonical_id != start.canonical_id
            else 0.0
        )
        + terminal_bonus
        + 10.0 * sum(1 for node in path.nodes if node.canonical_id in linked_ids)
        + 2.0 * len(end_tokens & residual_tokens)
        + 2.0 * len(end_tokens & focus_tokens)
        + len(end_tokens & query_tokens)
        + len(path_tokens & residual_tokens)
        + len(path_tokens & focus_tokens)
        + len(path_tokens & query_tokens)
        + 2.0 * support
        - length_penalty * len(path.edges)
    )
    return (-score, -len(path.edges), path.path_id)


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
    max_paths_per_entity: int = 3,
    linked_ids: set[UUID] | None = None,
    linked_names: Sequence[str] = (),
) -> list[GraphPath]:
    """Rank graph paths by endpoint-anchored query relevance and cap the context.

    Paths starting at a linked query entity are preferred, then scored by
    linked-node coverage, endpoint and path token overlap (including tokens
    left over after removing linked entity names), parsing focus clauses, and
    vector support for the backing chunks. Selection is global rather than
    round-robin, limits how many paths may share a starting entity, and drops
    shorter chains contained in an already selected longer chain.

    When a linked entity pins an explicit ``name@version``, the traversal
    keeps complete version-resolved chains: every distinct backing chunk
    contributes support, chain length is not penalized, and a longer extension
    replaces an already selected prefix so per-entity caps cannot crowd out
    transitive advisory paths.
    """
    query_tokens = _content_tokens(query)
    linked_tokens: set[str] = set()
    for name in linked_names:
        linked_tokens.update(_content_tokens(name))
    residual_tokens = query_tokens - linked_tokens
    focus_tokens = _focus_tokens(query)
    linked = linked_ids or set()
    chunk_similarity = {chunk.chunk_id: chunk.similarity for chunk in chunks}
    versioned = any(parse_version_identity(name) is not None for name in linked_names)
    preferred_terminal_relations = (
        frozenset({"AFFECTS", "GOVERNED_BY"}) if versioned else frozenset()
    )

    usable = [path for path in paths if path.nodes]
    anchored = [path for path in usable if path.nodes[0].canonical_id in linked]
    pool = anchored or usable

    ordered = sorted(
        pool,
        key=lambda path: _path_rank(
            path,
            query_tokens=query_tokens,
            residual_tokens=residual_tokens,
            focus_tokens=focus_tokens,
            linked_ids=linked,
            chunk_similarity=chunk_similarity,
            distinct_backing_support=versioned,
            length_penalty=0.0 if versioned else 2.0,
            preferred_terminal_relations=preferred_terminal_relations,
        ),
    )
    selected: list[GraphPath] = []
    if versioned:
        for candidate in ordered:
            if any(_is_subpath(candidate, existing) for existing in selected):
                continue
            remaining = [
                existing for existing in selected if not _is_subpath(existing, candidate)
            ]
            if len(remaining) >= max_paths:
                continue
            group_id = candidate.nodes[0].canonical_id
            group_count = sum(
                1 for existing in remaining if existing.nodes[0].canonical_id == group_id
            )
            if group_count >= max_paths_per_entity:
                continue
            remaining.append(candidate)
            selected = remaining
        return selected
    per_group: dict[UUID, int] = {}
    for candidate in ordered:
        if len(selected) >= max_paths:
            break
        group_id = candidate.nodes[0].canonical_id
        if per_group.get(group_id, 0) >= max_paths_per_entity:
            continue
        if any(_is_subpath(candidate, existing) for existing in selected):
            continue
        selected.append(candidate)
        per_group[group_id] = per_group.get(group_id, 0) + 1
    return selected


def _path_evidence_metadata(path: GraphPath) -> dict[str, object]:
    edges: list[dict[str, str | None]] = []
    for index, edge in enumerate(path.edges):
        if index + 1 >= len(path.nodes):
            break
        edges.append(
            {
                "edge_id": str(edge.edge_id) if edge.edge_id is not None else None,
                "source": path.nodes[index].canonical_name,
                "relation_type": edge.relation_type,
                "target": path.nodes[index + 1].canonical_name,
                "chunk_id": (
                    str(edge.evidence_chunk_id) if edge.evidence_chunk_id is not None else None
                ),
            }
        )
    return {"path_id": path.path_id, "edges": edges}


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
