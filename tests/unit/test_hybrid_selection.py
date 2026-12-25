"""Unit tests for graph path ranking, deduplication, and caps."""

from __future__ import annotations

from uuid import NAMESPACE_URL, uuid4, uuid5

from src.retrieval.hybrid import _select_paths
from src.retrieval.models import ChunkHit, GraphEdge, GraphNode, GraphPath


def _node(name: str) -> GraphNode:
    return GraphNode(
        canonical_id=uuid5(NAMESPACE_URL, f"test-entity:{name}"),
        entity_type="Component",
        canonical_name=name,
    )


def _path(
    names: list[str],
    relations: list[str],
    *,
    chunk_id=None,
    weight: float = 1.0,
) -> GraphPath:
    nodes = tuple(_node(name) for name in names)
    edges = tuple(
        GraphEdge(
            source_id=nodes[index].canonical_id,
            target_id=nodes[index + 1].canonical_id,
            relation_type=relation,
            weight=weight,
            evidence_chunk_id=chunk_id if index == 0 else None,
            edge_id=uuid4(),
        )
        for index, relation in enumerate(relations)
    )
    return GraphPath(nodes=nodes, edges=edges)


def _chunk(chunk_id, similarity: float) -> ChunkHit:
    return ChunkHit(
        chunk_id=chunk_id,
        document_id="doc",
        doc_version=1,
        chunk_index=0,
        content="text",
        similarity=similarity,
    )


def test_select_paths_dedupes_subpaths_against_selected_longer_chains() -> None:
    alpha, beta, gamma = _node("Alpha"), _node("Beta"), _node("Gamma")
    first_edge = GraphEdge(
        source_id=alpha.canonical_id,
        target_id=beta.canonical_id,
        relation_type="USES",
        edge_id=uuid4(),
    )
    second_edge = GraphEdge(
        source_id=beta.canonical_id,
        target_id=gamma.canonical_id,
        relation_type="DEPENDS_ON",
        edge_id=uuid4(),
    )
    first = GraphPath(nodes=(alpha, beta, gamma), edges=(first_edge, second_edge))
    subpath = GraphPath(nodes=(alpha, beta), edges=(first_edge,))

    selected = _select_paths([subpath, first], query="gamma", chunks=[], max_paths=10)

    assert selected == [first]


def test_select_paths_caps_paths_per_starting_entity_and_total() -> None:
    alpha_one = _path(["Alpha", "Policy"], ["GOVERNED_BY"])
    alpha_two = _path(["Alpha", "Token"], ["DEPENDS_ON"])
    alpha_three = _path(["Alpha", "Lease"], ["AFFECTS"])
    beta_one = _path(["Beta", "Policy"], ["GOVERNED_BY"])

    selected = _select_paths(
        [beta_one, alpha_one, alpha_two, alpha_three],
        query="alpha",
        chunks=[],
        max_paths=3,
        max_paths_per_entity=2,
    )

    assert len(selected) == 3
    starts = [path.nodes[0].canonical_name for path in selected]
    assert starts.count("Alpha") == 2
    assert starts.count("Beta") == 1


def test_select_paths_prefers_paths_anchored_at_linked_start_entities() -> None:
    anchored = _path(["Alpha", "Gamma"], ["DEPENDS_ON"])
    lexical_match = _path(["Gamma", "Beta"], ["DEPENDS_ON"])

    selected = _select_paths(
        [lexical_match, anchored],
        query="beta",
        chunks=[],
        max_paths=1,
        linked_ids={anchored.nodes[0].canonical_id},
        linked_names=["Alpha"],
    )

    assert selected == [anchored]


def test_select_paths_prefers_query_overlap_and_chunk_support() -> None:
    chunk_id = uuid4()
    unrelated = _path(["Omega", "Ledger"], ["CONTAINS"], chunk_id=None)
    query_match = _path(["Alpha", "Payroll Database"], ["GENERATES"], chunk_id=chunk_id)
    weak_support = _path(["Alpha", "Lease"], ["AFFECTS"], chunk_id=uuid4())

    selected = _select_paths(
        [unrelated, weak_support, query_match],
        query="how does Payroll Database stay valid?",
        chunks=[_chunk(chunk_id, 0.9), _chunk(weak_support.edges[0].evidence_chunk_id, 0.1)],
        max_paths=1,
    )

    assert selected == [query_match]
