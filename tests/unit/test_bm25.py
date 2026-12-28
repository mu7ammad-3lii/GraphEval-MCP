"""Unit tests for the offline BM25 retrieval-only baseline."""

from __future__ import annotations

import json

import pytest
from evals.bm25 import (
    BM25BaselineReport,
    BM25Index,
    build_report,
    chunk_evidence_id,
    edge_evidence_id,
    evaluate_golden,
    expected_evidence,
    latest_documents,
    render_markdown,
    tokenize,
)
from evals.config import PROJECT_ROOT
from evals.models import CorpusDocument, EvidenceRef, GoldenCase, GoldenDataset

REPORT_PATH = PROJECT_ROOT / "evals" / "results" / "bm25_baseline.json"


def _doc(document_id: str, text: str, *, doc_version: int = 1) -> CorpusDocument:
    return CorpusDocument(
        document_id=document_id,
        doc_version=doc_version,
        title=document_id,
        text=text,
    )


def _chunk(
    document_id: str,
    chunk_index: int = 0,
    *,
    doc_version: int | None = None,
) -> EvidenceRef:
    return EvidenceRef(
        document_id=document_id,
        chunk_index=chunk_index,
        doc_version=doc_version,
    )


def _edge(source: str, relation: str, target: str) -> EvidenceRef:
    return EvidenceRef(source=source, relation=relation, target=target)  # type: ignore[arg-type]


def test_tokenize_is_lowercase_alphanumeric() -> None:
    assert tokenize("CVE-2022-22965 and Spring4Shell@4.3.22!") == [
        "cve",
        "2022",
        "22965",
        "and",
        "spring4shell",
        "4",
        "3",
        "22",
    ]
    assert tokenize("") == []


def test_latest_documents_keeps_highest_version_per_document() -> None:
    docs = [
        _doc("b", "old", doc_version=1),
        _doc("a", "keep", doc_version=1),
        _doc("b", "new", doc_version=2),
        _doc("a", "also keep", doc_version=1),
    ]
    # Duplicate version 1 for "a" should not happen in validated corpora; first wins.
    kept = latest_documents(docs)
    assert [(doc.document_id, doc.doc_version, doc.text) for doc in kept] == [
        ("a", 1, "keep"),
        ("b", 2, "new"),
    ]


def test_bm25_index_is_latest_version_only_and_omits_zero_scores() -> None:
    docs = [
        _doc("kev", "legacy catalog", doc_version=1),
        _doc("kev", "current catalog alpha", doc_version=2),
    ]
    index = BM25Index(docs, chunk_size_tokens=120, chunk_overlap_tokens=16)
    assert index.latest_versions == {"kev": 2}
    assert [chunk.doc_version for chunk in index.chunks] == [2]
    assert index.search("legacy") == []
    hits = index.search("alpha")
    assert len(hits) == 1
    assert hits[0].chunk.evidence_id == chunk_evidence_id("kev", 2, 0)
    assert hits[0].score > 0.0


def test_bm25_ranks_matching_chunks_and_respects_top_k() -> None:
    docs = [
        _doc("doc-a", "alpha beta"),
        _doc("doc-b", "alpha beta gamma"),
        _doc("doc-c", "unrelated words"),
    ]
    index = BM25Index(docs, chunk_size_tokens=120, chunk_overlap_tokens=16)
    hits = index.search("alpha beta", top_k=5)
    assert [hit.chunk.document_id for hit in hits] == ["doc-a", "doc-b"]
    assert hits[0].score > hits[1].score
    assert [hit.chunk.document_id for hit in index.search("alpha beta", top_k=1)] == ["doc-a"]
    with pytest.raises(ValueError, match="top_k"):
        index.search("alpha", top_k=0)


def test_bm25_index_validates_parameters() -> None:
    with pytest.raises(ValueError, match="k1"):
        BM25Index([], chunk_size_tokens=120, chunk_overlap_tokens=16, k1=0.0)
    with pytest.raises(ValueError, match="b must"):
        BM25Index([], chunk_size_tokens=120, chunk_overlap_tokens=16, b=1.5)


def test_expected_evidence_resolves_latest_and_explicit_versions() -> None:
    case = GoldenCase(
        id="case",
        category="single_hop",
        query="q",
        expected_evidence=[
            _chunk("doc"),
            _chunk("doc", doc_version=1),
            _edge("Maven:Pkg@1.0", "AFFECTS", "CVE-2026-1"),
        ],
    )
    all_ids, chunk_ids = expected_evidence(case, {"doc": 2})
    assert chunk_ids == [chunk_evidence_id("doc", 2, 0), chunk_evidence_id("doc", 1, 0)]
    assert all_ids[-1] == edge_evidence_id("Maven:Pkg@1.0", "AFFECTS", "CVE-2026-1")
    assert all_ids[-1].startswith("edge:")


def test_evaluate_golden_scores_combined_and_chunk_only_denominators() -> None:
    documents = [
        _doc("doc-a", "alpha beta"),
        _doc("doc-b", "gamma delta"),
        _doc("doc-c", "alpha gamma"),
        _doc("kev", "legacy catalog", doc_version=1),
        _doc("kev", "current catalog alpha", doc_version=2),
    ]
    golden = GoldenDataset(
        cases=[
            GoldenCase(
                id="chunk-and-edge",
                category="single_hop",
                query="alpha",
                expected_evidence=[_chunk("doc-a"), _edge("Alpha", "DEPENDS_ON", "Beta")],
                required_facts=["alpha"],
            ),
            GoldenCase(
                id="edge-only",
                category="single_hop",
                query="gamma",
                expected_evidence=[_edge("Gamma", "AFFECTS", "Alpha")],
                required_facts=["gamma"],
            ),
            GoldenCase(
                id="multi",
                category="multi_hop",
                query="alpha",
                expected_evidence=[_chunk("doc-a"), _edge("Alpha", "DEPENDS_ON", "Beta")],
                expected_paths=[["Alpha", "DEPENDS_ON", "Beta"]],
                required_facts=["beta"],
            ),
            GoldenCase(
                id="unanswerable",
                category="unanswerable",
                query="legacy",
                answerable=False,
            ),
            GoldenCase(
                id="stale-version",
                category="single_hop",
                query="current catalog",
                expected_evidence=[_chunk("kev", doc_version=1)],
                required_facts=["current"],
            ),
        ]
    )
    index, results, summary = evaluate_golden(
        documents,
        golden,
        chunk_size_tokens=120,
        chunk_overlap_tokens=16,
        top_k=1,
    )
    assert index.latest_versions == {"doc-a": 1, "doc-b": 1, "doc-c": 1, "kev": 2}
    by_id = {result.case_id: result for result in results}

    first = by_id["chunk-and-edge"]
    assert first.evidence_recall == pytest.approx(0.5)
    assert first.evidence_precision == pytest.approx(1.0)
    assert first.chunk_recall == pytest.approx(1.0)
    assert first.chunk_precision == pytest.approx(1.0)
    assert first.path_recall is None

    edge_only = by_id["edge-only"]
    assert edge_only.evidence_recall == pytest.approx(0.0)
    assert edge_only.evidence_precision == pytest.approx(0.0)
    assert edge_only.chunk_recall is None
    assert edge_only.chunk_precision is None
    assert edge_only.expected_chunk_ids == []

    multi = by_id["multi"]
    assert multi.path_recall == 0.0
    assert multi.chunk_recall == pytest.approx(1.0)

    unanswerable = by_id["unanswerable"]
    assert unanswerable.answerable is False
    assert unanswerable.retrieved_evidence_ids == []
    assert unanswerable.evidence_recall is None

    stale = by_id["stale-version"]
    assert stale.expected_chunk_ids == [chunk_evidence_id("kev", 1, 0)]
    assert stale.retrieved_evidence_ids == [chunk_evidence_id("kev", 2, 0)]
    assert stale.evidence_recall == pytest.approx(0.0)
    assert stale.chunk_recall == pytest.approx(0.0)

    assert summary.cases == 5
    assert summary.answerable_cases == 4
    assert summary.unanswerable_cases == 1
    assert summary.evaluated_cases == 4
    assert summary.multi_hop_cases == 1
    assert summary.chunk_cases == 3
    assert summary.evidence_recall == pytest.approx(0.25)
    assert summary.evidence_precision == pytest.approx(0.5)
    assert summary.chunk_recall == pytest.approx(2.0 / 3.0)
    assert summary.chunk_precision == pytest.approx(2.0 / 3.0)
    assert summary.path_recall == 0.0


def test_committed_bm25_report_matches_offline_regeneration() -> None:
    raw = REPORT_PATH.read_text(encoding="utf-8")
    committed = BM25BaselineReport.model_validate(json.loads(raw))
    refreshed = build_report()
    assert [suite.suite for suite in committed.suites] == ["acme", "vault", "supply_chain"]
    assert committed.metadata.name == "bm25"
    assert committed.metadata.top_k == 5
    assert committed.metadata.chunk_size_tokens == 120
    assert committed.metadata.chunk_overlap_tokens == 16
    assert committed.metadata.latest_doc_version_only is True
    assert committed.metadata.synthesis is False
    for old, new in zip(committed.suites, refreshed.suites, strict=True):
        assert old.suite == new.suite
        assert old.corpus_hash == new.corpus_hash
        assert old.documents_indexed == new.documents_indexed
        assert old.chunks_indexed == new.chunks_indexed
        for field in (
            "evidence_recall",
            "evidence_precision",
            "chunk_recall",
            "chunk_precision",
            "path_recall",
        ):
            assert getattr(old.summary, field) == pytest.approx(getattr(new.summary, field))
        assert old.summary.path_recall == 0.0
        assert old.summary == new.summary
    markdown = render_markdown(committed)
    assert "| Acme Cloud |" in markdown
    assert "| Vault Challenge |" in markdown
    assert "| Supply-chain |" in markdown
    assert "0.000 |" in markdown


def test_readme_and_docs_document_bm25_and_ingestion_boundary() -> None:
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    assert "### External baseline: offline BM25 (retrieval-only, $0)" in readme
    assert "| Acme Cloud | 24 | 0.441 / 0.313 | 0.917 / 0.313 | 0.000 |" in readme
    assert "**Ingestion boundary:**" in readme
    assert "### What these results do and do not show" in readme
    assert "**The runtime is still Hybrid GraphRAG.**" in readme
    assert "never used by the agent, API, MCP server, or ingestion pipeline" in readme
    assert "**No universal GraphRAG claim:**" in readme
    assert "(#what-these-results-do-and-do-not-show)" in readme
    evaluation = (PROJECT_ROOT / "docs" / "evaluation.md").read_text(encoding="utf-8")
    assert "## External baseline: offline BM25 (retrieval-only)" in evaluation
    assert "## Ingestion boundary: closed ontology and extraction" in evaluation
    assert "MultiHop-RAG" in evaluation
    assert "make baseline-bm25" in evaluation
    assert "make judge-calibration-dry" in evaluation
