"""Validate the curated demo config, trace builder, and committed site traces."""

from __future__ import annotations

import json
import re

from evals.config import PROJECT_ROOT, suite_paths
from evals.corpus import load_golden
from evals.models import CaseResult, GoldenCase
from evals.trace import (
    DemoConfig,
    DemoTraceFile,
    build_demo_trace,
    excerpt,
    trace_key,
)
from src.agent.graph import AgentResponse
from src.agent.llm import Claim

CONFIG_PATH = PROJECT_ROOT / "evals" / "demo_cases.json"
TRACES_PATH = PROJECT_ROOT / "docs" / "assets" / "demo-traces.json"
INDEX_PATH = PROJECT_ROOT / "docs" / "index.html"
DEMO_JS_PATH = PROJECT_ROOT / "docs" / "assets" / "demo.js"
_SECRET_PATTERNS = (
    re.compile(r"nvapi-[A-Za-z0-9_-]{8,}"),
    re.compile(r"gsk_[A-Za-z0-9]{8,}"),
    re.compile(r"AIza[0-9A-Za-z_-]{20,}"),
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
)


def _load_config() -> DemoConfig:
    return DemoConfig.model_validate(json.loads(CONFIG_PATH.read_text(encoding="utf-8")))


def test_demo_config_picks_exist_and_pair_modes() -> None:
    config = _load_config()
    suites = {pick.suite for pick in config.picks}
    assert {"supply_chain", "vault", "acme"} <= suites

    golden_cases: dict[str, set[str]] = {}
    for pick in config.picks:
        if pick.suite not in golden_cases:
            golden = load_golden(suite_paths(pick.suite).golden_path)
            golden_cases[pick.suite] = {case.id for case in golden.cases}
        assert pick.case_id in golden_cases[pick.suite]
        assert pick.modes
        assert len(set(pick.modes)) == len(pick.modes)
        # The default pick set should pair both modes for side-by-side comparisons.
        assert pick.modes == ["HYBRID_GRAPH", "VECTOR_ONLY"]

    picked = {(pick.suite, pick.case_id) for pick in config.picks}
    assert {
        ("supply_chain", "bridge-cloudfoundry-spring4shell"),
        ("supply_chain", "multi-spring4shell-kev"),
        ("supply_chain", "version-trap-next-16.3.0"),
        ("vault", "bridge-pod-to-auth-role"),
        ("acme", "multi-gateway-ledger-retention"),
    } <= picked


def test_committed_demo_traces_are_valid_compact_and_safe() -> None:
    assert TRACES_PATH.exists(), "run `uv run python -m scripts.export_demo_traces`"
    raw = TRACES_PATH.read_text(encoding="utf-8")
    assert TRACES_PATH.stat().st_size < 150_000
    for pattern in _SECRET_PATTERNS:
        assert pattern.search(raw) is None
    assert "BEGIN PRIVATE KEY" not in raw
    assert "free-tier" not in raw  # traces never mention provider credentials

    traces = DemoTraceFile.model_validate(json.loads(raw))
    config = _load_config()
    assert traces.schema_version == 1
    assert traces.generated_at
    assert traces.embedding_model == "openai/text-embedding-3-small"

    expected_keys = {trace_key(pick.suite, pick.case_id) for pick in config.picks}
    assert expected_keys <= set(traces.cases)
    for pick in config.picks:
        entries = traces.cases[trace_key(pick.suite, pick.case_id)]
        assert [entry.mode for entry in entries] == pick.modes

    modes_by_case: dict[str, set[str]] = {}
    for key, entries in traces.cases.items():
        assert entries, f"{key} has no traces"
        for trace in entries:
            assert trace.suite in {"supply_chain", "vault", "acme"}
            assert trace.case_id
            assert trace.query
            assert trace.model
            assert trace.provider
            assert trace.recorded_at
            assert trace.source in {"live_cache", "recorded_fixtures"}
            assert trace.metrics
            assert "evidence_recall" in trace.metrics
            assert "required_fact_coverage" in trace.metrics
            assert "citation_precision" in trace.metrics
            assert "latency_ms" in trace.metrics
            for evidence in trace.evidence:
                assert evidence.kind in {"chunk", "edge", "path"}
                assert len(evidence.text) <= 400
                assert evidence.evidence_id
                assert evidence.label
            for path in trace.paths:
                assert path.nodes
                assert path.edges
            modes_by_case.setdefault(key, set()).add(trace.mode)

    for required in (
        ("supply_chain", "bridge-cloudfoundry-spring4shell"),
        ("vault", "bridge-pod-to-auth-role"),
        ("acme", "multi-gateway-ledger-retention"),
    ):
        assert modes_by_case[trace_key(*required)] == {"HYBRID_GRAPH", "VECTOR_ONLY"}

    bridge_traces = traces.cases[trace_key("supply_chain", "bridge-cloudfoundry-spring4shell")]
    hybrid = next(trace for trace in bridge_traces if trace.mode == "HYBRID_GRAPH")
    assert hybrid.paths
    assert hybrid.claims
    assert any(evidence.expected for evidence in hybrid.evidence)


def test_site_demo_section_and_no_js_fallback_match_default_trace() -> None:
    from scripts.export_demo_traces import FALLBACK_END, FALLBACK_START, render_fallback_html

    html_text = INDEX_PATH.read_text(encoding="utf-8")
    traces = DemoTraceFile.model_validate(json.loads(TRACES_PATH.read_text(encoding="utf-8")))
    expected = render_fallback_html(traces, _load_config())
    start = html_text.index(FALLBACK_START)
    end = html_text.index(FALLBACK_END) + len(FALLBACK_END)
    assert html_text[start:end] == expected
    assert html_text.index('id="demo"') < html_text.index('id="benchmarks"')
    assert '<script src="assets/demo.js" defer></script>' in html_text
    assert "assets/demo-traces.json" in html_text
    assert DEMO_JS_PATH.exists()
    assert 'data-keywords="demo trace walkthrough' in html_text

    # No-JS fallback shows the default case (first pick, first mode) and its query.
    default_trace = traces.cases[
        trace_key(_load_config().picks[0].suite, _load_config().picks[0].case_id)
    ][0]
    assert default_trace.mode == "HYBRID_GRAPH"
    assert "Watch it think." in html_text


def test_build_demo_trace_maps_evidence_paths_claims_and_metrics() -> None:
    chunk_id = "11111111-1111-1111-1111-111111111111"
    path_chunk_id = "22222222-2222-2222-2222-222222222222"
    edge_id = "33333333-3333-3333-3333-333333333333"
    case = GoldenCase.model_validate(
        {
            "id": "demo-case",
            "category": "multi_hop",
            "query": "How does A reach C?",
            "required_facts": ["A depends on B"],
            "expected_evidence": [
                {"document_id": "doc-1", "chunk_index": 3},
                {"source": "A", "relation": "DEPENDS_ON", "target": "B"},
            ],
            "expected_paths": [["A", "DEPENDS_ON", "B", "DEPENDS_ON", "C"]],
        }
    )
    response = AgentResponse(
        answer="A depends on B and C.",
        claims=[Claim(text="A depends on B and C.", citation_ids=[f"chunk:{chunk_id}"])],
        citations=[
            {
                "citation_id": f"chunk:{chunk_id}",
                "source_type": "chunk",
                "text": "A depends on B.",
            }
        ],
        evidence=[
            {
                "evidence_id": f"chunk:{chunk_id}",
                "source_type": "chunk",
                "text": "A depends on B. " * 60,
                "score": 0.91,
                "chunk_ids": [chunk_id],
                "edge_ids": [],
                "metadata": {
                    "document_id": "doc-1",
                    "doc_version": 2,
                    "chunk_index": 3,
                },
            },
            {
                "evidence_id": "path:" + "a" * 24,
                "source_type": "edge",
                "text": "A --DEPENDS_ON--> B --DEPENDS_ON--> C",
                "score": 0.42,
                "chunk_ids": [path_chunk_id],
                "edge_ids": [edge_id],
                "metadata": {
                    "path_id": "a" * 24,
                    "edges": [
                        {
                            "edge_id": edge_id,
                            "source": "A",
                            "relation_type": "DEPENDS_ON",
                            "target": "B",
                            "chunk_id": path_chunk_id,
                        },
                        {
                            "edge_id": "44444444-4444-4444-4444-444444444444",
                            "source": "B",
                            "relation_type": "DEPENDS_ON",
                            "target": "C",
                            "chunk_id": None,
                        },
                    ],
                },
            },
        ],
        linked_entities=[],
        decision={},
    )
    result = CaseResult(
        case_id="demo-case",
        category="multi_hop",
        mode="HYBRID_GRAPH",
        query=case.query,
        answer=response.answer,
        expected_evidence_ids=[f"chunk:{chunk_id}", f"edge:{edge_id}"],
        retrieved_evidence_ids=[f"chunk:{chunk_id}", f"edge:{edge_id}"],
        cited_evidence_ids=[f"chunk:{chunk_id}"],
        evidence_recall=1.0,
        evidence_precision=1.0,
        citation_precision=1.0,
        citation_recall=0.5,
        required_fact_coverage=1.0,
        correctness=True,
        latency_ms=123.4,
        prompt_tokens=100,
        completion_tokens=20,
    )

    trace = build_demo_trace(
        suite="supply_chain",
        case=case,
        mode="HYBRID_GRAPH",
        response=response,
        result=result,
        provider="gemini",
        model="gemini-test",
        source="live_cache",
        recorded_at="2026-12-28T00:00:00+00:00",
        titles={("doc-1", 2): "Ledger Runbook"},
        title="Demo title",
    )

    assert trace.title == "Demo title"
    assert trace.suite == "supply_chain"
    assert len(trace.evidence) == 2
    chunk_evidence, path_evidence = trace.evidence
    assert chunk_evidence.kind == "chunk"
    assert chunk_evidence.label == "Ledger Runbook v2 \u203a chunk 3"
    assert chunk_evidence.expected is True
    assert chunk_evidence.cited is True
    assert len(chunk_evidence.text) <= 400
    assert chunk_evidence.extra["chunk_ids"] == [f"chunk:{chunk_id}"]
    assert path_evidence.kind == "path"
    assert path_evidence.expected is True
    assert path_evidence.cited is False
    assert trace.paths[0].nodes == ["A", "B", "C"]
    assert trace.paths[0].edges == [
        "A --DEPENDS_ON--> B",
        "B --DEPENDS_ON--> C",
    ]
    assert trace.claims[0].citations == [f"chunk:{chunk_id}"]
    assert trace.metrics["citation_recall"] == 0.5
    assert trace.metrics["required_fact_coverage"] == 1.0
    assert trace.expected_facts == ["A depends on B"]
    assert trace.source == "live_cache"


def test_excerpt_collapses_whitespace_and_truncates() -> None:
    assert excerpt("  a   b\nc  ") == "a b c"
    clipped = excerpt("x" * 500, 40)
    assert len(clipped) == 40
    assert clipped.endswith("…")
