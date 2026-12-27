"""Deterministic supply-chain evaluation gate with version and KEV checks."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator, Sequence
from typing import Any

import pytest
from src.agent.graph import HybridAgent
from src.agent.llm import SynthesisProvider
from src.retrieval.vector_store import PostgresVectorStore

from evals.config import EVAL_TENANT, eval_settings, suite_paths
from evals.corpus import corpus_hash, load_corpus, load_golden, validate_references
from evals.embeddings import CachedEmbeddingProvider
from evals.harness import (
    EvalStack,
    Expectations,
    build_expectations,
    build_stack,
    evaluate_case,
    evaluate_governance,
    ingest_corpus,
    make_agent,
    make_vector_agent,
    reset_storage,
    summarize,
    write_report,
)
from evals.models import CaseResult, EvalReport, GoldenCase
from evals.synthesis import ReplaySynthesis

pytestmark = [pytest.mark.integration, pytest.mark.supply_chain_eval]

_SUPPLY = suite_paths("supply_chain")
_KEV_DOCUMENT_ID = "kev-catalog-snapshots"
_KEV_CASES = {
    "kev-due-date-proxylogon",
    "kev-removed-cve-31460",
    "kev-ransomware-log4j",
    "kev-added-panos",
}
_VERSION_TRAP_CASES = {
    "version-trap-next-16.3.0",
    "version-trap-transformers-5.14.0",
    "version-trap-spring-beans-6.1.20",
    "version-trap-sharp-0.35.2",
}


@pytest.fixture(scope="module")
def stack() -> Iterator[EvalStack]:
    current = build_stack(
        settings=eval_settings(),
        embedder=CachedEmbeddingProvider(_SUPPLY.embedding_cache_path),
    )
    reset_storage(current)
    ingest_corpus(current, load_corpus(_SUPPLY.corpus_path))
    try:
        yield current
    finally:
        reset_storage(current)
        current.close()


@pytest.fixture(scope="module")
def golden() -> Sequence[GoldenCase]:
    dataset = load_golden(_SUPPLY.golden_path)
    validate_references(dataset, _SUPPLY.corpus_path)
    return dataset.cases


@pytest.fixture(scope="module")
def expectations(stack: EvalStack, golden: Sequence[GoldenCase]) -> dict[str, Expectations]:
    return build_expectations(stack, golden)


@pytest.fixture(scope="module")
def replay() -> ReplaySynthesis:
    return ReplaySynthesis(_SUPPLY.synthesis_recordings_path)


def run_mode(
    *,
    stack: EvalStack,
    cases: Sequence[GoldenCase],
    expectations: dict[str, Expectations],
    synthesis: SynthesisProvider,
    mode: str,
) -> list[CaseResult]:
    agent: HybridAgent = (
        make_vector_agent(stack, synthesis)
        if mode == "VECTOR_ONLY"
        else make_agent(stack, synthesis, mode=mode)
    )
    selected = [case for case in cases if case.category != "governance"]
    return [
        asyncio.run(
            evaluate_case(
                agent=agent,
                case=case,
                expectations=expectations[case.id],
                mode=mode,
                tenant=EVAL_TENANT,
            )
        )
        for case in selected
    ]


@pytest.fixture(scope="module")
def replay_results(
    stack: EvalStack,
    golden: Sequence[GoldenCase],
    expectations: dict[str, Expectations],
    replay: ReplaySynthesis,
) -> dict[str, list[CaseResult]]:
    return {
        mode: run_mode(
            stack=stack,
            cases=golden,
            expectations=expectations,
            synthesis=replay,
            mode=mode,
        )
        for mode in ("HYBRID_GRAPH", "VECTOR_ONLY")
    }


def test_hybrid_graph_retrieval_and_refusal_gate(
    replay_results: dict[str, list[CaseResult]],
) -> None:
    hybrid = summarize(replay_results["HYBRID_GRAPH"], mode="HYBRID_GRAPH")

    assert hybrid.cases == 24
    assert hybrid.evidence_recall >= 0.9
    assert hybrid.path_recall >= 0.9
    assert hybrid.citation_precision >= 0.7
    assert hybrid.required_fact_coverage >= 0.9
    assert hybrid.refusal_accuracy == pytest.approx(1.0)
    assert hybrid.false_refusal_rate == pytest.approx(0.0)
    assert hybrid.unsupported_citations == 0
    assert hybrid.stale_answer_rate == pytest.approx(0.0)
    assert hybrid.forbidden_fact_hits == 0


def test_vector_only_keeps_latest_kev_and_zero_unsupported(
    replay_results: dict[str, list[CaseResult]],
) -> None:
    vector = summarize(replay_results["VECTOR_ONLY"], mode="VECTOR_ONLY")

    assert vector.cases == 24
    assert vector.unsupported_citations == 0
    assert vector.stale_answer_rate == pytest.approx(0.0)
    assert vector.forbidden_fact_hits == 0


def test_bridge_fact_coverage_gain_over_vector_only(
    replay_results: dict[str, list[CaseResult]],
) -> None:
    def bridge_coverage(mode: str) -> float:
        bridge = [
            result
            for result in replay_results[mode]
            if result.case_id.startswith("bridge-") and result.category == "multi_hop"
        ]
        assert len(bridge) == 3
        return sum(result.required_fact_coverage for result in bridge) / len(bridge)

    hybrid = bridge_coverage("HYBRID_GRAPH")
    vector = bridge_coverage("VECTOR_ONLY")

    assert hybrid >= 0.8
    assert hybrid - vector >= 0.2
    for result in replay_results["HYBRID_GRAPH"]:
        if result.case_id.startswith("bridge-"):
            assert result.path_recall == pytest.approx(1.0)


def test_version_traps_are_refused(
    replay_results: dict[str, list[CaseResult]],
) -> None:
    for mode in ("HYBRID_GRAPH", "VECTOR_ONLY"):
        traps = [
            result
            for result in replay_results[mode]
            if result.case_id in _VERSION_TRAP_CASES
        ]
        assert {result.case_id for result in traps} == _VERSION_TRAP_CASES
        assert all(result.refused for result in traps)
        assert all(result.category == "unanswerable" for result in traps)
        assert all(not result.false_refusal for result in traps)
        assert all(result.unsupported_citations == 0 for result in traps)


def test_kev_supersession_produces_current_answers_only(
    replay_results: dict[str, list[CaseResult]],
) -> None:
    for mode in ("HYBRID_GRAPH", "VECTOR_ONLY"):
        kev_results = [
            result for result in replay_results[mode] if result.case_id in _KEV_CASES
        ]
        assert {result.case_id for result in kev_results} == _KEV_CASES
        assert all(not result.stale_answer for result in kev_results)
        assert all(not result.forbidden_fact_hits for result in kev_results)
        assert all(result.required_fact_coverage == pytest.approx(1.0) for result in kev_results)


def test_latest_only_kev_chunks_are_served(
    stack: EvalStack,
    golden: Sequence[GoldenCase],
) -> None:
    removed_case = next(case for case in golden if case.id == "kev-removed-cve-31460")
    embedding = stack.embedder.embed([removed_case.query])[0]
    hits = PostgresVectorStore(stack.pool).search(EVAL_TENANT, embedding, top_k=200)
    kev_hits = [hit for hit in hits if hit.document_id == _KEV_DOCUMENT_ID]

    assert kev_hits
    assert all(hit.doc_version == 2 for hit in kev_hits)
    assert all("2022-06-22" not in hit.content for hit in kev_hits)
    assert any("removed from the CISA KEV catalog" in hit.content for hit in kev_hits)

    with stack.pool.connection() as conn:
        row: Any = conn.execute(
            "SELECT max(doc_version) AS latest FROM documents "
            "WHERE tenant_id = %s AND document_id = %s",
            (EVAL_TENANT, _KEV_DOCUMENT_ID),
        ).fetchone()
    assert row is not None
    assert row["latest"] == 2


def test_exact_versioned_entities_are_not_merged(
    stack: EvalStack,
) -> None:
    with stack.pool.connection() as conn:
        rows: Any = conn.execute(
            "SELECT canonical_name FROM canonical_entities WHERE tenant_id = %s",
            (EVAL_TENANT,),
        ).fetchall()
    names = {row["canonical_name"] for row in rows}
    assert {
        "npm:next@16.3.1",
        "npm:sharp@0.35.3",
        "npm:semver@7.8.5",
        "Maven:org.springframework:spring-beans@4.3.22.RELEASE",
        "Maven:org.springframework:spring-beans@6.1.21",
        "PyPI:transformers@5.15.0",
        "PyPI:mlflow@3.15.1",
        "PyPI:mlflow-skinny@3.15.1",
    } <= names
    assert "npm:sharp@0.35.2" not in names
    assert "Maven:org.springframework:spring-beans@6.1.20" not in names
    assert "PyPI:transformers@5.14.0" not in names


def test_governance_cases_match_policy(golden: Sequence[GoldenCase], stack: EvalStack) -> None:
    governance_cases = [case for case in golden if case.category == "governance"]
    assert len(governance_cases) == 2
    for case in governance_cases:
        governance, retrieval_mode = evaluate_governance(stack.settings, case)
        assert governance == case.expected_governance
        if case.expected_retrieval_mode is not None:
            assert retrieval_mode == case.expected_retrieval_mode


def test_supply_chain_report_round_trip(
    stack: EvalStack,
    replay_results: dict[str, list[CaseResult]],
) -> None:
    hybrid = summarize(replay_results["HYBRID_GRAPH"], mode="HYBRID_GRAPH")
    vector = summarize(replay_results["VECTOR_ONLY"], mode="VECTOR_ONLY")

    report = write_report(
        path=_SUPPLY.results_path,
        results=[*replay_results["HYBRID_GRAPH"], *replay_results["VECTOR_ONLY"]],
        modes=[hybrid, vector],
        settings=stack.settings,
        corpus_hash=corpus_hash(_SUPPLY.corpus_path),
        metadata={"gate": "supply_chain_offline", "suite": "supply_chain"},
    )

    loaded = EvalReport.model_validate(json.loads(_SUPPLY.results_path.read_text(encoding="utf-8")))
    assert loaded == report
    assert loaded.metadata["suite"] == "supply_chain"
    assert {mode.mode for mode in loaded.modes} == {"HYBRID_GRAPH", "VECTOR_ONLY"}
    assert len(loaded.cases) == 48
