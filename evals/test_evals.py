"""Deterministic offline evaluation gate for the Acme Cloud corpus."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator, Sequence

import pytest
from src.agent.graph import HybridAgent
from src.agent.llm import SynthesisProvider

from evals.config import EVAL_TENANT, suite_paths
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

pytestmark = [pytest.mark.integration, pytest.mark.eval]

_ACME = suite_paths("acme")


@pytest.fixture(scope="module")
def stack() -> Iterator[EvalStack]:
    current = build_stack(embedder=CachedEmbeddingProvider(_ACME.embedding_cache_path))
    reset_storage(current)
    ingest_corpus(current, load_corpus(_ACME.corpus_path))
    try:
        yield current
    finally:
        reset_storage(current)
        current.close()


@pytest.fixture(scope="module")
def golden() -> Sequence[GoldenCase]:
    dataset = load_golden(_ACME.golden_path)
    validate_references(dataset, _ACME.corpus_path)
    return dataset.cases


@pytest.fixture(scope="module")
def expectations(stack: EvalStack, golden: Sequence[GoldenCase]) -> dict[str, Expectations]:
    return build_expectations(stack, golden)


@pytest.fixture(scope="module")
def replay() -> ReplaySynthesis:
    return ReplaySynthesis(_ACME.synthesis_recordings_path)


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


def test_hybrid_retrieval_and_refusal_gate_are_complete(
    replay_results: dict[str, list[CaseResult]],
) -> None:
    summary = summarize(replay_results["HYBRID_GRAPH"], mode="HYBRID_GRAPH")

    assert summary.cases == 28
    assert summary.evidence_recall == pytest.approx(1.0)
    assert summary.path_recall == pytest.approx(1.0)
    assert summary.entity_coverage == pytest.approx(1.0)
    assert summary.refusal_accuracy == pytest.approx(1.0)
    assert summary.false_refusal_rate == pytest.approx(0.0)
    assert summary.unsupported_citations == 0


def test_hybrid_graph_beats_vector_only_on_multi_hop(
    replay_results: dict[str, list[CaseResult]],
) -> None:
    hybrid = summarize(replay_results["HYBRID_GRAPH"], mode="HYBRID_GRAPH")
    vector = summarize(replay_results["VECTOR_ONLY"], mode="VECTOR_ONLY")

    assert hybrid.evidence_recall > vector.evidence_recall
    assert hybrid.path_recall > vector.path_recall
    assert vector.path_recall == pytest.approx(0.0)
    assert vector.evidence_recall < 1.0


def test_recorded_synthesis_produces_supported_citations(
    replay_results: dict[str, list[CaseResult]],
) -> None:
    results = replay_results["HYBRID_GRAPH"]
    answerable = [result for result in results if result.category != "unanswerable"]

    assert all(result.unsupported_citations == 0 for result in results)
    assert all(result.cited_evidence_ids for result in answerable)
    assert all(result.citation_recall > 0 for result in answerable)
    assert min(result.required_fact_coverage for result in answerable) >= 0.75


def test_replay_is_deterministic(
    stack: EvalStack,
    golden: Sequence[GoldenCase],
    expectations: dict[str, Expectations],
    replay: ReplaySynthesis,
    replay_results: dict[str, list[CaseResult]],
) -> None:
    repeated = run_mode(
        stack=stack,
        cases=golden,
        expectations=expectations,
        synthesis=replay,
        mode="HYBRID_GRAPH",
    )

    assert [result.signature for result in repeated] == [
        result.signature for result in replay_results["HYBRID_GRAPH"]
    ]


def test_governance_cases_match_policy(golden: Sequence[GoldenCase], stack: EvalStack) -> None:
    for case in golden:
        if case.category != "governance":
            continue
        governance, retrieval_mode = evaluate_governance(stack.settings, case)
        assert governance == case.expected_governance
        assert retrieval_mode == case.expected_retrieval_mode


def test_report_round_trip(
    stack: EvalStack,
    replay_results: dict[str, list[CaseResult]],
) -> None:
    hybrid = summarize(replay_results["HYBRID_GRAPH"], mode="HYBRID_GRAPH")
    vector = summarize(replay_results["VECTOR_ONLY"], mode="VECTOR_ONLY")

    report = write_report(
        path=_ACME.results_path,
        results=[*replay_results["HYBRID_GRAPH"], *replay_results["VECTOR_ONLY"]],
        modes=[hybrid, vector],
        settings=stack.settings,
        corpus_hash=corpus_hash(_ACME.corpus_path),
        metadata={"gate": "offline"},
    )

    loaded = EvalReport.model_validate(json.loads(_ACME.results_path.read_text(encoding="utf-8")))
    assert loaded == report
    assert loaded.metadata["gate"] == "offline"
    assert {mode.mode for mode in loaded.modes} == {"HYBRID_GRAPH", "VECTOR_ONLY"}
    assert len(loaded.cases) == 56
