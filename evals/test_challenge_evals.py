"""Deterministic challenge gate for the real-documentation Vault suite."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator, Sequence

import pytest
from src.agent.graph import HybridAgent
from src.agent.llm import SynthesisProvider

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

pytestmark = [pytest.mark.integration, pytest.mark.challenge_eval]

_VAULT = suite_paths("vault")


@pytest.fixture(scope="module")
def stack() -> Iterator[EvalStack]:
    current = build_stack(
        settings=eval_settings(),
        embedder=CachedEmbeddingProvider(_VAULT.embedding_cache_path),
    )
    reset_storage(current)
    ingest_corpus(current, load_corpus(_VAULT.corpus_path))
    try:
        yield current
    finally:
        reset_storage(current)
        current.close()


@pytest.fixture(scope="module")
def golden() -> Sequence[GoldenCase]:
    dataset = load_golden(_VAULT.golden_path)
    validate_references(dataset, _VAULT.corpus_path)
    return dataset.cases


@pytest.fixture(scope="module")
def expectations(stack: EvalStack, golden: Sequence[GoldenCase]) -> dict[str, Expectations]:
    return build_expectations(stack, golden)


@pytest.fixture(scope="module")
def replay() -> ReplaySynthesis:
    return ReplaySynthesis(_VAULT.synthesis_recordings_path)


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

    assert hybrid.cases == 13
    assert hybrid.evidence_recall >= 0.9
    assert hybrid.path_recall >= 0.9
    assert hybrid.evidence_precision >= 0.5
    assert hybrid.citation_precision >= 0.7
    assert hybrid.refusal_accuracy == pytest.approx(1.0)
    assert hybrid.false_refusal_rate == pytest.approx(0.0)
    assert hybrid.unsupported_citations == 0


def test_vector_only_has_no_multi_hop_paths(
    replay_results: dict[str, list[CaseResult]],
) -> None:
    vector = summarize(replay_results["VECTOR_ONLY"], mode="VECTOR_ONLY")

    assert vector.path_recall == pytest.approx(0.0)
    assert vector.unsupported_citations == 0


def test_bridge_answers_improve_with_graph_context(
    replay_results: dict[str, list[CaseResult]],
) -> None:
    def bridge_coverage(mode: str) -> float:
        bridge = [
            result
            for result in replay_results[mode]
            if result.case_id.startswith("bridge-") and result.category == "multi_hop"
        ]
        assert len(bridge) == 5
        return sum(result.required_fact_coverage for result in bridge) / len(bridge)

    hybrid = bridge_coverage("HYBRID_GRAPH")
    vector = bridge_coverage("VECTOR_ONLY")

    assert hybrid >= 0.8
    assert hybrid - vector >= 0.2


def test_unanswerable_queries_are_semantically_distant(
    stack: EvalStack,
    replay_results: dict[str, list[CaseResult]],
) -> None:
    unanswerable = [
        result
        for results in replay_results.values()
        for result in results
        if result.category == "unanswerable"
    ]

    assert len(unanswerable) == 4
    assert all(
        result.max_vector_similarity < stack.settings.retrieval_min_similarity
        for result in unanswerable
    )
    assert all(result.refused for result in unanswerable)


def test_governance_cases_match_policy(golden: Sequence[GoldenCase], stack: EvalStack) -> None:
    governance_cases = [case for case in golden if case.category == "governance"]
    assert len(governance_cases) == 2
    for case in governance_cases:
        governance, retrieval_mode = evaluate_governance(stack.settings, case)
        assert governance == case.expected_governance
        if case.expected_retrieval_mode is not None:
            assert retrieval_mode == case.expected_retrieval_mode


def test_challenge_report_round_trip(
    stack: EvalStack,
    replay_results: dict[str, list[CaseResult]],
) -> None:
    hybrid = summarize(replay_results["HYBRID_GRAPH"], mode="HYBRID_GRAPH")
    vector = summarize(replay_results["VECTOR_ONLY"], mode="VECTOR_ONLY")

    report = write_report(
        path=_VAULT.results_path,
        results=[*replay_results["HYBRID_GRAPH"], *replay_results["VECTOR_ONLY"]],
        modes=[hybrid, vector],
        settings=stack.settings,
        corpus_hash=corpus_hash(_VAULT.corpus_path),
        metadata={"gate": "challenge_offline", "suite": "vault"},
    )

    loaded = EvalReport.model_validate(json.loads(_VAULT.results_path.read_text(encoding="utf-8")))
    assert loaded == report
    assert loaded.metadata["suite"] == "vault"
    assert {mode.mode for mode in loaded.modes} == {"HYBRID_GRAPH", "VECTOR_ONLY"}
    assert len(loaded.cases) == 26
