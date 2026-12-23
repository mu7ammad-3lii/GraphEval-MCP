"""Live OpenRouter benchmark; excluded from the deterministic CI gate."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator, Sequence

import pytest
from src.agent.llm import LangChainSynthesis
from src.providers.base import EmbeddingProvider
from src.providers.factory import build_embedding_provider

from evals.config import EVAL_TENANT, live_settings, suite_paths
from evals.corpus import corpus_hash, load_corpus, load_golden, validate_references
from evals.harness import (
    EvalStack,
    Expectations,
    build_expectations,
    build_stack,
    evaluate_case,
    ingest_corpus,
    make_agent,
    make_vector_agent,
    reset_storage,
    summarize,
    write_report,
)
from evals.models import CaseResult, GoldenCase

pytestmark = [pytest.mark.integration, pytest.mark.benchmark]


@pytest.fixture(scope="module")
def live_stack() -> Iterator[EvalStack]:
    settings = live_settings()
    embedder: EmbeddingProvider = build_embedding_provider(settings)
    paths = suite_paths()
    stack = build_stack(settings=settings, embedder=embedder)
    reset_storage(stack)
    ingest_corpus(stack, load_corpus(paths.corpus_path))
    try:
        yield stack
    finally:
        reset_storage(stack)
        stack.close()


def run_live_mode(
    *,
    stack: EvalStack,
    cases: Sequence[GoldenCase],
    expectations: dict[str, Expectations],
    synthesis: LangChainSynthesis,
    mode: str,
) -> list[CaseResult]:
    agent = (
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


def test_live_openrouter_benchmark(live_stack: EvalStack) -> None:
    paths = suite_paths()
    golden = load_golden(paths.golden_path)
    validate_references(golden, paths.corpus_path)
    expectations = build_expectations(live_stack, golden.cases)
    synthesis = LangChainSynthesis(live_stack.settings)

    results = {
        mode: run_live_mode(
            stack=live_stack,
            cases=golden.cases,
            expectations=expectations,
            synthesis=synthesis,
            mode=mode,
        )
        for mode in ("HYBRID_GRAPH", "VECTOR_ONLY")
    }
    hybrid = summarize(results["HYBRID_GRAPH"], mode="HYBRID_GRAPH")
    vector = summarize(results["VECTOR_ONLY"], mode="VECTOR_ONLY")

    report = write_report(
        path=paths.benchmark_results_path,
        results=[*results["HYBRID_GRAPH"], *results["VECTOR_ONLY"]],
        modes=[hybrid, vector],
        settings=live_stack.settings,
        corpus_hash=corpus_hash(paths.corpus_path),
        metadata={
            "gate": "live_benchmark",
            "synthesis_model": live_stack.settings.llm_model,
        },
    )

    assert report.cases
    assert hybrid.evidence_recall >= 0.9
    assert hybrid.path_recall >= 0.9
    assert hybrid.entity_coverage >= 0.9
    assert hybrid.refusal_accuracy == pytest.approx(1.0)
    assert hybrid.false_refusal_rate <= 0.1
    assert hybrid.unsupported_citations == 0
    assert hybrid.evidence_recall > vector.evidence_recall
    assert hybrid.path_recall > vector.path_recall
