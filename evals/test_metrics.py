"""Unit tests for deterministic evaluation metrics."""

from __future__ import annotations

import pytest

from evals.metrics import calculate_mode_summary, path_is_covered, percentile
from evals.models import CaseResult


def make_result(
    *,
    case_id: str,
    category: str,
    mode: str = "HYBRID_GRAPH",
    **overrides: object,
) -> CaseResult:
    values: dict[str, object] = {
        "case_id": case_id,
        "category": category,
        "mode": mode,
        "query": f"query-{case_id}",
        "answer": "answer",
        "evidence_recall": 0.8,
        "evidence_precision": 0.7,
        "entity_coverage": 0.9,
        "path_recall": 0.6,
        "citation_precision": 0.75,
        "citation_recall": 0.65,
        "required_fact_coverage": 0.5,
        "latency_ms": 10.0,
        "prompt_tokens": 5,
        "completion_tokens": 3,
        "cost_usd": 0.01,
    }
    values.update(overrides)
    return CaseResult.model_validate(values)


def test_percentile_interpolates_and_handles_empty() -> None:
    assert percentile([], 0.5) == 0.0
    assert percentile([7.0], 0.95) == 7.0
    assert percentile([1.0, 2.0, 3.0, 4.0], 0.5) == pytest.approx(2.5)
    assert percentile([1.0, 2.0, 3.0, 4.0], 0.95) == pytest.approx(3.85)


def test_path_is_covered_requires_a_contiguous_subsequence() -> None:
    expected = ["edge:a", "edge:b"]
    assert path_is_covered(expected, [expected])
    assert path_is_covered(expected, [["edge:x", "edge:a", "edge:b"]])
    assert not path_is_covered(expected, [["edge:a", "edge:x", "edge:b"]])
    assert not path_is_covered(expected, [["edge:b", "edge:a"]])
    assert path_is_covered([], [])


def test_mode_summary_filters_governance_and_unanswerable_cases() -> None:
    results = [
        make_result(
            case_id="answerable",
            category="multi_hop",
            path_recall=1.0,
            correctness=True,
        ),
        make_result(
            case_id="unanswerable",
            category="unanswerable",
            refused=True,
            false_refusal=False,
            evidence_recall=0.0,
            evidence_precision=0.0,
            entity_coverage=0.0,
            path_recall=0.0,
            citation_precision=0.0,
            citation_recall=0.0,
            required_fact_coverage=1.0,
            latency_ms=20.0,
        ),
        make_result(
            case_id="governance",
            category="governance",
            refused=True,
            latency_ms=999.0,
        ),
        make_result(
            case_id="other-mode",
            category="single_hop",
            mode="VECTOR_ONLY",
            latency_ms=999.0,
        ),
    ]

    summary = calculate_mode_summary(results, mode="HYBRID_GRAPH", stability=0.5)

    assert summary.mode == "HYBRID_GRAPH"
    assert summary.cases == 2
    assert summary.answerable_cases == 1
    assert summary.unanswerable_cases == 1
    assert summary.evidence_recall == pytest.approx(0.8)
    assert summary.evidence_precision == pytest.approx(0.7)
    assert summary.entity_coverage == pytest.approx(0.9)
    assert summary.path_recall == pytest.approx(1.0)
    assert summary.citation_precision == pytest.approx(0.75)
    assert summary.citation_recall == pytest.approx(0.65)
    assert summary.required_fact_coverage == pytest.approx(0.5)
    assert summary.refusal_accuracy == pytest.approx(1.0)
    assert summary.false_refusal_rate == pytest.approx(0.0)
    assert summary.stability == pytest.approx(0.5)
    assert summary.total_prompt_tokens == 10
    assert summary.total_completion_tokens == 6
    assert summary.total_cost_usd == pytest.approx(0.02)
    assert summary.p95_latency_ms == pytest.approx(19.5)
