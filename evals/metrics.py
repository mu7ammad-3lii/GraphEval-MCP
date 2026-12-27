"""Metric aggregation helpers for the evaluation suite."""

from __future__ import annotations

from collections.abc import Sequence
from statistics import mean

from evals.models import CaseResult, ModeSummary


def percentile(values: Sequence[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * max(0.0, min(1.0, fraction))
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def path_is_covered(expected: Sequence[str], actual_paths: Sequence[Sequence[str]]) -> bool:
    if not expected:
        return True
    width = len(expected)
    for actual in actual_paths:
        if len(actual) < width:
            continue
        for start in range(len(actual) - width + 1):
            if list(actual[start : start + width]) == list(expected):
                return True
    return False


def _mean(values: Sequence[float]) -> float:
    return mean(values) if values else 0.0


def calculate_mode_summary(
    results: Sequence[CaseResult], *, mode: str, stability: float = 1.0
) -> ModeSummary:
    selected = [
        result for result in results if result.mode == mode and result.category != "governance"
    ]
    answerable = [result for result in selected if result.category != "unanswerable"]
    unanswerable = [result for result in selected if result.category == "unanswerable"]
    multi_hop = [result for result in selected if result.category == "multi_hop"]

    refusal_accuracy = (
        sum(1 for result in unanswerable if result.refused) / len(unanswerable)
        if unanswerable
        else 1.0
    )
    false_refusal_rate = (
        sum(1 for result in answerable if result.false_refusal) / len(answerable)
        if answerable
        else 0.0
    )
    latencies = [result.latency_ms for result in selected]
    forbidden_watch = [result for result in selected if result.expected_forbidden_facts]
    stale_answer_rate = (
        sum(1 for result in forbidden_watch if result.stale_answer) / len(forbidden_watch)
        if forbidden_watch
        else 0.0
    )
    return ModeSummary(
        mode=mode,
        cases=len(selected),
        answerable_cases=len(answerable),
        unanswerable_cases=len(unanswerable),
        evidence_recall=_mean([result.evidence_recall for result in answerable]),
        evidence_precision=_mean([result.evidence_precision for result in answerable]),
        entity_coverage=_mean([result.entity_coverage for result in answerable]),
        path_recall=_mean([result.path_recall for result in multi_hop]),
        citation_precision=_mean([result.citation_precision for result in answerable]),
        citation_recall=_mean([result.citation_recall for result in answerable]),
        unsupported_citations=sum(result.unsupported_citations for result in selected),
        required_fact_coverage=_mean([result.required_fact_coverage for result in answerable]),
        stale_answer_rate=stale_answer_rate,
        forbidden_fact_hits=sum(len(result.forbidden_fact_hits) for result in selected),
        refusal_accuracy=refusal_accuracy,
        false_refusal_rate=false_refusal_rate,
        stability=stability,
        p50_latency_ms=percentile(latencies, 0.50),
        p95_latency_ms=percentile(latencies, 0.95),
        total_prompt_tokens=sum(result.prompt_tokens for result in selected),
        total_completion_tokens=sum(result.completion_tokens for result in selected),
        total_cost_usd=sum(result.cost_usd for result in selected),
    )
