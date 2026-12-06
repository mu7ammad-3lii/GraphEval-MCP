"""Unit tests for the local rule/calibration decision provider."""

from __future__ import annotations

from uuid import uuid4

from src.agent.decision import DecisionContext, LocalCalibratedPolicyEngine, build_decision_provider

from tests.unit.fakes import make_settings


def engine() -> LocalCalibratedPolicyEngine:
    return LocalCalibratedPolicyEngine(
        make_settings(decision_model_path="missing/decision_policy.joblib")
    )


def context(**overrides: object) -> DecisionContext:
    values = {
        "tenant_id": uuid4(),
        "query": "what depends on alpha?",
        "mutating": False,
        "entity_link_confidence": 1.0,
        "resolved_entity_count": 1,
        "hops_requested": 2,
    }
    values.update(overrides)
    return DecisionContext(**values)  # type: ignore[arg-type]


def test_read_without_entities_falls_back_to_vector_only() -> None:
    result = engine().evaluate(context(entity_link_confidence=0.0, resolved_entity_count=0))

    assert result.retrieval_mode == "VECTOR_ONLY"
    assert result.governance == "AUTO_APPROVE"
    assert result.alpha == 0.25


def test_read_with_entities_uses_weighted_hybrid() -> None:
    result = engine().evaluate(context(entity_link_confidence=0.9, resolved_entity_count=2))

    assert result.retrieval_mode == "HYBRID_GRAPH"
    assert result.alpha == 0.45
    assert "entities_linked" in result.reason_codes


def test_low_risk_mutation_auto_approves() -> None:
    result = engine().evaluate(context(mutating=True, severity="low", entity_link_confidence=1.0))

    assert result.governance == "AUTO_APPROVE"
    assert result.disposition == "AUTO_APPROVE"
    assert result.risk_score < 0.45


def test_high_risk_mutation_requires_human_review() -> None:
    result = engine().evaluate(context(mutating=True, severity="high", entity_link_confidence=1.0))

    assert result.governance == "REQUIRE_HUMAN_APPROVAL"
    assert result.risk_score >= 0.45


def test_verifier_failure_escalates_to_rejection() -> None:
    result = engine().evaluate(
        context(
            mutating=True,
            severity="high",
            entity_link_confidence=0.0,
            verifier_flag=True,
        )
    )

    assert result.governance == "REJECT_INSUFFICIENT_EVIDENCE"


def test_unknown_severity_defaults_conservatively() -> None:
    result = engine().evaluate(context(mutating=True, severity="unexpected"))

    assert result.governance == "AUTO_APPROVE"


def test_build_decision_provider_returns_local_engine() -> None:
    provider = build_decision_provider(make_settings())

    assert isinstance(provider, LocalCalibratedPolicyEngine)
