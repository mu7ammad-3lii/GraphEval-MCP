"""Decision governance for retrieval routing and mutating tool calls.

The default provider is a local, calibrated logistic-regression policy with
deterministic rule overrides. A remote HTTP adapter can be plugged in behind the
same protocol; when it is unavailable, mutations fail closed (escalate to human
approval) while read-only calls use the local result.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Literal, Protocol
from uuid import UUID

import httpx
from pydantic import BaseModel, ConfigDict, Field

from src.config import Settings

logger = logging.getLogger("grapheval.decision")

RetrievalMode = Literal["VECTOR_ONLY", "HYBRID_GRAPH"]
Governance = Literal["AUTO_APPROVE", "REQUIRE_HUMAN_APPROVAL", "REJECT_INSUFFICIENT_EVIDENCE"]

_SEVERITY_RISK = {"low": 0.2, "medium": 0.5, "high": 0.8, "critical": 1.0}
_HIGH_RISK_SEVERITIES = frozenset({"high", "critical"})


class DecisionContext(BaseModel):
    """Features available before retrieval or before a mutating tool runs."""

    model_config = ConfigDict(extra="forbid")

    tenant_id: UUID
    query: str = Field(default="", max_length=4000)
    intent_type: Literal["lookup", "impact_analysis", "governance", "mutation"] = "lookup"
    mutating: bool = False
    entity_link_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    resolved_entity_count: int = Field(default=0, ge=0)
    hops_requested: int = Field(default=0, ge=0, le=3)
    retrieval_score: float | None = Field(default=None, ge=0.0, le=1.0)
    verifier_flag: bool = False
    severity: str | None = None
    caller_id: str = "mcp"


class DecisionResult(BaseModel):
    """The routing and governance outcome of one decision evaluation."""

    model_config = ConfigDict(extra="forbid")

    retrieval_mode: RetrievalMode
    governance: Governance
    risk_score: float = Field(ge=0.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)
    reason_codes: list[str] = Field(default_factory=list)
    alpha: float = Field(default=0.5, ge=0.1, le=0.9)
    provider: str = "local"

    @property
    def disposition(self) -> Governance:
        """Spec-compatible alias: the governance disposition."""
        return self.governance

    def to_dict(self) -> dict[str, Any]:
        return {
            "retrieval_mode": self.retrieval_mode,
            "governance": self.governance,
            "disposition": self.disposition,
            "risk_score": round(self.risk_score, 6),
            "confidence": round(self.confidence, 6),
            "reason_codes": list(self.reason_codes),
            "alpha": round(self.alpha, 6),
            "provider": self.provider,
        }


class DecisionProvider(Protocol):
    """Contract shared by local and remote decision engines."""

    def evaluate(self, context: DecisionContext) -> DecisionResult: ...


def _features(context: DecisionContext) -> list[float]:
    severity = _SEVERITY_RISK.get(context.severity or "", 0.0)
    return [
        context.entity_link_confidence,
        min(context.resolved_entity_count, 5) / 5.0,
        min(context.hops_requested, 3) / 3.0,
        1.0 if context.mutating else 0.0,
        context.retrieval_score if context.retrieval_score is not None else 0.0,
        1.0 if context.verifier_flag else 0.0,
        severity,
    ]


def _resolve_model_path(configured: str) -> Path:
    path = Path(configured)
    if path.is_absolute() or path.exists():
        return path
    root = Path(__file__).resolve().parents[2]
    candidate = root / configured
    return candidate if candidate.exists() else path


class LocalCalibratedPolicyEngine:
    """Deterministic rules plus an optional calibrated logistic-regression model."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._model: Any | None = None
        path = _resolve_model_path(settings.decision_model_path)
        if path.exists():
            try:
                import joblib

                self._model = joblib.load(path)
            except Exception:  # pragma: no cover - corrupt artifact
                logger.exception("failed to load decision policy model from %s", path)

    def evaluate(self, context: DecisionContext) -> DecisionResult:
        features = _features(context)
        risk, confidence = self._score(features, context)

        reasons: list[str] = []
        if context.mutating:
            reasons.append("mutating")
            if context.severity:
                reasons.append(f"severity:{context.severity}")
            if context.severity in _HIGH_RISK_SEVERITIES:
                risk = max(risk, 0.5)
            governance = self._governance(risk, reasons)
        else:
            reasons.append("read_only")
            governance = "AUTO_APPROVE"

        retrieval_mode: RetrievalMode
        if not context.mutating and (
            context.resolved_entity_count == 0
            or context.entity_link_confidence < self._settings.link_threshold
        ):
            retrieval_mode = "VECTOR_ONLY"
            reasons.append("vector_only_fallback")
        else:
            retrieval_mode = "HYBRID_GRAPH"
            if context.resolved_entity_count:
                reasons.append("entities_linked")

        if context.verifier_flag:
            reasons.append("verifier_flag")

        alpha = _clamp(self._settings.graph_fusion_weight * max(confidence, 0.5), 0.1, 0.9)
        return DecisionResult(
            retrieval_mode=retrieval_mode,
            governance=governance,
            risk_score=_clamp(risk, 0.0, 1.0),
            confidence=_clamp(confidence, 0.0, 1.0),
            reason_codes=reasons,
            alpha=alpha,
            provider="local",
        )

    def _score(self, features: list[float], context: DecisionContext) -> tuple[float, float]:
        if not context.mutating:
            return 0.0, max(context.entity_link_confidence, 0.5)

        rule_risk = self._rule_risk(context)
        if self._model is not None:
            try:
                probabilities = self._model.predict_proba([features])[0]
                classes = list(self._model.classes_)
                mapping = {
                    str(label): float(prob)
                    for label, prob in zip(classes, probabilities, strict=True)
                }
                confidence = max(mapping.values())
                model_risk = 1.0 - mapping.get("AUTO_APPROVE", 0.0)
                # The calibrated model nudges the deterministic rule score but
                # never overrides policy bands on its own.
                risk = rule_risk + 0.1 * (model_risk - rule_risk)
                return _clamp(risk, 0.0, 1.0), _clamp(confidence, 0.0, 1.0)
            except Exception:  # pragma: no cover - defensive
                logger.exception("decision model scoring failed; using rules")

        confidence = 1.0 - abs(rule_risk - 0.5)
        return _clamp(rule_risk, 0.0, 1.0), _clamp(confidence, 0.0, 1.0)

    def _rule_risk(self, context: DecisionContext) -> float:
        severity = _SEVERITY_RISK.get(context.severity or "", 0.0)
        risk = (
            0.55 * severity
            + 0.25 * (1.0 - context.entity_link_confidence)
            + 0.20 * (1.0 if context.verifier_flag else 0.0)
            - 0.15 * (context.retrieval_score or 0.0)
        )
        return max(risk, 0.0)

    def _governance(self, risk: float, reasons: list[str]) -> Governance:
        safety = 1.0 - risk
        if safety >= self._settings.decision_auto_approve_threshold:
            reasons.append("risk_auto_approve")
            return "AUTO_APPROVE"
        if safety >= self._settings.decision_human_threshold:
            reasons.append("risk_human_review")
            return "REQUIRE_HUMAN_APPROVAL"
        reasons.append("risk_reject")
        return "REJECT_INSUFFICIENT_EVIDENCE"


class RemoteDecisionAdapter:
    """HTTP decision provider with retries; failures fall back to the local engine."""

    def __init__(self, settings: Settings, fallback: DecisionProvider) -> None:
        if not settings.decision_remote_url:
            raise ValueError("decision_remote_url is required for the remote provider")
        self._url = settings.decision_remote_url
        self._timeout = settings.decision_remote_timeout_seconds
        self._retries = max(settings.decision_remote_retries, 0)
        self._fallback = fallback

    def evaluate(self, context: DecisionContext) -> DecisionResult:
        payload = context.model_dump(mode="json")
        for attempt in range(self._retries + 1):
            try:
                with httpx.Client(timeout=self._timeout) as client:
                    response = client.post(self._url, json=payload)
                    response.raise_for_status()
                    result = DecisionResult.model_validate(response.json())
                    return result.model_copy(update={"provider": "remote"})
            except Exception as exc:  # pragma: no cover - network dependent
                logger.warning("remote decision attempt %s failed: %s", attempt + 1, exc)

        local = self._fallback.evaluate(context)
        if context.mutating:
            return local.model_copy(
                update={
                    "governance": "REQUIRE_HUMAN_APPROVAL",
                    "reason_codes": [*local.reason_codes, "remote_unavailable"],
                }
            )
        return local.model_copy(
            update={
                "provider": "local_fallback",
                "reason_codes": [*local.reason_codes, "remote_unavailable"],
            }
        )


def build_decision_provider(settings: Settings) -> DecisionProvider:
    local = LocalCalibratedPolicyEngine(settings)
    if settings.decision_provider == "remote" and settings.decision_remote_url:
        return RemoteDecisionAdapter(settings, local)
    return local


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))
