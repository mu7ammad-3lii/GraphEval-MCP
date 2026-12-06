"""Unit tests for PII-safe telemetry helpers and cost accounting."""

from __future__ import annotations

from src.telemetry.otel import query_attributes, redact_text
from src.telemetry.pricing import estimate_cost_usd, price_for


def test_redact_text_masks_common_pii() -> None:
    redacted = redact_text("mail a@b.com or call +1 555 123 4567, card 4111 1111 1111 1111")

    assert "a@b.com" not in redacted
    assert "555" not in redacted
    assert "4111" not in redacted
    assert "[email]" in redacted
    assert "[phone]" in redacted
    assert "[card]" in redacted


def test_redact_text_can_be_disabled() -> None:
    assert redact_text("a@b.com", enabled=False) == "a@b.com"


def test_query_attributes_are_non_reversible() -> None:
    attributes = query_attributes("what depends on Alpha Service?")

    assert attributes["query.length"] == len("what depends on Alpha Service?")
    assert "Alpha" not in str(attributes)
    assert len(str(attributes["query.sha256"])) == 16
    assert query_attributes("alpha")["query.sha256"] != query_attributes("beta")["query.sha256"]


def test_estimate_cost_uses_model_prices() -> None:
    assert estimate_cost_usd("gpt-4o-mini", 1_000_000, 1_000_000) == 0.75
    assert estimate_cost_usd("meta-llama/llama-3.3-70b-instruct:free", 1000, 1000) == 0.0
    assert estimate_cost_usd("unknown-model", 1000, 1000) == 0.0


def test_price_for_accepts_provider_prefix() -> None:
    assert price_for("openai/gpt-4o-mini") == (0.15, 0.60)
    assert price_for("gpt-4o-mini") == (0.15, 0.60)
    assert price_for("something:free") == (0.0, 0.0)
    assert price_for("missing") is None
