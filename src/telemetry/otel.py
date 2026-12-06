"""OpenTelemetry setup and helpers.

Spans never carry raw user text. Queries are recorded as a length plus a short
SHA-256 fingerprint, and free-form strings are PII-redacted before export.
"""

from __future__ import annotations

import hashlib
import re
import threading
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import Any

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.sdk.trace.sampling import TraceIdRatioBased

from src.config import Settings
from src.telemetry.pricing import estimate_cost_usd

_TRACER_NAME = "grapheval"
_setup_lock = threading.Lock()
_setup_done = False

_EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
_PHONE = re.compile(r"(?<!\d)(?:\+?\d[\s.-]?){7,15}\d(?!\d)")
_CARD = re.compile(r"(?<!\d)(?:\d[ -]*?){13,19}(?!\d)")
_LONG_DIGITS = re.compile(r"(?<!\d)\d{9,}(?!\d)")

AttributeValue = str | bool | int | float


def setup_telemetry(settings: Settings) -> None:
    """Configure the global tracer provider once when telemetry is enabled."""
    global _setup_done
    if not settings.otel_enabled:
        return
    with _setup_lock:
        if _setup_done:
            return
        provider = TracerProvider(
            resource=Resource.create({"service.name": settings.otel_service_name}),
            sampler=TraceIdRatioBased(settings.otel_sample_ratio),
        )
        if settings.otel_exporter_otlp_endpoint:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

            provider.add_span_processor(
                BatchSpanProcessor(OTLPSpanExporter(endpoint=settings.otel_exporter_otlp_endpoint))
            )
        trace.set_tracer_provider(provider)
        _setup_done = True


def get_tracer() -> trace.Tracer:
    return trace.get_tracer(_TRACER_NAME)


def set_attributes(span: trace.Span, attributes: Mapping[str, Any] | None) -> None:
    if not attributes:
        return
    for key, value in attributes.items():
        if value is None:
            continue
        if isinstance(value, (str, bool, int, float)):
            span.set_attribute(key, value)
        elif isinstance(value, (list, tuple)):
            filtered = [item for item in value if isinstance(item, (str, bool, int, float))]
            if filtered:
                span.set_attribute(key, filtered)


@contextmanager
def span(name: str, *, attributes: Mapping[str, Any] | None = None) -> Iterator[trace.Span]:
    tracer = get_tracer()
    with tracer.start_as_current_span(name) as current:
        set_attributes(current, attributes)
        try:
            yield current
        except Exception as exc:  # pragma: no cover - defensive
            current.set_attribute("error", True)
            current.set_attribute("error.type", type(exc).__name__)
            current.set_attribute("error.message", redact_text(str(exc)))
            raise


def redact_text(text: str, *, enabled: bool = True) -> str:
    """Redact common PII patterns from a string before it is exported."""
    if not enabled:
        return text
    redacted = _EMAIL.sub("[email]", text)
    redacted = _CARD.sub("[card]", redacted)
    redacted = _PHONE.sub("[phone]", redacted)
    redacted = _LONG_DIGITS.sub("[digits]", redacted)
    return redacted


def query_attributes(query: str) -> dict[str, AttributeValue]:
    """Non-reversible query attributes that never include raw text."""
    digest = hashlib.sha256(query.encode("utf-8")).hexdigest()[:16]
    return {"query.length": len(query), "query.sha256": digest}


def record_llm_usage(
    span: trace.Span,
    *,
    model: str,
    prompt_tokens: int | None,
    completion_tokens: int | None,
) -> None:
    prompt = int(prompt_tokens or 0)
    completion = int(completion_tokens or 0)
    span.set_attribute("llm.model", model)
    span.set_attribute("llm.tokens.prompt", prompt)
    span.set_attribute("llm.tokens.completion", completion)
    span.set_attribute("llm.cost_usd", estimate_cost_usd(model, prompt, completion))
