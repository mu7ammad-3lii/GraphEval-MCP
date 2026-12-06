"""Unit tests for idempotency and rate-limit guards."""

from __future__ import annotations

from src.guards.idempotency import IdempotencyGuard, idempotency_key, payload_hash
from src.guards.rate_limit import RateLimiter

from tests.unit.retrieval_fakes import FakeRedis


def test_idempotency_reserve_store_and_replay() -> None:
    guard = IdempotencyGuard(FakeRedis(), ttl_seconds=60)
    key = idempotency_key("tenant", "create_impact_alert", "abc12345")

    assert guard.reserve(key) is True
    assert guard.reserve(key) is False
    assert guard.pending(key) is True
    assert guard.load(key) is None

    guard.store(key, {"status": "created", "alert_id": "1"})
    assert guard.load(key) == {"status": "created", "alert_id": "1"}

    guard.release(key)
    assert guard.reserve(key) is True


def test_payload_hash_is_order_independent() -> None:
    assert payload_hash({"a": 1, "b": 2}) == payload_hash({"b": 2, "a": 1})
    assert payload_hash({"a": 1}) != payload_hash({"a": 2})


def test_rate_limiter_blocks_after_limit_and_resets_next_window() -> None:
    now = [1000.0]
    limiter = RateLimiter(
        FakeRedis(),
        limit=2,
        window_seconds=60,
        clock=lambda: now[0],
    )

    assert limiter.allow("tenant:mcp:tool") is True
    assert limiter.allow("tenant:mcp:tool") is True
    assert limiter.allow("tenant:mcp:tool") is False

    now[0] += 61
    assert limiter.allow("tenant:mcp:tool") is True


def test_rate_limiter_scopes_are_independent() -> None:
    limiter = RateLimiter(FakeRedis(), limit=1, window_seconds=60, clock=lambda: 1.0)

    assert limiter.allow("a") is True
    assert limiter.allow("b") is True
    assert limiter.allow("a") is False
