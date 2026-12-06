"""Unit tests for Lua idempotency and sliding-window rate-limit guards."""

from __future__ import annotations

import fakeredis
from src.guards.idempotency import IdempotencyGuard, idempotency_key, payload_hash
from src.guards.rate_limit import RateLimiter


def test_idempotency_state_machine() -> None:
    guard = IdempotencyGuard(fakeredis.FakeRedis(), ttl_seconds=60)
    key = idempotency_key("tenant", "create_impact_alert", "abc12345")
    first = payload_hash({"a": 1})
    second = payload_hash({"a": 2})

    assert guard.begin(key, first).state == "reserved"
    assert guard.begin(key, first).state == "in_progress"
    assert guard.begin(key, second).state == "mismatch"

    assert guard.complete(key, first, {"status": "created"}) is True
    replay = guard.begin(key, first)
    assert replay.state == "replay"
    assert replay.response == {"status": "created"}
    assert guard.begin(key, second).state == "mismatch"

    # A completed entry is not removed by a mismatched release.
    assert guard.release(key, second) is False
    assert guard.begin(key, first).state == "replay"


def test_idempotency_release_only_own_in_progress_marker() -> None:
    guard = IdempotencyGuard(fakeredis.FakeRedis(), ttl_seconds=60)
    key = "idem:tenant:tool:key"
    request_hash = payload_hash({"payload": "x"})

    assert guard.begin(key, request_hash).state == "reserved"
    assert guard.release(key, payload_hash({"payload": "y"})) is False
    assert guard.begin(key, request_hash).state == "in_progress"
    assert guard.release(key, request_hash) is True
    assert guard.begin(key, request_hash).state == "reserved"


def test_payload_hash_is_order_independent() -> None:
    assert payload_hash({"a": 1, "b": 2}) == payload_hash({"b": 2, "a": 1})
    assert payload_hash({"a": 1}) != payload_hash({"a": 2})


def test_rate_limiter_blocks_after_limit_and_resets_next_window() -> None:
    now = [1000.0]
    limiter = RateLimiter(
        fakeredis.FakeRedis(),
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
    limiter = RateLimiter(fakeredis.FakeRedis(), limit=1, window_seconds=60, clock=lambda: 1.0)

    assert limiter.allow("a") is True
    assert limiter.allow("b") is True
    assert limiter.allow("a") is False
