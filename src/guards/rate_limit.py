"""Sliding-window Redis rate limiter keyed by tenant + caller + tool."""

from __future__ import annotations

import time
from collections.abc import Callable
from uuid import uuid4

from src.guards.idempotency import RedisClient

_SLIDING_WINDOW_LUA = """
local now = tonumber(ARGV[1])
local window = tonumber(ARGV[2])
local limit = tonumber(ARGV[3])
redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', now - window)
local count = redis.call('ZCARD', KEYS[1])
if count >= limit then
    return 0
end
redis.call('ZADD', KEYS[1], now, ARGV[4])
redis.call('PEXPIRE', KEYS[1], window)
return 1
"""


class RateLimitExceeded(RuntimeError):
    """The caller exceeded the per-tool sliding-window budget (HTTP 429)."""


class RateLimiter:
    """Caps tool invocations per caller/tool within a rolling window."""

    def __init__(
        self,
        client: RedisClient,
        *,
        limit: int,
        window_seconds: int = 60,
        clock: Callable[[], float] | None = None,
    ) -> None:
        if limit <= 0:
            raise ValueError("limit must be positive")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive")
        self._client = client
        self._limit = limit
        self._window_seconds = window_seconds
        self._clock = clock or time.time

    def allow(self, scope: str) -> bool:
        now_ms = int(self._clock() * 1000)
        member = f"{now_ms}:{uuid4().hex}"
        result = self._client.eval(
            _SLIDING_WINDOW_LUA,
            1,
            f"rl:{scope}",
            now_ms,
            self._window_seconds * 1000,
            self._limit,
            member,
        )
        return bool(result)

    def check(self, scope: str) -> None:
        if not self.allow(scope):
            raise RateLimitExceeded(f"rate limit exceeded for {scope}")
