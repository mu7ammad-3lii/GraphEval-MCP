"""Fixed-window Redis rate limiter keyed by caller + tool."""

from __future__ import annotations

import time
from collections.abc import Callable

from src.guards.idempotency import RedisClient


class RateLimiter:
    """Caps tool invocations per caller/tool within a rolling window.

    A fixed window (``INCR`` + ``EXPIRE``) is deliberate: it is atomic enough
    for agent-loop protection, cheap, and deterministic under test.
    """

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
        self._window = window_seconds
        self._clock = clock or time.time

    def allow(self, scope: str) -> bool:
        now = self._clock()
        bucket = int(now // self._window)
        key = f"rl:{scope}:{bucket}"
        pipe = self._client.pipeline()
        pipe.incr(key)
        pipe.expire(key, self._window + 1)
        count, _ = pipe.execute()
        return int(count) <= self._limit
