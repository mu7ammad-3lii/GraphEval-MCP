"""Atomic idempotency guard backed by Redis ``SET NX EX``."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Protocol

_PENDING = "__pending__"


class RedisClient(Protocol):
    """Minimal Redis surface used by the guards (redis-py compatible)."""

    def set(self, name: str, value: str, *, nx: bool = False, ex: int | None = None) -> Any: ...

    def get(self, name: str) -> Any: ...

    def delete(self, *names: str) -> Any: ...

    def pipeline(self) -> Any: ...


def payload_hash(payload: dict[str, Any]) -> str:
    """Stable SHA-256 over a canonical JSON encoding of the payload."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def idempotency_key(tenant_id: str, tool_name: str, client_key: str) -> str:
    return f"idem:{tenant_id}:{tool_name}:{client_key}"


class IdempotencyGuard:
    """Reserves an idempotency key and stores the resulting response."""

    def __init__(self, client: RedisClient, *, ttl_seconds: int) -> None:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        self._client = client
        self._ttl = ttl_seconds

    def reserve(self, key: str) -> bool:
        return bool(self._client.set(key, _PENDING, nx=True, ex=self._ttl))

    def load(self, key: str) -> dict[str, Any] | None:
        raw = self._client.get(key)
        if raw is None:
            return None
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        if raw == _PENDING:
            return None
        return json.loads(raw)  # type: ignore[no-any-return]

    def pending(self, key: str) -> bool:
        raw = self._client.get(key)
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        return bool(raw == _PENDING)

    def store(self, key: str, response: dict[str, Any]) -> None:
        self._client.set(key, json.dumps(response, sort_keys=True, default=str), ex=self._ttl)

    def release(self, key: str) -> None:
        self._client.delete(key)
