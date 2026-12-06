"""Atomic idempotency guard backed by Redis Lua scripts.

State machine::

    (missing) --begin--> IN_PROGRESS:{hash}
    IN_PROGRESS:{hash} --begin(same hash)--> conflict (409)
    IN_PROGRESS:{hash} --begin(other hash)--> mismatch (422)
    IN_PROGRESS:{hash} --complete--> COMPLETED:{hash}:{json}
    COMPLETED:{hash}:{json} --begin(same hash)--> replay
    COMPLETED:{hash}:{json} --begin(other hash)--> mismatch (422)

The hash is a SHA-256 hex digest, so it is safe to delimit with colons.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Literal, Protocol

_BEGIN_LUA = """
local value = redis.call('GET', KEYS[1])
if not value then
    redis.call('SET', KEYS[1], 'IN_PROGRESS:' .. ARGV[1], 'EX', ARGV[2])
    return {'reserved'}
end
if string.sub(value, 1, 12) == 'IN_PROGRESS:' then
    local hash = string.sub(value, 13)
    if hash == ARGV[1] then
        return {'in_progress'}
    end
    return {'mismatch'}
end
if string.sub(value, 1, 10) == 'COMPLETED:' then
    local rest = string.sub(value, 11)
    local separator = string.find(rest, ':', 1, true)
    if not separator then
        return {'mismatch'}
    end
    local hash = string.sub(rest, 1, separator - 1)
    if hash ~= ARGV[1] then
        return {'mismatch'}
    end
    return {'replay', string.sub(rest, separator + 1)}
end
return {'mismatch'}
"""

_COMPLETE_LUA = """
local expected = 'IN_PROGRESS:' .. ARGV[1]
if redis.call('GET', KEYS[1]) == expected then
    redis.call('SET', KEYS[1], 'COMPLETED:' .. ARGV[1] .. ':' .. ARGV[2], 'EX', ARGV[3])
    return 1
end
return 0
"""

_RELEASE_LUA = """
local expected = 'IN_PROGRESS:' .. ARGV[1]
if redis.call('GET', KEYS[1]) == expected then
    redis.call('DEL', KEYS[1])
    return 1
end
return 0
"""


class RedisClient(Protocol):
    """Minimal Redis surface used by the guards (redis-py compatible)."""

    def eval(self, script: str, numkeys: int, *keys_and_args: Any) -> Any: ...


class IdempotencyConflict(RuntimeError):
    """An identical request is still in progress (HTTP 409)."""


class IdempotencyMismatch(ValueError):
    """The idempotency key was reused with a different payload (HTTP 422)."""


IdempotencyState = Literal["reserved", "replay", "in_progress", "mismatch"]


@dataclass(frozen=True, slots=True)
class IdempotencyOutcome:
    state: IdempotencyState
    response: dict[str, Any] | None = None


def payload_hash(payload: dict[str, Any]) -> str:
    """Stable SHA-256 over a canonical JSON encoding of the payload."""
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def idempotency_key(tenant_id: str, tool_name: str, client_key: str) -> str:
    return f"idem:{tenant_id}:{tool_name}:{client_key}"


def _decode(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


class IdempotencyGuard:
    """Reserves an idempotency key, then stores the resulting response."""

    def __init__(self, client: RedisClient, *, ttl_seconds: int) -> None:
        if ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be positive")
        self._client = client
        self._ttl = ttl_seconds

    def begin(self, key: str, request_hash: str) -> IdempotencyOutcome:
        raw = self._client.eval(_BEGIN_LUA, 1, key, request_hash, self._ttl)
        if not isinstance(raw, (list, tuple)) or not raw:
            return IdempotencyOutcome("mismatch")
        state = _decode(raw[0])
        if state == "replay" and len(raw) > 1:
            return IdempotencyOutcome("replay", json.loads(_decode(raw[1])))
        if state in {"reserved", "in_progress", "mismatch"}:
            return IdempotencyOutcome(state)  # type: ignore[arg-type]
        return IdempotencyOutcome("mismatch")

    def complete(self, key: str, request_hash: str, response: dict[str, Any]) -> bool:
        encoded = json.dumps(response, sort_keys=True, default=str)
        result = self._client.eval(_COMPLETE_LUA, 1, key, request_hash, encoded, self._ttl)
        return bool(result)

    def release(self, key: str, request_hash: str) -> bool:
        result = self._client.eval(_RELEASE_LUA, 1, key, request_hash)
        return bool(result)
