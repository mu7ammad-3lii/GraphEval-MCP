"""Spec-compatible MCP guard facade.

The implementations live under :mod:`src.guards`; this module re-exports them so
the MCP surface mirrors the architecture document.
"""

from src.guards.idempotency import (
    IdempotencyConflict,
    IdempotencyGuard,
    IdempotencyMismatch,
    IdempotencyOutcome,
    idempotency_key,
    payload_hash,
)
from src.guards.rate_limit import RateLimiter, RateLimitExceeded

__all__ = [
    "IdempotencyConflict",
    "IdempotencyGuard",
    "IdempotencyMismatch",
    "IdempotencyOutcome",
    "RateLimitExceeded",
    "RateLimiter",
    "idempotency_key",
    "payload_hash",
]
