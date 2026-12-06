"""PostgreSQL persistence for decision requests and human approvals."""

from __future__ import annotations

from typing import Any, Literal
from uuid import UUID

from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

DecisionStatus = Literal["PENDING", "APPROVED", "REJECTED", "EXPIRED"]

_COLUMNS = (
    "decision_id, tenant_id, caller_id, tool_name, disposition, retrieval_mode, "
    "risk_score, confidence, reason_codes, context, status, idempotency_key, "
    "payload_hash, approved_by, approved_at, created_at"
)


class PostgresDecisionRepository:
    """Creates, reads and resolves pending decision requests."""

    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool

    def create_pending(
        self,
        *,
        decision_id: UUID,
        tenant_id: UUID,
        caller_id: str,
        tool_name: str,
        disposition: str,
        retrieval_mode: str,
        risk_score: float,
        confidence: float,
        reason_codes: list[str],
        context: dict[str, Any],
        idempotency_key: str | None,
        payload_hash: str | None,
    ) -> dict[str, Any]:
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                "INSERT INTO decision_requests "
                "(decision_id, tenant_id, caller_id, tool_name, disposition, "
                "retrieval_mode, risk_score, confidence, reason_codes, context, "
                "idempotency_key, payload_hash) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) "
                f"RETURNING {_COLUMNS}",
                (
                    decision_id,
                    tenant_id,
                    caller_id,
                    tool_name,
                    disposition,
                    retrieval_mode,
                    risk_score,
                    confidence,
                    Jsonb(reason_codes),
                    Jsonb(context),
                    idempotency_key,
                    payload_hash,
                ),
            )
            row = cur.fetchone()
        if row is None:  # pragma: no cover - defensive
            raise RuntimeError("failed to persist decision request")
        return _to_dict(row)

    def get(self, tenant_id: UUID, decision_id: UUID) -> dict[str, Any] | None:
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                f"SELECT {_COLUMNS} FROM decision_requests "
                "WHERE tenant_id = %s AND decision_id = %s",
                (tenant_id, decision_id),
            )
            row = cur.fetchone()
        return _to_dict(row) if row else None

    def decide(
        self,
        tenant_id: UUID,
        decision_id: UUID,
        *,
        status: DecisionStatus,
        approved_by: str,
    ) -> dict[str, Any] | None:
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                "UPDATE decision_requests "
                "SET status = %s, approved_by = %s, approved_at = now() "
                "WHERE tenant_id = %s AND decision_id = %s AND status = 'PENDING' "
                f"RETURNING {_COLUMNS}",
                (status, approved_by, tenant_id, decision_id),
            )
            row = cur.fetchone()
        return _to_dict(row) if row else None


def _to_dict(row: Any) -> dict[str, Any]:
    return {
        "decision_id": str(row["decision_id"]),
        "tenant_id": str(row["tenant_id"]),
        "caller_id": row["caller_id"],
        "tool_name": row["tool_name"],
        "disposition": row["disposition"],
        "retrieval_mode": row["retrieval_mode"],
        "risk_score": float(row["risk_score"]),
        "confidence": float(row["confidence"]),
        "reason_codes": row["reason_codes"] or [],
        "context": row["context"] or {},
        "status": row["status"],
        "idempotency_key": row["idempotency_key"],
        "payload_hash": row["payload_hash"],
        "approved_by": row["approved_by"],
        "approved_at": row["approved_at"].isoformat() if row["approved_at"] else None,
        "created_at": row["created_at"].isoformat(),
    }
