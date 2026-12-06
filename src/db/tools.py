"""PostgreSQL persistence for tool side effects and the audit trail."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

_ALERT_COLUMNS = "alert_id, tenant_id, target_id, severity, summary, idempotency_key, created_at"


class PostgresToolRepository:
    """Impact alerts (mutations) and the immutable tool audit log."""

    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool

    def create_alert(
        self,
        *,
        alert_id: UUID,
        tenant_id: UUID,
        target_id: UUID,
        severity: str,
        summary: str,
        idempotency_key: str,
    ) -> tuple[dict[str, Any], bool]:
        """Insert an alert, returning ``(record, created)``.

        The unique ``(tenant_id, idempotency_key)`` constraint makes retries safe
        even if the Redis guard is cold.
        """
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                "INSERT INTO impact_alerts "
                "(alert_id, tenant_id, target_id, severity, summary, idempotency_key) "
                "VALUES (%s, %s, %s, %s, %s, %s) "
                "ON CONFLICT (tenant_id, idempotency_key) DO NOTHING "
                f"RETURNING {_ALERT_COLUMNS}",
                (alert_id, tenant_id, target_id, severity, summary, idempotency_key),
            )
            row = cur.fetchone()
            created = row is not None
            if row is None:
                cur.execute(
                    f"SELECT {_ALERT_COLUMNS} FROM impact_alerts "
                    "WHERE tenant_id = %s AND idempotency_key = %s",
                    (tenant_id, idempotency_key),
                )
                row = cur.fetchone()
        if row is None:  # pragma: no cover - defensive
            raise RuntimeError("alert row vanished during insert")
        return _alert_to_dict(row), created

    def record_audit(
        self,
        *,
        audit_id: UUID,
        tenant_id: UUID,
        caller_id: str,
        tool_name: str,
        idempotency_key: str | None,
        payload_hash: str,
        decision_outcome: str,
        risk_score: float,
        reason_codes: list[str],
        response_body: dict[str, Any],
        retrieval_mode: str | None = None,
    ) -> None:
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                "INSERT INTO tool_audit_log "
                "(audit_id, tenant_id, caller_id, tool_name, idempotency_key, "
                "payload_hash, decision_outcome, risk_score, reason_codes, response_body, "
                "retrieval_mode) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                (
                    audit_id,
                    tenant_id,
                    caller_id,
                    tool_name,
                    idempotency_key,
                    payload_hash,
                    decision_outcome,
                    risk_score,
                    Jsonb(reason_codes),
                    Jsonb(response_body),
                    retrieval_mode,
                ),
            )


def _alert_to_dict(row: Any) -> dict[str, Any]:
    return {
        "alert_id": str(row["alert_id"]),
        "tenant_id": str(row["tenant_id"]),
        "target_id": str(row["target_id"]),
        "severity": row["severity"],
        "summary": row["summary"],
        "idempotency_key": row["idempotency_key"],
        "created_at": row["created_at"].isoformat(),
    }
