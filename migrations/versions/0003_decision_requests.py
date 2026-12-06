"""Persisted decision requests for the human-approval workflow.

Revision ID: 0003_decision_requests
Revises: 0002_impact_alerts
Create Date: 2026-12-06
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "0003_decision_requests"
down_revision: str | None = "0002_impact_alerts"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE decision_requests (
            decision_id uuid PRIMARY KEY,
            tenant_id uuid NOT NULL,
            caller_id text NOT NULL,
            tool_name text NOT NULL,
            disposition text NOT NULL,
            retrieval_mode text NOT NULL,
            risk_score real NOT NULL,
            confidence real NOT NULL,
            reason_codes jsonb NOT NULL DEFAULT '[]'::jsonb,
            context jsonb NOT NULL,
            status text NOT NULL DEFAULT 'PENDING',
            idempotency_key text,
            payload_hash text,
            approved_by text,
            approved_at timestamptz,
            created_at timestamptz NOT NULL DEFAULT now(),
            CONSTRAINT ck_decision_requests_disposition
                CHECK (disposition IN (
                    'AUTO_APPROVE',
                    'REQUIRE_HUMAN_APPROVAL',
                    'REJECT_INSUFFICIENT_EVIDENCE'
                )),
            CONSTRAINT ck_decision_requests_retrieval_mode
                CHECK (retrieval_mode IN ('VECTOR_ONLY', 'HYBRID_GRAPH')),
            CONSTRAINT ck_decision_requests_status
                CHECK (status IN ('PENDING', 'APPROVED', 'REJECTED', 'EXPIRED'))
        )
        """
    )
    op.execute(
        "CREATE UNIQUE INDEX uq_decision_requests_idempotency "
        "ON decision_requests (tenant_id, idempotency_key) "
        "WHERE idempotency_key IS NOT NULL"
    )
    op.execute(
        "CREATE INDEX idx_decision_requests_tenant_status "
        "ON decision_requests (tenant_id, status, created_at DESC)"
    )
    op.execute("ALTER TABLE tool_audit_log ADD COLUMN retrieval_mode text")


def downgrade() -> None:
    op.execute("ALTER TABLE tool_audit_log DROP COLUMN IF EXISTS retrieval_mode")
    op.execute("DROP INDEX IF EXISTS idx_decision_requests_tenant_status")
    op.execute("DROP INDEX IF EXISTS uq_decision_requests_idempotency")
    op.execute("DROP TABLE IF EXISTS decision_requests")
