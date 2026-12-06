"""Impact alerts created by the MCP tools.

Revision ID: 0002_impact_alerts
Revises: 0001_init
Create Date: 2026-12-06
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "0002_impact_alerts"
down_revision: str | None = "0001_init"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute(
        """
        CREATE TABLE impact_alerts (
            alert_id uuid PRIMARY KEY,
            tenant_id uuid NOT NULL,
            target_id uuid NOT NULL,
            severity text NOT NULL,
            summary text NOT NULL,
            idempotency_key text NOT NULL,
            created_at timestamptz NOT NULL DEFAULT now(),
            CONSTRAINT uq_impact_alerts_idempotency
                UNIQUE (tenant_id, idempotency_key),
            CONSTRAINT ck_impact_alerts_severity
                CHECK (severity IN ('low', 'medium', 'high', 'critical'))
        )
        """
    )
    op.execute(
        "CREATE INDEX idx_impact_alerts_tenant_created "
        "ON impact_alerts (tenant_id, created_at DESC)"
    )


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS idx_impact_alerts_tenant_created")
    op.execute("DROP TABLE IF EXISTS impact_alerts")
