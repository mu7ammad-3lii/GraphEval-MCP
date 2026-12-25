"""Track document ownership and versions on canonical graph edges.

Revision ID: 0004_edge_document_versions
Revises: 0003_decision_requests
Create Date: 2026-12-25
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "0004_edge_document_versions"
down_revision: str | None = "0003_decision_requests"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute("ALTER TABLE canonical_edges ADD COLUMN document_id text")
    op.execute("ALTER TABLE canonical_edges ADD COLUMN doc_version integer")
    op.execute(
        """
        UPDATE canonical_edges AS e
        SET document_id = c.document_id,
            doc_version = c.doc_version
        FROM document_chunks AS c
        WHERE e.evidence_chunk_id = c.chunk_id
          AND e.tenant_id = c.tenant_id
        """
    )
    op.execute("ALTER TABLE canonical_edges ALTER COLUMN document_id SET NOT NULL")
    op.execute("ALTER TABLE canonical_edges ALTER COLUMN doc_version SET NOT NULL")
    op.execute(
        """
        ALTER TABLE canonical_edges
        ADD CONSTRAINT ck_edges_doc_version CHECK (doc_version >= 1)
        """
    )
    op.execute(
        """
        ALTER TABLE canonical_edges
        ADD CONSTRAINT fk_edges_document_version
        FOREIGN KEY (tenant_id, document_id, doc_version)
        REFERENCES documents (tenant_id, document_id, doc_version)
        ON DELETE CASCADE
        """
    )
    op.execute("CREATE INDEX idx_edges_tenant_document ON canonical_edges (tenant_id, document_id)")


def downgrade() -> None:
    op.execute("DROP INDEX IF EXISTS idx_edges_tenant_document")
    op.execute("ALTER TABLE canonical_edges DROP CONSTRAINT IF EXISTS fk_edges_document_version")
    op.execute("ALTER TABLE canonical_edges DROP CONSTRAINT IF EXISTS ck_edges_doc_version")
    op.execute("ALTER TABLE canonical_edges DROP COLUMN IF EXISTS doc_version")
    op.execute("ALTER TABLE canonical_edges DROP COLUMN IF EXISTS document_id")
