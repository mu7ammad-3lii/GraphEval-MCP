"""Initial schema: canonical entities, aliases, documents, chunks, edges, outbox.

Revision ID: 0001_init
Revises:
Create Date: 2026-12-06
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "0001_init"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.execute(
        """
        CREATE TABLE canonical_entities (
            id uuid PRIMARY KEY,
            tenant_id text NOT NULL,
            entity_type text NOT NULL,
            canonical_name text NOT NULL,
            normalized_name text NOT NULL,
            needs_review boolean NOT NULL DEFAULT false,
            merged_into uuid REFERENCES canonical_entities(id),
            lineage jsonb NOT NULL DEFAULT '{}'::jsonb,
            embedding vector(1536),
            created_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now(),
            CONSTRAINT uq_canonical_entities_identity
                UNIQUE (tenant_id, entity_type, normalized_name),
            CONSTRAINT ck_canonical_entities_type
                CHECK (entity_type IN ('Entity', 'Component', 'Policy', 'Record'))
        )
        """
    )
    op.execute(
        "CREATE INDEX ix_canonical_entities_tenant_type "
        "ON canonical_entities (tenant_id, entity_type)"
    )
    op.execute(
        "CREATE INDEX ix_canonical_entities_embedding "
        "ON canonical_entities USING hnsw (embedding vector_cosine_ops) "
        "WITH (m = 16, ef_construction = 64)"
    )

    op.execute(
        """
        CREATE TABLE canonical_entity_aliases (
            id bigserial PRIMARY KEY,
            tenant_id text NOT NULL,
            entity_type text NOT NULL,
            alias_normalized text NOT NULL,
            canonical_id uuid NOT NULL
                REFERENCES canonical_entities(id) ON DELETE CASCADE,
            created_at timestamptz NOT NULL DEFAULT now(),
            CONSTRAINT uq_aliases_identity
                UNIQUE (tenant_id, entity_type, alias_normalized)
        )
        """
    )
    op.execute("CREATE INDEX ix_aliases_canonical ON canonical_entity_aliases (canonical_id)")

    op.execute(
        """
        CREATE TABLE documents (
            id uuid PRIMARY KEY,
            tenant_id text NOT NULL,
            title text NOT NULL,
            source_uri text,
            content_hash text NOT NULL,
            text text NOT NULL,
            created_at timestamptz NOT NULL DEFAULT now(),
            CONSTRAINT uq_documents_content UNIQUE (tenant_id, content_hash)
        )
        """
    )

    op.execute(
        """
        CREATE TABLE chunks (
            id uuid PRIMARY KEY,
            document_id uuid NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
            tenant_id text NOT NULL,
            chunk_index integer NOT NULL,
            text text NOT NULL,
            embedding vector(1536),
            metadata jsonb NOT NULL DEFAULT '{}'::jsonb,
            created_at timestamptz NOT NULL DEFAULT now(),
            CONSTRAINT uq_chunks_doc_index UNIQUE (document_id, chunk_index)
        )
        """
    )
    op.execute("CREATE INDEX ix_chunks_document ON chunks (document_id)")
    op.execute("CREATE INDEX ix_chunks_tenant ON chunks (tenant_id)")
    op.execute(
        "CREATE INDEX ix_chunks_embedding "
        "ON chunks USING hnsw (embedding vector_cosine_ops) "
        "WITH (m = 16, ef_construction = 64)"
    )

    op.execute(
        """
        CREATE TABLE chunk_entities (
            chunk_id uuid NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
            canonical_id uuid NOT NULL
                REFERENCES canonical_entities(id) ON DELETE CASCADE,
            CONSTRAINT pk_chunk_entities PRIMARY KEY (chunk_id, canonical_id)
        )
        """
    )
    op.execute("CREATE INDEX ix_chunk_entities_canonical ON chunk_entities (canonical_id)")

    op.execute(
        """
        CREATE TABLE edges (
            id uuid PRIMARY KEY,
            tenant_id text NOT NULL,
            src_id uuid NOT NULL REFERENCES canonical_entities(id) ON DELETE CASCADE,
            dst_id uuid NOT NULL REFERENCES canonical_entities(id) ON DELETE CASCADE,
            rel_type text NOT NULL,
            properties jsonb NOT NULL DEFAULT '{}'::jsonb,
            created_at timestamptz NOT NULL DEFAULT now(),
            CONSTRAINT uq_edges_identity UNIQUE (tenant_id, src_id, rel_type, dst_id),
            CONSTRAINT ck_edges_rel_type
                CHECK (rel_type IN ('DEPENDS_ON', 'GOVERNED_BY', 'CONTAINS', 'AFFECTS'))
        )
        """
    )
    op.execute("CREATE INDEX ix_edges_tenant_src ON edges (tenant_id, src_id)")
    op.execute("CREATE INDEX ix_edges_tenant_dst ON edges (tenant_id, dst_id)")

    op.execute(
        """
        CREATE TABLE outbox_events (
            id bigserial PRIMARY KEY,
            tenant_id text NOT NULL,
            aggregate_type text NOT NULL,
            aggregate_id uuid NOT NULL,
            event_type text NOT NULL,
            payload jsonb NOT NULL,
            status text NOT NULL DEFAULT 'pending',
            attempts integer NOT NULL DEFAULT 0,
            available_at timestamptz NOT NULL DEFAULT now(),
            last_error text,
            created_at timestamptz NOT NULL DEFAULT now(),
            processed_at timestamptz,
            CONSTRAINT ck_outbox_status
                CHECK (status IN ('pending', 'in_progress', 'done', 'dead'))
        )
        """
    )
    op.execute("CREATE INDEX ix_outbox_claim ON outbox_events (status, available_at, id)")
    op.execute("CREATE INDEX ix_outbox_tenant ON outbox_events (tenant_id)")

    op.execute(
        """
        CREATE TABLE tool_audit_log (
            id bigserial PRIMARY KEY,
            tenant_id text NOT NULL,
            caller_id text NOT NULL,
            tool text NOT NULL,
            payload_hash text NOT NULL,
            target_id text,
            severity text,
            summary text,
            status text NOT NULL DEFAULT 'completed',
            created_at timestamptz NOT NULL DEFAULT now()
        )
        """
    )
    op.execute("CREATE INDEX ix_audit_tenant_created ON tool_audit_log (tenant_id, created_at)")


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS tool_audit_log")
    op.execute("DROP TABLE IF EXISTS outbox_events")
    op.execute("DROP TABLE IF EXISTS edges")
    op.execute("DROP TABLE IF EXISTS chunk_entities")
    op.execute("DROP TABLE IF EXISTS chunks")
    op.execute("DROP TABLE IF EXISTS documents")
    op.execute("DROP TABLE IF EXISTS canonical_entity_aliases")
    op.execute("DROP TABLE IF EXISTS canonical_entities")
