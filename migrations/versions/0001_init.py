"""Initial v3 schema: entities, aliases, documents, chunks, edges, outbox, audit.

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
            canonical_id uuid PRIMARY KEY,
            tenant_id uuid NOT NULL,
            entity_type text NOT NULL,
            canonical_name text NOT NULL,
            normalized_name text NOT NULL,
            name_embedding vector(1536) NOT NULL,
            metadata jsonb NOT NULL DEFAULT '{}'::jsonb,
            needs_review boolean NOT NULL DEFAULT false,
            merge_parent_id uuid REFERENCES canonical_entities(canonical_id),
            created_at timestamptz NOT NULL DEFAULT now(),
            CONSTRAINT uq_canonical_entities_identity
                UNIQUE (tenant_id, entity_type, normalized_name),
            CONSTRAINT ck_canonical_entities_type
                CHECK (entity_type IN ('Entity', 'Component', 'Policy', 'Record'))
        )
        """
    )
    op.execute(
        "CREATE INDEX idx_entities_tenant_type ON canonical_entities (tenant_id, entity_type)"
    )
    op.execute(
        "CREATE INDEX idx_entities_hnsw "
        "ON canonical_entities USING hnsw (name_embedding vector_cosine_ops) "
        "WITH (m = 16, ef_construction = 64)"
    )

    op.execute(
        """
        CREATE TABLE canonical_entity_aliases (
            tenant_id uuid NOT NULL,
            entity_type text NOT NULL,
            normalized_alias text NOT NULL,
            canonical_id uuid NOT NULL
                REFERENCES canonical_entities(canonical_id) ON DELETE CASCADE,
            confidence real NOT NULL,
            source text NOT NULL,
            created_at timestamptz NOT NULL DEFAULT now(),
            CONSTRAINT pk_canonical_entity_aliases
                PRIMARY KEY (tenant_id, entity_type, normalized_alias),
            CONSTRAINT ck_alias_source
                CHECK (source IN ('exact', 'ann_auto', 'human_approved'))
        )
        """
    )
    op.execute("CREATE INDEX idx_aliases_canonical ON canonical_entity_aliases (canonical_id)")

    op.execute(
        """
        CREATE TABLE documents (
            tenant_id uuid NOT NULL,
            document_id text NOT NULL,
            doc_version integer NOT NULL,
            title text NOT NULL,
            source_uri text,
            content_hash text NOT NULL,
            text text NOT NULL,
            created_at timestamptz NOT NULL DEFAULT now(),
            CONSTRAINT pk_documents PRIMARY KEY (tenant_id, document_id, doc_version)
        )
        """
    )

    op.execute(
        """
        CREATE TABLE document_chunks (
            chunk_id uuid PRIMARY KEY,
            tenant_id uuid NOT NULL,
            document_id text NOT NULL,
            doc_version integer NOT NULL,
            chunk_index integer NOT NULL,
            content text NOT NULL,
            content_hash text NOT NULL,
            embedding vector(1536) NOT NULL,
            metadata jsonb NOT NULL DEFAULT '{}'::jsonb,
            created_at timestamptz NOT NULL DEFAULT now(),
            CONSTRAINT uq_chunks_doc_index
                UNIQUE (tenant_id, document_id, doc_version, chunk_index),
            CONSTRAINT fk_chunks_document
                FOREIGN KEY (tenant_id, document_id, doc_version)
                REFERENCES documents (tenant_id, document_id, doc_version)
                ON DELETE CASCADE
        )
        """
    )
    op.execute("CREATE INDEX idx_chunks_document ON document_chunks (tenant_id, document_id)")
    op.execute(
        "CREATE INDEX idx_chunks_hash ON document_chunks (tenant_id, document_id, content_hash)"
    )
    op.execute(
        "CREATE INDEX idx_chunks_hnsw "
        "ON document_chunks USING hnsw (embedding vector_cosine_ops) "
        "WITH (m = 16, ef_construction = 64)"
    )

    op.execute(
        """
        CREATE TABLE canonical_edges (
            edge_id uuid PRIMARY KEY,
            tenant_id uuid NOT NULL,
            source_id uuid NOT NULL
                REFERENCES canonical_entities(canonical_id) ON DELETE CASCADE,
            target_id uuid NOT NULL
                REFERENCES canonical_entities(canonical_id) ON DELETE CASCADE,
            relation_type text NOT NULL,
            evidence_chunk_id uuid NOT NULL
                REFERENCES document_chunks(chunk_id) ON DELETE CASCADE,
            weight real NOT NULL DEFAULT 1.0,
            properties jsonb NOT NULL DEFAULT '{}'::jsonb,
            created_at timestamptz NOT NULL DEFAULT now(),
            CONSTRAINT uq_edges_identity
                UNIQUE (tenant_id, source_id, target_id, relation_type),
            CONSTRAINT ck_edges_rel_type
                CHECK (relation_type IN ('DEPENDS_ON', 'GOVERNED_BY', 'CONTAINS', 'AFFECTS'))
        )
        """
    )
    op.execute("CREATE INDEX idx_edges_tenant_src ON canonical_edges (tenant_id, source_id)")
    op.execute("CREATE INDEX idx_edges_tenant_dst ON canonical_edges (tenant_id, target_id)")

    op.execute(
        """
        CREATE TABLE outbox_events (
            event_id bigserial PRIMARY KEY,
            tenant_id uuid NOT NULL,
            aggregate_type text NOT NULL,
            aggregate_id uuid NOT NULL,
            operation text NOT NULL,
            payload jsonb NOT NULL,
            status text NOT NULL DEFAULT 'PENDING',
            retry_count integer NOT NULL DEFAULT 0,
            next_retry_at timestamptz NOT NULL DEFAULT now(),
            last_error text,
            created_at timestamptz NOT NULL DEFAULT now(),
            synced_at timestamptz,
            CONSTRAINT ck_outbox_aggregate
                CHECK (aggregate_type IN ('ENTITY', 'EDGE')),
            CONSTRAINT ck_outbox_operation
                CHECK (operation IN ('UPSERT', 'DELETE')),
            CONSTRAINT ck_outbox_status
                CHECK (status IN ('PENDING', 'SYNCED', 'DEAD_LETTER'))
        )
        """
    )
    op.execute(
        "CREATE INDEX idx_outbox_pending ON outbox_events (status, event_id) "
        "WHERE status = 'PENDING'"
    )
    op.execute("CREATE INDEX idx_outbox_tenant ON outbox_events (tenant_id)")

    op.execute(
        """
        CREATE TABLE tool_audit_log (
            audit_id uuid PRIMARY KEY,
            tenant_id uuid NOT NULL,
            caller_id text NOT NULL,
            tool_name text NOT NULL,
            idempotency_key text,
            payload_hash text NOT NULL,
            decision_outcome text,
            risk_score real,
            reason_codes jsonb NOT NULL DEFAULT '[]'::jsonb,
            response_body jsonb NOT NULL,
            created_at timestamptz NOT NULL DEFAULT now()
        )
        """
    )
    op.execute("CREATE INDEX idx_audit_tenant_created ON tool_audit_log (tenant_id, created_at)")


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS tool_audit_log")
    op.execute("DROP TABLE IF EXISTS outbox_events")
    op.execute("DROP TABLE IF EXISTS canonical_edges")
    op.execute("DROP TABLE IF EXISTS document_chunks")
    op.execute("DROP TABLE IF EXISTS documents")
    op.execute("DROP TABLE IF EXISTS canonical_entity_aliases")
    op.execute("DROP TABLE IF EXISTS canonical_entities")
