"""PostgreSQL persistence (source of truth) and unit-of-work implementation (v3)."""

from __future__ import annotations

from collections.abc import Callable
from types import TracebackType
from typing import Any
from uuid import UUID

from pgvector import Vector
from pgvector.psycopg import register_vector
from psycopg import Connection
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from src.config import Settings
from src.ingestion.models import (
    CanonicalEntity,
    ChunkRecord,
    DocumentRecord,
    EdgeRecord,
    EntityMatch,
    NodeLabel,
    OutboxEvent,
)
from src.ingestion.uow import UnitOfWork

ENTITY_COLUMNS = (
    "e.canonical_id, e.tenant_id, e.entity_type, e.canonical_name, e.normalized_name, "
    "e.needs_review, e.merge_parent_id, e.metadata"
)


def _configure(connection: Connection[Any]) -> None:
    connection.row_factory = dict_row
    register_vector(connection)


def create_pool(settings: Settings) -> ConnectionPool:
    """Create a ready-to-use psycopg connection pool."""
    return ConnectionPool(
        conninfo=settings.database_url,
        min_size=settings.postgres_pool_min_size,
        max_size=settings.postgres_pool_max_size,
        configure=_configure,
        open=True,
    )


def row_to_entity(row: Any) -> CanonicalEntity:
    return CanonicalEntity(
        canonical_id=row["canonical_id"],
        tenant_id=row["tenant_id"],
        entity_type=row["entity_type"],
        canonical_name=row["canonical_name"],
        normalized_name=row["normalized_name"],
        name_embedding=None,
        metadata=row["metadata"] or {},
        needs_review=row["needs_review"],
        merge_parent_id=row["merge_parent_id"],
    )


def row_to_edge(row: Any) -> EdgeRecord:
    return EdgeRecord(
        edge_id=row["edge_id"],
        tenant_id=row["tenant_id"],
        document_id=row["document_id"],
        doc_version=int(row["doc_version"]),
        source_id=row["source_id"],
        target_id=row["target_id"],
        relation_type=row["relation_type"],
        evidence_chunk_id=row["evidence_chunk_id"],
        weight=float(row["weight"]),
        properties=row["properties"] or {},
    )


class PostgresEntityRepository:
    """Entity/alias persistence backed by a single open connection."""

    def __init__(self, connection: Connection[Any]) -> None:
        self._conn = connection

    def find_alias(
        self, tenant_id: UUID, entity_type: NodeLabel, normalized_name: str
    ) -> CanonicalEntity | None:
        query = (
            f"SELECT {ENTITY_COLUMNS} "
            "FROM canonical_entity_aliases a "
            "JOIN canonical_entities e ON e.canonical_id = a.canonical_id "
            "WHERE a.tenant_id = %s AND a.entity_type = %s AND a.normalized_alias = %s"
        )
        with self._conn.cursor() as cur:
            cur.execute(query, (tenant_id, entity_type, normalized_name))
            row = cur.fetchone()
        return row_to_entity(row) if row else None

    def get_by_id(self, tenant_id: UUID, canonical_id: UUID) -> CanonicalEntity | None:
        query = (
            f"SELECT {ENTITY_COLUMNS} FROM canonical_entities e "
            "WHERE e.tenant_id = %s AND e.canonical_id = %s"
        )
        with self._conn.cursor() as cur:
            cur.execute(query, (tenant_id, canonical_id))
            row = cur.fetchone()
        return row_to_entity(row) if row else None

    def nearest(
        self,
        tenant_id: UUID,
        entity_type: NodeLabel,
        embedding: list[float],
        *,
        limit: int = 1,
    ) -> list[EntityMatch]:
        query = (
            "SELECT canonical_id, tenant_id, entity_type, canonical_name, normalized_name, "
            "needs_review, merge_parent_id, metadata, "
            "1 - (name_embedding <=> %s) AS similarity "
            "FROM canonical_entities "
            "WHERE tenant_id = %s AND entity_type = %s "
            "AND needs_review = false AND merge_parent_id IS NULL "
            "ORDER BY name_embedding <=> %s LIMIT %s"
        )
        with self._conn.cursor() as cur:
            vector = Vector(embedding)
            cur.execute(query, (vector, tenant_id, entity_type, vector, limit))
            rows = cur.fetchall()
        return [
            EntityMatch(
                entity=CanonicalEntity(
                    canonical_id=row["canonical_id"],
                    tenant_id=row["tenant_id"],
                    entity_type=row["entity_type"],
                    canonical_name=row["canonical_name"],
                    normalized_name=row["normalized_name"],
                    name_embedding=None,
                    metadata=row["metadata"] or {},
                    needs_review=row["needs_review"],
                    merge_parent_id=row["merge_parent_id"],
                ),
                similarity=float(row["similarity"]),
            )
            for row in rows
        ]

    def insert_entity(self, entity: CanonicalEntity) -> None:
        query = (
            "INSERT INTO canonical_entities "
            "(canonical_id, tenant_id, entity_type, canonical_name, normalized_name, "
            "name_embedding, metadata, needs_review, merge_parent_id) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s) "
            "ON CONFLICT (tenant_id, entity_type, normalized_name) DO NOTHING"
        )
        with self._conn.cursor() as cur:
            cur.execute(
                query,
                (
                    entity.canonical_id,
                    entity.tenant_id,
                    entity.entity_type,
                    entity.canonical_name,
                    entity.normalized_name,
                    Vector(entity.name_embedding) if entity.name_embedding is not None else None,
                    Jsonb(entity.metadata),
                    entity.needs_review,
                    entity.merge_parent_id,
                ),
            )

    def upsert_alias(
        self,
        tenant_id: UUID,
        entity_type: NodeLabel,
        alias_normalized: str,
        canonical_id: UUID,
        *,
        confidence: float,
        source: str,
    ) -> None:
        query = (
            "INSERT INTO canonical_entity_aliases "
            "(tenant_id, entity_type, normalized_alias, canonical_id, confidence, source) "
            "VALUES (%s, %s, %s, %s, %s, %s) "
            "ON CONFLICT (tenant_id, entity_type, normalized_alias) DO NOTHING"
        )
        with self._conn.cursor() as cur:
            cur.execute(
                query,
                (tenant_id, entity_type, alias_normalized, canonical_id, confidence, source),
            )


class PostgresUnitOfWork:
    """One ACID transaction over a pooled connection."""

    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool
        self._connection_cm: Any = None
        self._conn: Connection[Any] | None = None
        self._entities: PostgresEntityRepository | None = None
        self._committed = False

    @property
    def entities(self) -> PostgresEntityRepository:
        if self._entities is None:  # pragma: no cover - guarded by __enter__
            raise RuntimeError("unit of work is not active")
        return self._entities

    def __enter__(self) -> PostgresUnitOfWork:
        self._connection_cm = self._pool.connection()
        self._conn = self._connection_cm.__enter__()
        self._entities = PostgresEntityRepository(self._conn)
        self._committed = False
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> bool | None:
        self._connection_cm.__exit__(exc_type, exc, tb)
        self._connection_cm = None
        self._conn = None
        self._entities = None
        return None

    def _require_conn(self) -> Connection[Any]:
        if self._conn is None:
            raise RuntimeError("unit of work is not active")
        return self._conn

    def document_version_exists(self, tenant_id: UUID, document_id: str, doc_version: int) -> bool:
        with self._require_conn().cursor() as cur:
            cur.execute(
                "SELECT 1 FROM documents "
                "WHERE tenant_id = %s AND document_id = %s AND doc_version = %s",
                (tenant_id, document_id, doc_version),
            )
            return cur.fetchone() is not None

    def latest_document_version(self, tenant_id: UUID, document_id: str) -> int:
        with self._require_conn().cursor() as cur:
            cur.execute(
                "SELECT COALESCE(MAX(doc_version), 0) AS version FROM documents "
                "WHERE tenant_id = %s AND document_id = %s",
                (tenant_id, document_id),
            )
            row = cur.fetchone()
        return int(row["version"]) if row is not None else 0

    def insert_document(self, document: DocumentRecord) -> None:
        with self._require_conn().cursor() as cur:
            cur.execute(
                "INSERT INTO documents "
                "(tenant_id, document_id, doc_version, title, source_uri, content_hash, text) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING",
                (
                    document.tenant_id,
                    document.document_id,
                    document.doc_version,
                    document.title,
                    document.source_uri,
                    document.content_hash,
                    document.text,
                ),
            )

    def insert_chunk(self, chunk: ChunkRecord) -> None:
        with self._require_conn().cursor() as cur:
            cur.execute(
                "INSERT INTO document_chunks "
                "(chunk_id, tenant_id, document_id, doc_version, chunk_index, content, "
                "content_hash, embedding, metadata) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s) ON CONFLICT (chunk_id) DO NOTHING",
                (
                    chunk.chunk_id,
                    chunk.tenant_id,
                    chunk.document_id,
                    chunk.doc_version,
                    chunk.chunk_index,
                    chunk.content,
                    chunk.content_hash,
                    Vector(chunk.embedding),
                    Jsonb(chunk.metadata),
                ),
            )

    def find_chunk_embedding(
        self, tenant_id: UUID, document_id: str, content_hash: str
    ) -> list[float] | None:
        with self._require_conn().cursor() as cur:
            cur.execute(
                "SELECT embedding FROM document_chunks "
                "WHERE tenant_id = %s AND document_id = %s AND content_hash = %s "
                "ORDER BY doc_version DESC LIMIT 1",
                (tenant_id, document_id, content_hash),
            )
            row = cur.fetchone()
        if row is None or row["embedding"] is None:
            return None
        value = row["embedding"]
        return value.to_list() if hasattr(value, "to_list") else [float(item) for item in value]

    def list_document_edges(self, tenant_id: UUID, document_id: str) -> list[EdgeRecord]:
        with self._require_conn().cursor() as cur:
            cur.execute(
                "SELECT edge_id, tenant_id, document_id, doc_version, source_id, target_id, "
                "relation_type, evidence_chunk_id, weight, properties "
                "FROM canonical_edges WHERE tenant_id = %s AND document_id = %s "
                "ORDER BY edge_id",
                (tenant_id, document_id),
            )
            rows = cur.fetchall()
        return [row_to_edge(row) for row in rows]

    def insert_edge(self, edge: EdgeRecord) -> bool:
        with self._require_conn().cursor() as cur:
            cur.execute(
                "INSERT INTO canonical_edges "
                "(edge_id, tenant_id, document_id, doc_version, source_id, target_id, "
                "relation_type, evidence_chunk_id, weight, properties) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s) "
                "ON CONFLICT (tenant_id, source_id, target_id, relation_type) DO UPDATE SET "
                "edge_id = EXCLUDED.edge_id, "
                "document_id = EXCLUDED.document_id, "
                "doc_version = EXCLUDED.doc_version, "
                "evidence_chunk_id = EXCLUDED.evidence_chunk_id, "
                "weight = EXCLUDED.weight, "
                "properties = EXCLUDED.properties "
                "WHERE canonical_edges.document_id = EXCLUDED.document_id "
                "AND canonical_edges.doc_version < EXCLUDED.doc_version "
                "RETURNING edge_id",
                (
                    edge.edge_id,
                    edge.tenant_id,
                    edge.document_id,
                    edge.doc_version,
                    edge.source_id,
                    edge.target_id,
                    edge.relation_type,
                    edge.evidence_chunk_id,
                    edge.weight,
                    Jsonb(edge.properties),
                ),
            )
            return cur.fetchone() is not None

    def delete_edge(self, tenant_id: UUID, edge_id: UUID) -> bool:
        with self._require_conn().cursor() as cur:
            cur.execute(
                "DELETE FROM canonical_edges WHERE tenant_id = %s AND edge_id = %s",
                (tenant_id, edge_id),
            )
            return cur.rowcount > 0

    def enqueue_event(self, event: OutboxEvent) -> None:
        with self._require_conn().cursor() as cur:
            cur.execute(
                "INSERT INTO outbox_events "
                "(tenant_id, aggregate_type, aggregate_id, operation, payload) "
                "VALUES (%s, %s, %s, %s, %s)",
                (
                    event.tenant_id,
                    event.aggregate_type,
                    event.aggregate_id,
                    event.operation,
                    Jsonb(event.payload),
                ),
            )

    def commit(self) -> None:
        self._require_conn().commit()
        self._committed = True

    def rollback(self) -> None:
        self._require_conn().rollback()


def make_uow_factory(pool: ConnectionPool) -> Callable[[], UnitOfWork]:
    """Return a factory compatible with the pipeline's ``UnitOfWorkFactory``."""

    def factory() -> UnitOfWork:
        return PostgresUnitOfWork(pool)

    return factory
