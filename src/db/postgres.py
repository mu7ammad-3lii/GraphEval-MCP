"""PostgreSQL persistence (source of truth) and unit-of-work implementation."""

from __future__ import annotations

from collections.abc import Callable
from types import TracebackType
from typing import Any
from uuid import UUID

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

_ENTITY_COLUMNS = (
    "e.id, e.tenant_id, e.entity_type, e.canonical_name, e.normalized_name, "
    "e.needs_review, e.merged_into, e.lineage"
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


def _row_to_entity(row: Any) -> CanonicalEntity:
    return CanonicalEntity(
        id=row["id"],
        tenant_id=row["tenant_id"],
        entity_type=row["entity_type"],
        canonical_name=row["canonical_name"],
        normalized_name=row["normalized_name"],
        needs_review=row["needs_review"],
        merged_into=row["merged_into"],
        lineage=row["lineage"] or {},
    )


class PostgresEntityRepository:
    """Entity/alias persistence backed by a single open connection."""

    def __init__(self, connection: Connection[Any]) -> None:
        self._conn = connection

    def find_alias(
        self, tenant_id: str, entity_type: NodeLabel, normalized_name: str
    ) -> CanonicalEntity | None:
        query = (
            f"SELECT {_ENTITY_COLUMNS} "
            "FROM canonical_entity_aliases a "
            "JOIN canonical_entities e ON e.id = a.canonical_id "
            "WHERE a.tenant_id = %s AND a.entity_type = %s "
            "AND a.alias_normalized = %s AND e.merged_into IS NULL"
        )
        with self._conn.cursor() as cur:
            cur.execute(query, (tenant_id, entity_type, normalized_name))
            row = cur.fetchone()
        return _row_to_entity(row) if row else None

    def get_by_id(self, tenant_id: str, canonical_id: UUID) -> CanonicalEntity | None:
        query = f"SELECT {_ENTITY_COLUMNS} FROM canonical_entities e WHERE e.tenant_id = %s AND e.id = %s"
        with self._conn.cursor() as cur:
            cur.execute(query, (tenant_id, canonical_id))
            row = cur.fetchone()
        return _row_to_entity(row) if row else None

    def nearest(
        self,
        tenant_id: str,
        entity_type: NodeLabel,
        embedding: list[float],
        *,
        limit: int = 1,
    ) -> list[EntityMatch]:
        query = (
            "SELECT id, tenant_id, entity_type, canonical_name, normalized_name, "
            "needs_review, merged_into, lineage, "
            "1 - (embedding <=> %s) AS similarity "
            "FROM canonical_entities "
            "WHERE tenant_id = %s AND entity_type = %s "
            "AND merged_into IS NULL AND needs_review = false AND embedding IS NOT NULL "
            "ORDER BY embedding <=> %s LIMIT %s"
        )
        with self._conn.cursor() as cur:
            cur.execute(query, (embedding, tenant_id, entity_type, embedding, limit))
            rows = cur.fetchall()
        return [
            EntityMatch(
                entity=CanonicalEntity(
                    id=row["id"],
                    tenant_id=row["tenant_id"],
                    entity_type=row["entity_type"],
                    canonical_name=row["canonical_name"],
                    normalized_name=row["normalized_name"],
                    needs_review=row["needs_review"],
                    merged_into=row["merged_into"],
                    lineage=row["lineage"] or {},
                ),
                similarity=float(row["similarity"]),
            )
            for row in rows
        ]

    def insert_entity(self, entity: CanonicalEntity) -> None:
        query = (
            "INSERT INTO canonical_entities "
            "(id, tenant_id, entity_type, canonical_name, normalized_name, "
            "needs_review, merged_into, lineage, embedding) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s) "
            "ON CONFLICT (tenant_id, entity_type, normalized_name) DO NOTHING"
        )
        with self._conn.cursor() as cur:
            cur.execute(
                query,
                (
                    entity.id,
                    entity.tenant_id,
                    entity.entity_type,
                    entity.canonical_name,
                    entity.normalized_name,
                    entity.needs_review,
                    entity.merged_into,
                    Jsonb(entity.lineage),
                    entity.embedding,
                ),
            )

    def upsert_alias(
        self,
        tenant_id: str,
        entity_type: NodeLabel,
        alias_normalized: str,
        canonical_id: UUID,
    ) -> None:
        query = (
            "INSERT INTO canonical_entity_aliases "
            "(tenant_id, entity_type, alias_normalized, canonical_id) "
            "VALUES (%s, %s, %s, %s) "
            "ON CONFLICT (tenant_id, entity_type, alias_normalized) DO NOTHING"
        )
        with self._conn.cursor() as cur:
            cur.execute(query, (tenant_id, entity_type, alias_normalized, canonical_id))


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

    def document_exists(self, tenant_id: str, content_hash: str) -> bool:
        with self._require_conn().cursor() as cur:
            cur.execute(
                "SELECT 1 FROM documents WHERE tenant_id = %s AND content_hash = %s",
                (tenant_id, content_hash),
            )
            return cur.fetchone() is not None

    def insert_document(self, document: DocumentRecord) -> None:
        with self._require_conn().cursor() as cur:
            cur.execute(
                "INSERT INTO documents (id, tenant_id, title, source_uri, content_hash, text) "
                "VALUES (%s, %s, %s, %s, %s, %s) "
                "ON CONFLICT (tenant_id, content_hash) DO NOTHING",
                (
                    document.id,
                    document.tenant_id,
                    document.title,
                    document.source_uri,
                    document.content_hash,
                    document.text,
                ),
            )

    def insert_chunk(self, chunk: ChunkRecord) -> None:
        with self._require_conn().cursor() as cur:
            cur.execute(
                "INSERT INTO chunks (id, document_id, tenant_id, chunk_index, text, embedding, metadata) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s) ON CONFLICT (id) DO NOTHING",
                (
                    chunk.id,
                    chunk.document_id,
                    chunk.tenant_id,
                    chunk.chunk_index,
                    chunk.text,
                    chunk.embedding,
                    Jsonb(chunk.metadata),
                ),
            )

    def link_chunk_entity(self, chunk_id: UUID, canonical_id: UUID) -> None:
        with self._require_conn().cursor() as cur:
            cur.execute(
                "INSERT INTO chunk_entities (chunk_id, canonical_id) VALUES (%s, %s) "
                "ON CONFLICT DO NOTHING",
                (chunk_id, canonical_id),
            )

    def insert_edge(self, edge: EdgeRecord) -> None:
        with self._require_conn().cursor() as cur:
            cur.execute(
                "INSERT INTO edges (id, tenant_id, src_id, dst_id, rel_type, properties) "
                "VALUES (%s, %s, %s, %s, %s, %s) "
                "ON CONFLICT (tenant_id, src_id, rel_type, dst_id) DO NOTHING",
                (
                    edge.id,
                    edge.tenant_id,
                    edge.src_id,
                    edge.dst_id,
                    edge.rel_type,
                    Jsonb(edge.properties),
                ),
            )

    def enqueue_event(self, event: OutboxEvent) -> None:
        with self._require_conn().cursor() as cur:
            cur.execute(
                "INSERT INTO outbox_events "
                "(tenant_id, aggregate_type, aggregate_id, event_type, payload) "
                "VALUES (%s, %s, %s, %s, %s)",
                (
                    event.tenant_id,
                    event.aggregate_type,
                    event.aggregate_id,
                    event.event_type,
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
