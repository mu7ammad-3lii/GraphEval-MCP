"""Read-only PostgreSQL entity directory for query-time linking."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from pgvector import Vector
from psycopg_pool import ConnectionPool

from src.db.postgres import ENTITY_COLUMNS, row_to_entity
from src.ingestion.models import CanonicalEntity, EntityMatch


class PostgresEntityDirectory:
    """Tenant-scoped, read-only entity/alias lookups."""

    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool

    def find_by_text(
        self, tenant_id: UUID, normalized_query: str, *, limit: int = 10
    ) -> list[CanonicalEntity]:
        query = (
            f"SELECT {ENTITY_COLUMNS} FROM canonical_entities e "
            "WHERE e.tenant_id = %s "
            "AND e.needs_review = false AND e.merge_parent_id IS NULL "
            "AND ("
            "  strpos(%s, e.normalized_name) > 0 "
            "  OR EXISTS ("
            "    SELECT 1 FROM canonical_entity_aliases a "
            "    WHERE a.tenant_id = e.tenant_id AND a.canonical_id = e.canonical_id "
            "    AND strpos(%s, a.normalized_alias) > 0"
            "  )"
            ") "
            "ORDER BY length(e.normalized_name) DESC, e.canonical_name "
            "LIMIT %s"
        )
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(query, (tenant_id, normalized_query, normalized_query, limit))
            rows = cur.fetchall()
        return [row_to_entity(row) for row in rows]

    def nearest(
        self,
        tenant_id: UUID,
        embedding: list[float],
        *,
        min_similarity: float,
        limit: int = 10,
    ) -> list[EntityMatch]:
        query = (
            f"SELECT {ENTITY_COLUMNS}, "
            "1 - (e.name_embedding <=> %s) AS similarity "
            "FROM canonical_entities e "
            "WHERE e.tenant_id = %s "
            "AND e.needs_review = false AND e.merge_parent_id IS NULL "
            "AND e.name_embedding IS NOT NULL "
            "AND 1 - (e.name_embedding <=> %s) >= %s "
            "ORDER BY e.name_embedding <=> %s "
            "LIMIT %s"
        )
        vector = Vector(embedding)
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                query,
                (vector, tenant_id, vector, min_similarity, vector, limit),
            )
            rows = cur.fetchall()
        return [_match_from_row(row) for row in rows]


def _match_from_row(row: Any) -> EntityMatch:
    return EntityMatch(entity=row_to_entity(row), similarity=float(row["similarity"]))
