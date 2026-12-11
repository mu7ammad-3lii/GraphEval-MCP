"""Read-only pgvector chunk search over the latest document versions."""

from __future__ import annotations

from typing import Any
from uuid import UUID

from pgvector import Vector
from psycopg_pool import ConnectionPool

from src.retrieval.models import ChunkHit

_LATEST_SQL = """
WITH latest AS (
    SELECT document_id, max(doc_version) AS doc_version
    FROM documents
    WHERE tenant_id = %s
    GROUP BY document_id
)
SELECT c.chunk_id,
       c.document_id,
       c.doc_version,
       c.chunk_index,
       c.content,
       c.metadata,
       1 - (c.embedding <=> %s) AS similarity
FROM document_chunks c
JOIN latest l
  ON l.document_id = c.document_id AND l.doc_version = c.doc_version
WHERE c.tenant_id = %s
ORDER BY c.embedding <=> %s
LIMIT %s
"""


class PostgresVectorStore:
    """Top-k semantic chunk retrieval scoped to one tenant."""

    def __init__(self, pool: ConnectionPool) -> None:
        self._pool = pool

    def search(self, tenant_id: UUID, embedding: list[float], *, top_k: int = 10) -> list[ChunkHit]:
        vector = Vector(embedding)
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(_LATEST_SQL, (tenant_id, vector, tenant_id, vector, top_k))
            rows = cur.fetchall()
        return [_chunk_from_row(row) for row in rows]

    def fetch_by_ids(self, tenant_id: UUID, chunk_ids: list[UUID]) -> list[ChunkHit]:
        """Fetch chunks by id for a targeted re-retrieval loop."""
        if not chunk_ids:
            return []
        query = (
            "SELECT chunk_id, document_id, doc_version, chunk_index, content, metadata, "
            "0.0 AS similarity "
            "FROM document_chunks WHERE tenant_id = %s AND chunk_id = ANY(%s)"
        )
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(query, (tenant_id, chunk_ids))
            rows = cur.fetchall()
        return [_chunk_from_row(row) for row in rows]


def _chunk_from_row(row: Any) -> ChunkHit:
    return ChunkHit(
        chunk_id=row["chunk_id"],
        document_id=row["document_id"],
        doc_version=row["doc_version"],
        chunk_index=row["chunk_index"],
        content=row["content"],
        similarity=float(row["similarity"]),
        metadata=row["metadata"] or {},
    )
