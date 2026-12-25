"""Idempotent outbox projector: PostgreSQL (source of truth) -> Neo4j projection.

Events are claimed with ``SELECT ... FOR UPDATE SKIP LOCKED`` so multiple
workers can run safely. Neo4j writes use ``MERGE`` on the ``(tenant_id,
canonical_id)`` identity, making at-least-once delivery harmless. Failed events
are retried with exponential backoff and eventually parked as ``DEAD_LETTER``.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

from neo4j import Driver
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from src.config import Settings, get_settings
from src.db.postgres import create_pool
from src.ingestion.models import RELATION_TYPES
from src.ingestion.neo4j_client import create_driver

logger = logging.getLogger("grapheval.projector")

_CLAIM_SQL = """
SELECT event_id, tenant_id, aggregate_type, aggregate_id, operation, payload, retry_count
FROM outbox_events
WHERE status = 'PENDING' AND next_retry_at <= now()
ORDER BY event_id
LIMIT %s
FOR UPDATE SKIP LOCKED
"""

_MARK_SYNCED_SQL = """
UPDATE outbox_events
SET status = 'SYNCED', synced_at = now(), last_error = NULL
WHERE event_id = %s
"""

_MARK_RETRY_SQL = """
UPDATE outbox_events
SET status = %s,
    retry_count = %s,
    last_error = %s,
    next_retry_at = now() + make_interval(secs => %s)
WHERE event_id = %s
"""

_LAG_SQL = """
SELECT COALESCE(
    EXTRACT(EPOCH FROM (now() - MIN(created_at)))::double precision, 0.0
) AS lag_seconds
FROM outbox_events
WHERE status = 'PENDING'
"""

_ENTITY_UPSERT = (
    "MERGE (n:OntologyNode {tenant_id: $tenant_id, canonical_id: $canonical_id}) "
    "SET n.entity_type = $entity_type, "
    "n.canonical_name = $canonical_name, "
    "n.normalized_name = $normalized_name, "
    "n.needs_review = $needs_review, "
    "n.metadata_json = $metadata_json"
)

_ENTITY_DELETE = (
    "MATCH (n:OntologyNode {tenant_id: $tenant_id, canonical_id: $canonical_id}) DETACH DELETE n"
)


def _edge_upsert(relation_type: str) -> str:
    if relation_type not in RELATION_TYPES:
        raise ValueError(f"unsupported relationship type: {relation_type!r}")
    return (
        "MATCH (a:OntologyNode {tenant_id: $tenant_id, canonical_id: $source_id}) "
        "MATCH (b:OntologyNode {tenant_id: $tenant_id, canonical_id: $target_id}) "
        f"MERGE (a)-[r:{relation_type}]->(b) "
        "SET r.tenant_id = $tenant_id, r.edge_id = $edge_id, "
        "r.document_id = $document_id, r.doc_version = $doc_version, "
        "r.evidence_chunk_id = $evidence_chunk_id, "
        "r.weight = $weight, r.properties_json = $properties_json"
    )


def _edge_delete(relation_type: str) -> str:
    if relation_type not in RELATION_TYPES:
        raise ValueError(f"unsupported relationship type: {relation_type!r}")
    return f"MATCH ()-[r:{relation_type} {{tenant_id: $tenant_id, edge_id: $edge_id}}]->() DELETE r"


class Projector:
    """Consumes outbox events and applies them to Neo4j."""

    def __init__(
        self,
        *,
        pool: ConnectionPool,
        driver: Driver,
        settings: Settings,
    ) -> None:
        self._pool = pool
        self._driver = driver
        self._settings = settings

    def run_once(self) -> int:
        """Claim and process one batch. Returns the number of synced events."""
        processed = 0
        with (
            self._pool.connection() as conn,
            conn.transaction(),
            conn.cursor(row_factory=dict_row) as cur,
        ):
            cur.execute(_CLAIM_SQL, (self._settings.projector_batch_size,))
            events = cur.fetchall()
            if not events:
                return 0

            for event in events:
                try:
                    self._apply(event)
                except Exception as exc:
                    retry_count = int(event["retry_count"]) + 1
                    status = (
                        "DEAD_LETTER"
                        if retry_count >= self._settings.projector_max_retries
                        else "PENDING"
                    )
                    backoff = min(2**retry_count, 300)
                    logger.warning(
                        "outbox event %s failed (attempt %s): %s",
                        event["event_id"],
                        retry_count,
                        exc,
                    )
                    cur.execute(
                        _MARK_RETRY_SQL,
                        (status, retry_count, str(exc)[:1000], backoff, event["event_id"]),
                    )
                else:
                    cur.execute(_MARK_SYNCED_SQL, (event["event_id"],))
                    processed += 1
        return processed

    def lag_seconds(self) -> float:
        """Return the age of the oldest unprocessed outbox event."""
        with self._pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            cur.execute(_LAG_SQL)
            row = cur.fetchone()
        return float(row["lag_seconds"]) if row else 0.0

    def _apply(self, event: Any) -> None:
        aggregate_type = event["aggregate_type"]
        operation = event["operation"]
        payload: dict[str, Any] = event["payload"]

        if aggregate_type == "ENTITY":
            if operation == "UPSERT":
                cypher = _ENTITY_UPSERT
                params = {
                    "tenant_id": payload["tenant_id"],
                    "canonical_id": payload["canonical_id"],
                    "entity_type": payload["entity_type"],
                    "canonical_name": payload["canonical_name"],
                    "normalized_name": payload["normalized_name"],
                    "needs_review": payload["needs_review"],
                    "metadata_json": json.dumps(payload.get("metadata") or {}),
                }
            elif operation == "DELETE":
                cypher = _ENTITY_DELETE
                params = {
                    "tenant_id": payload["tenant_id"],
                    "canonical_id": payload["canonical_id"],
                }
            else:  # pragma: no cover - defensive
                raise ValueError(f"unsupported operation: {operation!r}")
        elif aggregate_type == "EDGE":
            relation_type = payload["relation_type"]
            if relation_type not in RELATION_TYPES:
                raise ValueError(f"unsupported relationship type: {relation_type!r}")
            if operation == "UPSERT":
                cypher = _edge_upsert(relation_type)
                params = {
                    "tenant_id": payload["tenant_id"],
                    "source_id": payload["source_id"],
                    "target_id": payload["target_id"],
                    "edge_id": payload["edge_id"],
                    "document_id": payload.get("document_id", ""),
                    "doc_version": payload.get("doc_version", 0),
                    "evidence_chunk_id": payload.get("evidence_chunk_id"),
                    "weight": payload.get("weight", 1.0),
                    "properties_json": json.dumps(payload.get("properties") or {}),
                }
            elif operation == "DELETE":
                cypher = _edge_delete(relation_type)
                params = {
                    "tenant_id": payload["tenant_id"],
                    "edge_id": payload["edge_id"],
                }
            else:  # pragma: no cover - defensive
                raise ValueError(f"unsupported operation: {operation!r}")
        else:  # pragma: no cover - defensive
            raise ValueError(f"unsupported aggregate_type: {aggregate_type!r}")

        with self._driver.session(database=self._settings.neo4j_database) as session:
            session.run(cypher, **params).consume()

    def run_forever(self) -> None:  # pragma: no cover - loop
        logger.info("projector started")
        try:
            while True:
                processed = self.run_once()
                if processed == 0:
                    time.sleep(self._settings.projector_poll_interval_seconds)
        except KeyboardInterrupt:
            logger.info("projector stopped")


def main() -> None:  # pragma: no cover - entrypoint
    logging.basicConfig(level=logging.INFO)
    settings = get_settings()
    pool = create_pool(settings)
    driver = create_driver(settings)
    try:
        Projector(pool=pool, driver=driver, settings=settings).run_forever()
    finally:
        driver.close()
        pool.close()


if __name__ == "__main__":
    main()
