"""Idempotent outbox projector: PostgreSQL (source of truth) -> Neo4j projection.

Events are claimed with ``SELECT ... FOR UPDATE SKIP LOCKED`` so multiple
workers can run safely. Neo4j writes use ``MERGE`` on the ``(tenant_id,
canonical_id)`` identity, making at-least-once delivery harmless. Failed events
are retried with exponential backoff and eventually parked as ``dead``.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from neo4j import Driver
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from src.config import Settings, get_settings
from src.db.postgres import create_pool
from src.ingestion.models import NODE_LABELS, RELATION_TYPES
from src.ingestion.neo4j_client import create_driver
from src.ingestion.outbox import EDGE_UPSERT, ENTITY_UPSERT

logger = logging.getLogger("grapheval.projector")

_CLAIM_SQL = """
SELECT id, tenant_id, aggregate_type, aggregate_id, event_type, payload, attempts
FROM outbox_events
WHERE status = 'pending' AND available_at <= now()
ORDER BY id
LIMIT %s
FOR UPDATE SKIP LOCKED
"""

_MARK_DONE_SQL = """
UPDATE outbox_events
SET status = 'done', processed_at = now(), last_error = NULL
WHERE id = %s
"""

_MARK_RETRY_SQL = """
UPDATE outbox_events
SET status = %s,
    attempts = %s,
    last_error = %s,
    available_at = now() + make_interval(secs => %s)
WHERE id = %s
"""

_LAG_SQL = """
SELECT COALESCE(
    EXTRACT(EPOCH FROM (now() - MIN(created_at)))::double precision, 0.0
) AS lag_seconds
FROM outbox_events
WHERE status = 'pending'
"""


def _entity_cypher(entity_type: str) -> str:
    if entity_type not in NODE_LABELS:
        raise ValueError(f"unsupported node label: {entity_type!r}")
    return (
        "MERGE (n:Canonical {tenant_id: $tenant_id, canonical_id: $canonical_id}) "
        f"SET n:{entity_type}, "
        "n.canonical_name = $canonical_name, "
        "n.normalized_name = $normalized_name, "
        "n.entity_type = $entity_type, "
        "n.needs_review = $needs_review"
    )


def _edge_cypher(rel_type: str) -> str:
    if rel_type not in RELATION_TYPES:
        raise ValueError(f"unsupported relationship type: {rel_type!r}")
    return (
        "MATCH (a:Canonical {tenant_id: $tenant_id, canonical_id: $src_id}) "
        "MATCH (b:Canonical {tenant_id: $tenant_id, canonical_id: $dst_id}) "
        f"MERGE (a)-[r:{rel_type}]->(b) "
        "SET r.tenant_id = $tenant_id, r += $properties"
    )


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
        """Claim and process one batch. Returns the number of done events."""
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
                    attempts = int(event["attempts"]) + 1
                    status = (
                        "dead" if attempts >= self._settings.projector_max_attempts else "pending"
                    )
                    backoff = min(2**attempts, 300)
                    logger.warning(
                        "outbox event %s failed (attempt %s): %s",
                        event["id"],
                        attempts,
                        exc,
                    )
                    cur.execute(
                        _MARK_RETRY_SQL,
                        (status, attempts, str(exc)[:1000], backoff, event["id"]),
                    )
                else:
                    cur.execute(_MARK_DONE_SQL, (event["id"],))
                    processed += 1
        return processed

    def lag_seconds(self) -> float:
        """Return the age of the oldest unprocessed outbox event."""
        with self._pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            cur.execute(_LAG_SQL)
            row = cur.fetchone()
        return float(row["lag_seconds"]) if row else 0.0

    def _apply(self, event: Any) -> None:
        event_type = event["event_type"]
        payload: dict[str, Any] = event["payload"]
        if event_type == ENTITY_UPSERT:
            cypher = _entity_cypher(payload["entity_type"])
        elif event_type == EDGE_UPSERT:
            cypher = _edge_cypher(payload["rel_type"])
            payload = {**payload, "properties": payload.get("properties") or {}}
        else:  # pragma: no cover - defensive
            raise ValueError(f"unknown event_type: {event_type!r}")

        with self._driver.session(database=self._settings.neo4j_database) as session:
            session.run(cypher, **payload).consume()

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
