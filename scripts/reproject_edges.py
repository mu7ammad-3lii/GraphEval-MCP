"""Re-enqueue EDGE UPSERT events so Neo4j relationships gain evidence_chunk_id.

Usage::

    uv run python scripts/reproject_edges.py [--tenant <uuid>]

Run the projector afterwards (``make project``) to apply the events.
"""

from __future__ import annotations

import argparse
from uuid import UUID

from psycopg.rows import dict_row
from src.config import get_settings
from src.db.postgres import create_pool, make_uow_factory
from src.ingestion.models import EdgeRecord
from src.ingestion.outbox import edge_event


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tenant", type=UUID, default=None)
    args = parser.parse_args()

    settings = get_settings()
    pool = create_pool(settings)
    try:
        with pool.connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            if args.tenant is None:
                cur.execute(
                    "SELECT edge_id, tenant_id, document_id, doc_version, source_id, target_id, "
                    "relation_type, evidence_chunk_id, weight, properties FROM canonical_edges"
                )
            else:
                cur.execute(
                    "SELECT edge_id, tenant_id, document_id, doc_version, source_id, target_id, "
                    "relation_type, evidence_chunk_id, weight, properties FROM canonical_edges "
                    "WHERE tenant_id = %s",
                    (args.tenant,),
                )
            rows = cur.fetchall()

        uow_factory = make_uow_factory(pool)
        with uow_factory() as uow:
            for row in rows:
                edge = EdgeRecord(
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
                uow.enqueue_event(edge_event(edge))
            uow.commit()
        print(f"enqueued {len(rows)} edge UPSERT events; run the projector to apply them")
    finally:
        pool.close()


if __name__ == "__main__":
    main()
