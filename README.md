# GraphEval-MCP

Hybrid GraphRAG, deterministic tooling & agent evaluation engine.

`GraphEval-MCP` combines **Hybrid GraphRAG** (Neo4j knowledge-graph projection +
`pgvector` semantic search), an **MCP server** with atomic safety guardrails, a
**decision-governance layer**, and an **OpenTelemetry + evaluation harness**. It
targets the core weakness of plain vector RAG: dense embeddings are good at
local semantic similarity but fail at **multi-hop dependency queries** across
interconnected records.

> **Status:** Phase 1 (v3 schema) is implemented: foundations, transactional
> ingestion, two-stage entity resolution, versioned chunking, and the
> Postgres → Neo4j outbox projector. Retrieval, the MCP server, decision
> governance, the LangGraph agent and the eval suite land in later phases.

## Architecture

```
                    Clients (Claude Code / Cursor / FastAPI / LangGraph)
                                        │ MCP (stdio/SSE) or HTTP (API key)
                        ┌───────────────▼────────────────┐
                        │        Tool Gateway            │
                        │  Pydantic schemas · rate limit │
                        │  atomic SETNX idempotency      │
                        └───┬───────────┬────────────┬───┘
                            │           │            │
              ┌─────────────▼──┐  ┌─────▼────────┐ ┌─▼───────────────┐
              │ PostgreSQL +   │  │ Neo4j        │ │ Redis           │
              │ pgvector       │─▶│ (rebuildable │ │ state / cache   │
              │ SOURCE OF      │  │  projection) │ │                 │
              │ TRUTH          │  │              │ │                 │
              └────────────────┘  └──────────────┘ └─────────────────┘
                            │
                 OpenTelemetry + Eval harness
```

**PostgreSQL is the source of truth.** Neo4j is an eventually-consistent,
rebuildable projection maintained through the **transactional outbox** pattern,
which removes dual-write drift. Every row/node/edge is tenant-scoped (`UUID`).

## Phase 1: what exists

```
src/
├── config.py                 # Pydantic Settings (UUID tenant, token chunking)
├── db/postgres.py            # psycopg pool, entity repo, unit of work
├── providers/                # pluggable embeddings (openai | fake)
└── ingestion/
    ├── schemas.py            # strict Pydantic v2 ontology
    ├── models.py             # internal records / DTOs
    ├── normalization.py      # deterministic name normalization
    ├── chunking.py           # tiktoken 512/64 token windows
    ├── resolver.py           # alias + type-scoped HNSW + merge_parent review
    ├── pipeline.py           # single ACID write: doc → chunks → graph → outbox
    ├── outbox.py             # ENTITY/EDGE × UPSERT/DELETE events
    └── projector.py          # idempotent outbox → Neo4j worker
migrations/                   # Alembic v3 schema (+ HNSW indexes)
infra/neo4j/init.cypher       # :OntologyNode constraint + read-only role
```

### Entity resolution

Two stages, always tenant- and type-scoped:

1. **Exact alias lookup** — O(1) on `canonical_entity_aliases`.
2. **Type-scoped HNSW similarity** (top-3) over `pgvector`:
   - `cosine >= 0.92` → auto-link and record alias (`source='ann_auto'`)
   - `0.85 <= cosine < 0.92` → create an entity flagged `needs_review`, with
     `merge_parent_id` pointing at the candidate for operator confirmation
   - `cosine < 0.85` → mint a deterministic `UUIDv5` entity

### Versioned ingestion & outbox

Ingestion is keyed by `(tenant_id, document_id, doc_version)`. Text is chunked
into 512-token windows (64-token overlap) with per-chunk `content_hash`; on a
new version, unchanged chunks reuse existing embeddings. Documents, chunks,
entities/aliases, edges and `outbox_events` commit in **one ACID transaction**.

The projector claims events with `SELECT … FOR UPDATE SKIP LOCKED`, applies
idempotent `MERGE` statements to Neo4j (`:OntologyNode`), and retries with
exponential backoff (`next_retry_at`) before parking events as `DEAD_LETTER`.

## Quickstart

Requires `uv` and Docker.

```bash
uv sync                    # install dependencies (Python 3.12)
cp .env.example .env       # tweak credentials if needed
make up                    # Neo4j 5, Postgres 16 + pgvector, Redis 7
make migrate               # alembic upgrade head
uv run python -m scripts.apply_neo4j_schema

make test                  # unit tests, no services required
make test-ci               # ruff + mypy + unit tests
```

> Upgrading from the pre-v3 Phase 1 schema? Run `make reset-db`
> (`alembic downgrade base && alembic upgrade head`).

### Running the projector

```bash
uv run python -m src.ingestion.projector
```

## Testing

| Command | Scope | Requires services |
| --- | --- | --- |
| `uv run pytest -m "not integration"` | normalization, resolution, chunking, pipeline (fakes) | no |
| `uv run ruff check ...` | lint | no |
| `uv run mypy src` | strict typing | no |
| `uv run pytest -m integration` | ingest → outbox → Neo4j, idempotency, tenant isolation | yes |

Integration tests run in CI against service containers (Postgres + pgvector,
Neo4j 5, Redis 7). Because the suite exercises HNSW `vector(1536)` columns,
integration runs use the fake provider at 1536 dimensions.

## Data model

| Table | Purpose |
| --- | --- |
| `canonical_entities` | canonical nodes + `name_embedding` + review/merge lineage |
| `canonical_entity_aliases` | O(1) alias index with `confidence`/`source` |
| `documents` | versioned document provenance (kept as a safety extension) |
| `document_chunks` | token chunks + `vector(1536)` + per-chunk `content_hash` |
| `canonical_edges` | typed, directed relationships with `evidence_chunk_id` |
| `outbox_events` | durable projection queue (`PENDING`/`SYNCED`/`DEAD_LETTER`) |
| `tool_audit_log` | immutable tool & decision audit trail (Phase 2/3) |

Ontology: node labels `Entity`, `Component`, `Policy`, `Record`; edge types
`DEPENDS_ON`, `GOVERNED_BY`, `CONTAINS`, `AFFECTS`. Ambiguous labels such as
`Dependency` are disallowed as nodes.

## Roadmap

- [x] **Phase 1** — infrastructure, migrations, transactional ingestion,
      entity resolution, versioned chunking, outbox → Neo4j projector
- [ ] **Phase 2** — query entity linker, bounded hybrid retrieval (RRF), atomic
      idempotent MCP server
- [ ] **Phase 3** — decision-governance layer, bounded LangGraph agent with
      citation verification, FastAPI, OpenTelemetry
- [ ] **Phase 4** — seeded offline eval gate + live benchmark, README results
