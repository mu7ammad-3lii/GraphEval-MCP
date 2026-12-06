# GraphEval-MCP

Hybrid GraphRAG, deterministic tooling & agent evaluation engine.

`GraphEval-MCP` combines **Hybrid GraphRAG** (Neo4j knowledge-graph projection +
`pgvector` semantic search), an **MCP server** with atomic safety guardrails, a
**decision-governance layer**, and an **OpenTelemetry + evaluation harness**. It
targets the core weakness of plain vector RAG: dense embeddings are good at
local semantic similarity but fail at **multi-hop dependency queries** across
interconnected records.

> **Status:** Phases 1–2 are implemented: the v3 schema, transactional
> ingestion, two-stage entity resolution, versioned chunking, outbox → Neo4j
> projection, bounded hybrid retrieval with RRF, and an MCP server with strict
> validation, Redis idempotency and rate limiting. Decision governance, the
> LangGraph agent and the eval suite land in later phases.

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

## What exists

```
src/
├── config.py                 # Pydantic Settings (UUID tenant, token chunking)
├── db/
│   ├── postgres.py           # psycopg pool, entity repo, unit of work
│   └── tools.py              # impact alerts + immutable tool audit log
├── providers/                # pluggable embeddings (openai | fake)
├── ingestion/
│   ├── schemas.py            # strict Pydantic v2 ontology
│   ├── models.py             # internal records / DTOs
│   ├── normalization.py      # deterministic name normalization
│   ├── chunking.py           # tiktoken 512/64 token windows
│   ├── resolver.py           # alias + type-scoped HNSW + merge_parent review
│   ├── pipeline.py           # single ACID write: doc → chunks → graph → outbox
│   ├── outbox.py             # ENTITY/EDGE × UPSERT/DELETE events
│   └── projector.py          # idempotent outbox → Neo4j worker
├── retrieval/
│   ├── entity_linker.py      # deterministic query → canonical entities
│   ├── entity_directory.py   # exact + ANN entity lookups
│   ├── vector_store.py       # latest-version pgvector chunk search
│   ├── graph_store.py        # bounded, parameterized Cypher traversals
│   ├── fusion.py             # reciprocal rank fusion + token budgeting
│   └── hybrid.py             # fused, cited context window
├── guards/
│   ├── idempotency.py        # atomic SET NX EX + response replay
│   └── rate_limit.py         # per caller/tool fixed-window limiter
└── mcp_server/
    ├── tools.py              # strict input models + guarded tool service
    └── server.py             # FastMCP (mcp 2.x MCPServer) entrypoint
migrations/                   # Alembic v3 schema + impact alerts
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

### Hybrid retrieval & MCP tools

`search_hybrid_context` links query entities, runs pgvector top-k chunk search
and a bounded (1–4 hop) typed Cypher traversal, then fuses both rankings with
RRF (`k=60`). The result is packed into the `MAX_CONTEXT_TOKENS` budget and
returned with per-item provenance (`chunk_id` or a serialized dependency path).

The MCP server (`mcp` 2.x `MCPServer`, stdio) exposes three deterministic tools:

| Tool | Kind | Guardrails |
| --- | --- | --- |
| `search_hybrid_context(query, hops=2)` | read | validation, rate limit, audit |
| `trace_downstream_impact(entity_id, max_depth=3)` | read | validation, rate limit, audit |
| `create_impact_alert(target_id, severity, summary, idempotency_key)` | mutating | validation, rate limit, Redis `SETNX` idempotency, DB unique key, audit |

Embeddings/params are parameterized; the only interpolated Cypher fragment is a
validated integer hop count. Mutating calls replay the original response for a
repeated `idempotency_key` instead of creating a second alert.

```bash
uv run python -m src.mcp_server.server   # stdio MCP server
```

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
| `uv run pytest -m "not integration"` | ingestion, resolution, chunking, RRF, guards, tools (fakes) | no |
| `uv run ruff check ...` | lint | no |
| `uv run mypy src` | strict typing | no |
| `uv run pytest -m integration` | ingest → outbox → Neo4j, hybrid retrieval, idempotent alerts, tenant isolation | yes |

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
| `impact_alerts` | idempotent alerts created by the mutating MCP tool |
| `tool_audit_log` | immutable tool & decision audit trail |

Ontology: node labels `Entity`, `Component`, `Policy`, `Record`; edge types
`DEPENDS_ON`, `GOVERNED_BY`, `CONTAINS`, `AFFECTS`. Ambiguous labels such as
`Dependency` are disallowed as nodes.

## Roadmap

- [x] **Phase 1** — infrastructure, migrations, transactional ingestion,
      entity resolution, versioned chunking, outbox → Neo4j projector
- [x] **Phase 2** — query entity linker, bounded hybrid retrieval (RRF), atomic
      idempotent MCP server
- [ ] **Phase 3** — decision-governance layer, bounded LangGraph agent with
      citation verification, FastAPI, OpenTelemetry
- [ ] **Phase 4** — seeded offline eval gate + live benchmark, README results
