# GraphEval-MCP

Hybrid GraphRAG, deterministic tooling & agent evaluation engine.

`GraphEval-MCP` combines **Hybrid GraphRAG** (Neo4j knowledge-graph projection +
`pgvector` semantic search), an **MCP server** with atomic safety guardrails, a
**decision-governance layer**, and an **OpenTelemetry + evaluation harness**. It
targets the core weakness of plain vector RAG: dense embeddings are good at
local semantic similarity but fail at **multi-hop dependency queries** across
interconnected records.

> **Status:** Phases 1–4 are implemented — the v3 schema, transactional
> ingestion, two-stage entity resolution, versioned chunking, outbox → Neo4j
> projection, bounded hybrid retrieval with weighted RRF, an MCP server with
> Lua-backed idempotency/rate limiting, a local decision-governance engine with
> a persisted human-approval workflow, a bounded LangGraph agent with
> deterministic citation verification, FastAPI `/v1` endpoints, OpenTelemetry
> tracing with PII redaction and cost accounting, and the deterministic offline
> eval gate plus live OpenRouter benchmark. The offline gate passes on all 30
> golden cases with frozen embeddings and replayed synthesis.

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
├── providers/                # pluggable embeddings (openai | openrouter | fake)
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
│   ├── graph_store.py        # bounded, cycle-free Cypher traversals
│   ├── fusion.py             # weighted reciprocal rank fusion + budgeting
│   └── hybrid.py             # vector-only/hybrid fused, cited context
├── agent/
│   ├── decision.py           # local calibrated policy + remote adapter
│   ├── llm.py                # OpenAI/OpenRouter synthesis providers
│   └── graph.py              # bounded LangGraph agent + citation verifier
├── telemetry/
│   ├── otel.py               # spans, PII redaction, token usage
│   └── pricing.py            # per-model USD cost estimates
├── guards/
│   ├── idempotency.py        # Lua state machine + response replay (409/422)
│   └── rate_limit.py         # Lua sliding-window limiter
├── api/
│   ├── schemas.py            # ingest/query/decision request models
│   └── main.py               # FastAPI /v1 endpoints + API-key auth
├── mcp_server/
│   ├── tools.py              # strict inputs + governed tool service
│   ├── guards.py             # guard facade
│   └── server.py             # MCPServer (stdio) + caller-token auth
evals/                        # Acme Cloud corpus, golden set, cached fixtures, gate
docs/evaluation.md            # evaluation methodology and metric definitions
migrations/                   # Alembic schema incl. decision_requests
infra/neo4j/init.cypher       # :OntologyNode constraint + read-only role
models/                       # trained decision policy artifact (joblib)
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
and a bounded (1–3 hop, cycle-free) typed Cypher traversal with an explicit read
transaction timeout. Both rankings are fused with weighted RRF (`k=60`,
`GRAPH_FUSION_WEIGHT`), paths whose evidence is already in the top chunks are
deduplicated, and the result is packed into the `MAX_CONTEXT_TOKENS` budget with
per-item provenance (`chunk_id`/`edge_id` or a serialized dependency path).

Every tool call passes through the decision engine first:

| Tool | Kind | Guardrails |
| --- | --- | --- |
| `search_hybrid_context(query, hops=2)` | read | validation, decision routing, rate limit, audit |
| `trace_downstream_impact(entity_id, max_depth=3)` | read | validation, decision routing, rate limit, audit |
| `create_impact_alert(target_id, severity, summary, idempotency_key)` | mutating | validation, decision governance, Lua idempotency (409/422), rate limit, audit |

Mutating calls may be auto-approved, parked as a `PENDING` decision for human
approval, or rejected as insufficient evidence. A repeated `idempotency_key`
replays the original response instead of creating a second alert.

```bash
uv run python -m src.mcp_server.server   # stdio MCP server
```

Set `MCP_CALLER_TOKEN` to require a token on every tool call (constant-time
comparison); in non-local environments a missing token fails closed.
`MCP_CALLER_TENANT_ID` optionally pins all calls to one tenant.

### Agent, governance & HTTP API

`HybridAgent` is a LangGraph state machine capped at eight super-steps:
`router → retrieve → synthesize → verify`, with at most one targeted
`re_retrieve` for citations that were not in the retrieved evidence. The
verifier is deterministic: only `[chunk:<uuid>]`/`[edge:<uuid>]` citations that
appear in the evidence survive; unsupported claims are stripped and an
uncertainty notice is appended.

The decision engine uses deterministic policy bands (severity, link confidence,
verifier state, retrieval score) with a small calibrated-model nudge, or can
call a remote policy service (`DECISION_PROVIDER=remote`). LLM synthesis is
pluggable: `fake` for CI, `openai` or `openrouter` for live use. Free OpenRouter
models default to tolerant `json_text` structured output.

FastAPI exposes the same pipeline over HTTP:

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | Postgres/Neo4j/Redis readiness |
| `POST /v1/ingest` | Versioned ingestion (optionally project immediately) |
| `POST /v1/query` | Agent query with verified citations and decision metadata |
| `POST /v1/decisions/{id}/approve` | Approve/reject a pending mutation |

When `API_KEY` is set, requests need `X-API-Key`; in non-local environments a
missing key fails closed with `401`. Tenants come from `X-Tenant-Id`; local
development falls back to `DEFAULT_TENANT_ID`, while other environments return
`400` if the header is missing. `GET /health` returns `503` when any dependency
is degraded.

```bash
make train-decision   # train models/decision_policy.joblib
make api              # uvicorn src.api.main:app on :8000
```

## Quickstart

Requires `uv` and Docker.

```bash
uv sync                    # install dependencies (Python 3.12)
cp .env.example .env       # tweak credentials if needed
make up                    # Neo4j 5, Postgres 16 + pgvector, Redis 7
make migrate               # alembic upgrade head
uv run python -m scripts.apply_neo4j_schema
make train-decision        # deterministic synthetic policy model

make test                  # unit tests, no services required
make test-ci               # ruff + mypy + unit tests
make test-integration      # live Postgres/Neo4j/Redis integration tests
make eval                  # deterministic offline evaluation gate
make benchmark             # live OpenRouter benchmark (not in CI)
make api                   # FastAPI on :8000
make mcp                   # stdio MCP server
```

For live LLM synthesis set `LLM_PROVIDER=openrouter` and
`OPENROUTER_API_KEY`; `LLM_MODEL` selects the model. The evaluation fixtures use
the free `nvidia/nemotron-3-ultra-550b-a55b:free` OpenRouter model. CI and
default local runs use `LLM_PROVIDER=fake`.

> Upgrading from the pre-v3 Phase 1 schema? Run `make reset-db`
> (`alembic downgrade base && alembic upgrade head`).

### Running the projector

```bash
uv run python -m src.ingestion.projector
```

## Testing

| Command | Scope | Requires services |
| --- | --- | --- |
| `uv run pytest -m "not integration"` | ingestion, resolution, chunking, RRF, guards, tools, decision engine, agent/verifier, telemetry, API, eval metrics | no |
| `uv run pytest -m eval` | deterministic Acme Cloud retrieval/citation/refusal gate | yes |
| `uv run pytest -m benchmark` | live OpenRouter benchmark (not run in CI) | yes + API key |
| `uv run ruff check ...` | lint | no |
| `uv run mypy src evals scripts` | strict typing | no |
| `uv run pytest -m "integration and not benchmark and not eval"` | ingest → outbox → Neo4j, hybrid retrieval, idempotent alerts, approval workflow, tenant isolation | yes |

Integration tests run in CI against service containers (Postgres + pgvector,
Neo4j 5, Redis 7). The eval gate uses committed embeddings and synthesis
recordings, so CI needs no OpenRouter key. See [docs/evaluation.md](docs/evaluation.md).

## Evaluation results

Deterministic Acme Cloud gate, 28 retrieval cases per mode (24 answerable, 4
unanswerable). Synthesis is replayed from the free
`nvidia/nemotron-3-ultra-550b-a55b:free` OpenRouter model.

| Metric | Hybrid GraphRAG | Vector-only |
| --- | ---: | ---: |
| Evidence recall | **1.000** | 0.469 |
| Evidence precision | 0.329 | 0.325 |
| Entity coverage | **1.000** | 1.000 |
| Path recall | **1.000** | **0.000** |
| Citation precision | 0.979 | 0.965 |
| Citation recall | 0.373 | 0.452 |
| Required-fact coverage | 1.000 | 1.000 |
| Refusal accuracy | 1.000 | 1.000 |
| False-refusal rate | 0.000 | 0.000 |
| Unsupported citations | **0** | **0** |
| p50 / p95 latency | 22 / 122 ms | 8.7 / 10.3 ms |
| Prompt / completion tokens | 19,502 / 24,576 | 10,329 / 18,591 |

Hybrid retrieval recovers every expected evidence item and every multi-hop edge
path; vector-only retrieval recovers no complete paths. Citation validity is
enforced separately by the verifier, so both modes report zero unsupported
citations.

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
| `decision_requests` | pending/approved/rejected human-approval records |
| `tool_audit_log` | immutable tool & decision audit trail (incl. retrieval mode) |

Ontology: node labels `Entity`, `Component`, `Policy`, `Record`; edge types
`DEPENDS_ON`, `GOVERNED_BY`, `CONTAINS`, `AFFECTS`. Ambiguous labels such as
`Dependency` are disallowed as nodes.

## Roadmap

- [x] **Phase 1** — infrastructure, migrations, transactional ingestion,
      entity resolution, versioned chunking, outbox → Neo4j projector
- [x] **Phase 2** — query entity linker, bounded hybrid retrieval (RRF), atomic
      idempotent MCP server
- [x] **Phase 3** — decision-governance layer, bounded LangGraph agent with
      citation verification, FastAPI, OpenTelemetry
- [x] **Phase 4** — seeded offline eval gate + live benchmark, README results
