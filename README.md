# GraphEval-MCP

**Hybrid GraphRAG, governed tooling, and deterministic agent evaluation.**

GraphEval-MCP combines a tenant-scoped knowledge graph projected from PostgreSQL
into Neo4j with `pgvector` semantic search, an MCP server with atomic safety
guardrails, a decision-governance layer, a verification-first LangGraph agent,
and an offline evaluation harness. It is designed for questions that plain
vector RAG handles poorly: multi-hop dependency, ownership, and policy
relationships across interconnected records.

## Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Key Capabilities](#key-capabilities)
- [Quickstart](#quickstart)
- [Configuration](#configuration)
- [Running the Services](#running-the-services)
- [Testing and Evaluation](#testing-and-evaluation)
- [Evaluation Results](#evaluation-results)
- [Data Model](#data-model)
- [Repository Layout](#repository-layout)
- [Security and Operational Notes](#security-and-operational-notes)
- [Documentation](#documentation)
- [Roadmap](#roadmap)

## Overview

PostgreSQL is the system of record. Neo4j is an eventually consistent,
rebuildable projection maintained through the transactional outbox pattern, so
document ingestion never performs cross-database dual writes. Every document,
chunk, entity, alias, edge, outbox event, and tool invocation is scoped to a
tenant UUID.

The query path combines dense retrieval with bounded, cycle-free graph
traversal (1–3 hops) and weighted reciprocal rank fusion. Synthesis is
claims-only: the model returns short factual claims tied to prompt aliases, the
server resolves those aliases to canonical evidence IDs, and a deterministic
verifier drops claims with unsupported citations or ungrounded facts. Only
verified claims are rendered as the final answer.

## Architecture

```text
                    Clients (Claude Code / Cursor / FastAPI / LangGraph)
                                        │
                     MCP (stdio/SSE) or HTTP (API key)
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
                 OpenTelemetry + evaluation harness
```

**Data flow**

1. **Ingestion** — documents are versioned, chunked, embedded, entity-resolved,
   and written with their graph edges and outbox events in one PostgreSQL
   transaction.
2. **Projection** — a background projector claims outbox events with
   `SELECT … FOR UPDATE SKIP LOCKED` and applies idempotent `MERGE` statements
   to Neo4j, with exponential backoff and dead-letter handling.
3. **Retrieval** — the query linker resolves entities, then hybrid search fuses
   `pgvector` chunk ranking with bounded Cypher graph paths under explicit item,
   path, and token budgets.
4. **Synthesis and verification** — the agent produces candidate claims from
   cited evidence; the deterministic verifier validates citation IDs and
   grounding before rendering an answer or refusing.
5. **Governance and audit** — mutating tools and high-impact actions pass
   through the decision engine, with pending human-approval records and an
   immutable audit trail.

## Key Capabilities

| Area | Capabilities |
| --- | --- |
| **Ingestion** | Versioned documents, 512-token chunks with 64-token overlap, SHA content hashing, embedding reuse for unchanged chunks, transactional writes |
| **Entity resolution** | O(1) alias lookup, type-scoped HNSW similarity, deterministic UUIDv5 minting, operator review flags for borderline merges |
| **Graph projection** | Transactional outbox, skippable-locked workers, idempotent Neo4j `MERGE`, retries, dead-letter queue |
| **Retrieval** | Tenant-scoped entity linking, latest-version vector search, cycle-free bounded traversals, weighted RRF, path ranking/deduplication/caps, token-budgeted packing |
| **Agent** | Bounded LangGraph state machine, claims-only synthesis, deterministic citation and grounding checks, at most one targeted re-retrieval, refusal on unsupported evidence |
| **Governance** | Local calibrated decision policy or remote adapter, auto-approve/review/reject routing, persisted approval workflow, immutable tool audit log |
| **Interfaces** | MCP server over stdio, FastAPI `/v1` endpoints, API-key and caller-token authentication, tenant isolation |
| **Observability** | OpenTelemetry spans, PII redaction, token accounting, per-model cost estimates |
| **Evaluation** | Deterministic Acme Cloud gate plus provenance-backed HashiCorp Vault documentation challenge suite, with committed embeddings and synthesis replays |

## Quickstart

**Prerequisites:** Python 3.12, [`uv`](https://docs.astral.sh/uv/), and Docker
with Compose.

```bash
uv sync                    # Install dependencies
cp .env.example .env       # Adjust credentials if needed
make up                    # Start PostgreSQL 16 + pgvector, Neo4j 5, Redis 7
make migrate               # Apply Alembic migrations
uv run python -m scripts.apply_neo4j_schema
make train-decision        # Train the local decision policy artifact
```

Verify the installation:

```bash
make test-ci               # Ruff, mypy, and unit tests (no services required)
make test-integration      # Live PostgreSQL/Neo4j/Redis integration tests
make eval                  # Deterministic Acme Cloud gate
make eval-challenge        # Deterministic Vault challenge gate
```

> Upgrading from the pre-v3 Phase 1 schema? Run `make reset-db` to downgrade
> and re-apply migrations from scratch. This destroys local data.

## Configuration

Configuration is loaded from environment variables and `.env` through Pydantic
Settings. CI and default local runs use `LLM_PROVIDER=fake` and
`EMBEDDING_PROVIDER=fake`.

| Variable | Default | Purpose |
| --- | --- | --- |
| `ENVIRONMENT` | `local` | Enables local defaults; non-local requires explicit auth/tenant inputs |
| `DEFAULT_TENANT_ID` | sample UUID | Tenant fallback in local development |
| `DATABASE_URL` | local PostgreSQL DSN | PostgreSQL source-of-truth connection |
| `NEO4J_URI` / `NEO4J_USER` / `NEO4J_PASSWORD` | local values | Neo4j projection connection |
| `REDIS_URL` | local Redis DSN | Idempotency and rate-limit state |
| `EMBEDDING_PROVIDER` | `fake` | `openai`, `openrouter`, or `fake` |
| `LLM_PROVIDER` | `fake` | `openai`, `openrouter`, or `fake` |
| `LLM_MODEL` | `upstage/solar-mini-4-5:free` | Model used for live synthesis and evaluation recording |
| `LLM_BASE_URL` | empty | Optional OpenAI-compatible endpoint override |
| `MAX_CONTEXT_TOKENS` | `4000` | Context token ceiling for packed retrieval evidence |
| `RRF_K` | `60` | Reciprocal rank fusion constant |
| `RETRIEVAL_VECTOR_TOP_K` | `10` | Vector candidate count |
| `RETRIEVAL_MAX_PATHS` | `10` | Maximum selected graph paths per query |
| `RETRIEVAL_MAX_EVIDENCE_ITEMS` | `16` | Maximum packed evidence items per query |
| `RETRIEVAL_DEFAULT_HOPS` / `RETRIEVAL_MAX_HOPS` | `2` / `3` | Graph traversal depth bounds |
| `GRAPH_FUSION_WEIGHT` | `0.5` | Relative weight of graph ranking in RRF |
| `RETRIEVAL_MIN_SIMILARITY` | `0.0` | Minimum vector similarity; use ~0.30 with real embeddings to refuse out-of-domain queries |
| `DECISION_PROVIDER` | `local` | `local` calibrated policy or `remote` service |
| `DECISION_AUTO_APPROVE_THRESHOLD` / `DECISION_HUMAN_THRESHOLD` | `0.75` / `0.45` | Decision routing bands |
| `API_KEY` | empty | Required `X-API-Key` for HTTP when set; fails closed in non-local environments |
| `MCP_CALLER_TOKEN` | empty | Required token for MCP calls; fails closed in non-local environments |
| `MCP_CALLER_TENANT_ID` | empty | Optional tenant pin for all MCP calls |
| `TOOL_RATE_LIMIT_PER_MINUTE` | `60` | Per-tool sliding-window rate limit |
| `IDEMPOTENCY_TTL_SECONDS` | `86400` | Idempotency response replay window |
| `OTEL_ENABLED` | `false` | Enable OpenTelemetry tracing and cost spans |

Live synthesis requires an OpenAI-compatible API key (for example
`OPENROUTER_API_KEY` with `LLM_PROVIDER=openrouter`). Deterministic evaluation
gates replay committed embeddings and synthesis fixtures, so CI needs no LLM
key. See `.env.example` for the complete reference.

## Running the Services

### HTTP API

```bash
make api                   # uvicorn src.api.main:app on :8000
```

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | PostgreSQL, Neo4j, and Redis readiness; returns `503` when degraded |
| `POST /v1/ingest` | Versioned ingestion, optionally projecting immediately |
| `POST /v1/query` | Agent query with verified citations and decision metadata |
| `POST /v1/decisions/{id}/approve` | Approve or reject a pending mutation |

Tenants are supplied through `X-Tenant-Id`; local development can fall back to
`DEFAULT_TENANT_ID`, while other environments reject missing tenant headers.

### MCP server

```bash
make mcp                   # stdio MCP server
```

Set `MCP_CALLER_TOKEN` to require constant-time token validation on every call.
When `MCP_CALLER_TENANT_ID` is set, all calls are pinned to that tenant.

| Tool | Kind | Guardrails |
| --- | --- | --- |
| `search_hybrid_context(query, hops=2)` | read | schema validation, decision routing, rate limit, audit |
| `trace_downstream_impact(entity_id, max_depth=3)` | read | schema validation, decision routing, rate limit, audit |
| `create_impact_alert(target_id, severity, summary, idempotency_key)` | mutating | schema validation, decision governance, Lua idempotency (`409`/`422`), rate limit, audit |

A repeated `idempotency_key` replays the original response instead of creating a
duplicate alert. Mutating calls can be auto-approved, parked as `PENDING` for
human review, or rejected for insufficient evidence.

### Outbox projector

```bash
uv run python -m src.ingestion.projector
```

The projector drains pending outbox events into Neo4j and parks exhausted
retries as `DEAD_LETTER`.

## Testing and Evaluation

| Command | Scope | Requires services |
| --- | --- | --- |
| `uv run pytest -m "not integration"` | Ingestion, resolution, retrieval, guards, tools, decision engine, agent/verifier, telemetry, API, evaluation metrics | No |
| `uv run pytest -m eval` | Deterministic Acme Cloud retrieval, citation, refusal, and governance gate | Yes |
| `uv run pytest -m challenge_eval` | Deterministic 35-document Vault challenge gate | Yes |
| `uv run pytest -m benchmark` | Live OpenRouter benchmark (excluded from CI) | Yes + API key |
| `uv run pytest -m "integration and not benchmark and not eval and not challenge_eval"` | Ingest → outbox → Neo4j, hybrid retrieval, idempotent alerts, approvals, tenant isolation | Yes |
| `uv run ruff check src tests scripts evals migrations` | Lint | No |
| `uv run mypy src evals scripts` | Strict typing | No |

The evaluation harness supports two suites selected through `EVAL_SUITE`
(default `acme`):

- **Acme Cloud** — a synthetic corpus with a 30-case golden dataset
  (24 answerable, 4 unanswerable, 2 governance).
- **Vault challenge** — 35 real HashiCorp Vault documentation pages with strict
  edge provenance and 15 golden cases, including five `bridge-*` multi-hop
  cases whose target facts are omitted from the query.

Both deterministic gates ingest into disposable database state and compare
Hybrid GraphRAG against vector-only retrieval using committed embeddings and
replayed synthesis. See [docs/evaluation.md](docs/evaluation.md) for corpus
structure, metric definitions, recording, and validation instructions.

## Evaluation Results

Results below are from the deterministic offline gates with replayed
synthesis from `upstage/solar-mini-4-5:free`. Tokens reflect recorded usage in
the synthesis fixtures. See [docs/evaluation.md](docs/evaluation.md) for
methodology and known limitations.

### Acme Cloud

28 retrieval cases per mode: 24 answerable and 4 unanswerable, plus 2 governance
cases.

| Metric | Hybrid GraphRAG | Vector-only |
| --- | ---: | ---: |
| Evidence recall | **1.000** | 0.469 |
| Evidence precision | 0.329 | 0.325 |
| Entity coverage | **1.000** | 1.000 |
| Path recall | **1.000** | **0.000** |
| Citation precision | 0.767 | 0.965 |
| Citation recall | 0.897 | 0.379 |
| Required-fact coverage | **1.000** | 0.979 |
| Refusal accuracy | 1.000 | 1.000 |
| False-refusal rate | 0.000 | 0.000 |
| Unsupported citations | **0** | **0** |
| p50 / p95 latency | 30 / 41 ms | 16 / 21 ms |
| Prompt / completion tokens | 11,536 / 1,758 | 8,751 / 1,041 |

Hybrid retrieval recovers every expected evidence item and every multi-hop edge
path; vector-only retrieval recovers no complete paths. Relative to the
pre-hardening replay, hybrid prompt tokens fell 41% and completion tokens fell
93%, while required-fact coverage remained 1.000.

### Vault Challenge

13 retrieval/refusal cases per mode: 11 answerable and 2 unanswerable, plus 2
governance cases, over 35 HashiCorp Vault documentation pages.

| Metric | Hybrid GraphRAG | Vector-only |
| --- | ---: | ---: |
| Evidence recall | **1.000** | 0.145 |
| Evidence precision | 0.182 | 0.091 |
| Entity coverage | 1.000 | 1.000 |
| Path recall | **1.000** | **0.000** |
| Citation precision | 0.382 | 0.261 |
| Citation recall | 0.695 | 0.145 |
| Required-fact coverage | **0.970** | 0.712 |
| Bridge-case required-fact coverage (5 `bridge-*`) | **0.933** | 0.367 |
| Refusal accuracy | 1.000 | 1.000 |
| False-refusal rate | 0.000 | 0.000 |
| Unsupported citations | **0** | **0** |
| p50 / p95 latency | 40 / 45 ms | 21 / 23 ms |
| Prompt / completion tokens | 12,095 / 1,965 | 9,182 / 1,630 |

Hybrid retrieval recovers every expected evidence item and all five multi-hop
bridge paths; vector-only recovers no complete paths. On bridge cases whose
target terms are omitted from the query, graph context improves required-fact
coverage by 0.567 end to end. Relative to the pre-hardening replay, hybrid
prompt tokens fell 44% and completion tokens fell 67%, evidence precision rose
from 0.106 to 0.182, and citation precision rose from 0.189 to 0.382. The two
governance cases verify that a mutating policy publish requires human approval
while a read-only audit schema lookup is auto-approved.

## Data Model

| Table | Purpose |
| --- | --- |
| `canonical_entities` | Canonical nodes, name embeddings, review/merge lineage |
| `canonical_entity_aliases` | O(1) alias index with confidence and source |
| `documents` | Versioned document provenance |
| `document_chunks` | Token chunks, `vector(1536)`, per-chunk content hash |
| `canonical_edges` | Typed, directed relationships with evidence chunk IDs |
| `outbox_events` | Durable Neo4j projection queue (`PENDING` / `SYNCED` / `DEAD_LETTER`) |
| `impact_alerts` | Idempotent alerts created by the mutating MCP tool |
| `decision_requests` | Pending, approved, and rejected human-approval records |
| `tool_audit_log` | Immutable tool and decision audit trail, including retrieval mode |

**Ontology**

- Node labels: `Entity`, `Component`, `Policy`, `Record`.
- Edge types: `DEPENDS_ON`, `GOVERNED_BY`, `CONTAINS`, `AFFECTS`.
- Ambiguous labels such as `Dependency` are rejected as node types.

## Repository Layout

```text
src/
├── config.py                 # Pydantic Settings
├── db/
│   ├── postgres.py           # psycopg pool, repositories, unit of work
│   └── tools.py              # alerts and immutable tool audit log
├── providers/                # embedding providers (openai | openrouter | fake)
├── ingestion/
│   ├── schemas.py            # strict Pydantic v2 ontology
│   ├── models.py             # internal records and DTOs
│   ├── normalization.py      # deterministic name normalization
│   ├── chunking.py           # tiktoken token windows
│   ├── resolver.py           # alias + type-scoped HNSW + merge review
│   ├── pipeline.py           # single ACID write: document, chunks, graph, outbox
│   ├── outbox.py             # entity/edge upsert and delete events
│   └── projector.py          # idempotent outbox → Neo4j worker
├── retrieval/
│   ├── entity_linker.py      # query → canonical entity linking
│   ├── entity_directory.py   # exact and ANN entity lookups
│   ├── vector_store.py       # latest-version pgvector chunk search
│   ├── graph_store.py        # bounded, cycle-free Cypher traversals
│   ├── fusion.py             # weighted RRF and token/item budgeting
│   └── hybrid.py             # hybrid retrieval and ranked cited context
├── agent/
│   ├── grounding.py          # deterministic claim grounding checks
│   ├── decision.py           # calibrated local policy and remote adapter
│   ├── llm.py                # claims-only synthesis providers
│   └── graph.py              # bounded LangGraph agent and citation verifier
├── telemetry/                # OpenTelemetry spans, PII redaction, pricing
├── guards/                   # Lua-backed idempotency and rate limiting
├── api/                      # FastAPI `/v1` endpoints and schemas
└── mcp_server/               # MCP tools, guard facade, stdio server

evals/                        # Acme fixtures/gate and Vault challenge suite
docs/evaluation.md            # Evaluation methodology and metric definitions
migrations/                   # Alembic schema migrations
infra/neo4j/init.cypher       # Neo4j constraints and read-only role
models/                       # Trained decision policy artifact
scripts/                      # Recorder, embedding builder, suite validator
tests/                        # Unit and integration tests
```

## Security and Operational Notes

- **Tenant isolation** — every stored record and retrieval query is scoped by
  tenant UUID; HTTP or MCP callers cannot override the configured tenant scope.
- **Authentication** — API keys and MCP caller tokens use constant-time
  comparison and fail closed outside local development.
- **Idempotency and rate limits** — mutating tools use Redis Lua state machines
  for atomic idempotency and sliding-window rate limits.
- **Retrieval guards** — graph traversal is capped at 1–3 hops and cycle-free;
  generic entity aliases and names remain rejected by the canonical registry.
- **Generation guards** — raw model prose is never returned; claims require
  valid retrieved citations and grounding support for hard facts.
- **Fixture-backed evaluation** — committed recordings prove deterministic
  pipeline behavior, not continuous availability of a hosted model. Free
  OpenRouter quotas can expire; rerun the recorder after quota resets to resume
  missing entries.
- **Raw Vault pages** — locally crawled Markdown lives under the gitignored
  `evals/suites/vault/raw/` directory and is never committed. Run
  `uv run python -m scripts.validate_eval_suite --suite vault --check-raw` to
  validate provenance and repository hygiene.

## Documentation

- [Evaluation methodology and metric definitions](docs/evaluation.md)
- `.env.example` — complete environment configuration reference
- `Makefile` — all development, service, and evaluation commands

## Roadmap

- [x] **Phase 1** — infrastructure, migrations, transactional ingestion, entity
      resolution, versioned chunking, outbox → Neo4j projector
- [x] **Phase 2** — query entity linker, bounded hybrid retrieval with RRF,
      atomic idempotent MCP server
- [x] **Phase 3** — decision-governance layer, bounded LangGraph agent with
      citation verification, FastAPI, OpenTelemetry
- [x] **Phase 4** — deterministic offline evaluation gates, live benchmark,
      provenance-backed Vault challenge suite
