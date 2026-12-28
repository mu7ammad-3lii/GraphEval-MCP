# GraphEval-MCP

**Hybrid GraphRAG, governed tooling, and deterministic agent evaluation.**

GraphEval-MCP combines tenant-scoped PostgreSQL + `pgvector` retrieval, a
rebuildable Neo4j knowledge-graph projection, an MCP server with atomic safety
guardrails, a decision-governance layer, and a verification-first LangGraph
agent. It targets questions that plain vector RAG handles poorly: multi-hop
dependency, ownership, and policy relationships across interconnected records.

## Architecture

**Query and tooling path**

![Query and governance architecture](docs/architecture-query.svg)

**Ingestion and projection path**

![Ingestion and projection architecture](docs/architecture-ingestion.svg)

D2 sources: [`architecture-query.d2`](docs/architecture-query.d2) and
[`architecture-ingestion.d2`](docs/architecture-ingestion.d2); re-render with
`make architecture`.

PostgreSQL is the system of record; Neo4j is an eventually consistent
projection fed by the transactional outbox pattern, avoiding dual writes. Every
record and tool call is scoped to a tenant UUID.

1. **Ingestion** versions documents, chunks and embeds them, resolves entities,
   and commits chunks, graph edges, and outbox events in one transaction. Newer
   document versions supersede stale edges and emit delete events for removed
   relationships.
2. **Projection** claims outbox events with `FOR UPDATE SKIP LOCKED` and applies
   idempotent Neo4j `MERGE` statements with retries and dead-letter handling.
3. **Retrieval** links query entities and fuses `pgvector` chunks with bounded,
   cycle-free graph paths (1–3 hops) under item, path, and token budgets.
4. **Synthesis and verification** produce cited claims only; deterministic
   checks validate citations, narrow broad path citations to matching graph
   segments, and verify grounding before rendering an answer or refusing.
   Mutating actions route through the decision engine and audit trail.

## Quickstart

Requirements: Python 3.12, [`uv`](https://docs.astral.sh/uv/), Docker Compose.

```bash
uv sync
cp .env.example .env
make up                    # PostgreSQL 16 + pgvector, Neo4j 5, Redis 7
make migrate
uv run python -m scripts.apply_neo4j_schema
make train-decision
make test-ci               # lint, typing, unit tests (no services needed)
```

> Upgrading from the pre-v3 Phase 1 schema? Run `make reset-db` (destroys local
> data) to recreate the schema from scratch.

## Configuration

Settings load from `.env` and environment variables; see `.env.example` for the
complete reference. Defaults use `LLM_PROVIDER=fake` and
`EMBEDDING_PROVIDER=fake` for offline tests.

| Variable | Default | Purpose |
| --- | --- | --- |
| `DATABASE_URL`, `NEO4J_URI`, `REDIS_URL` | local services | Datastore connections |
| `EMBEDDING_PROVIDER` | `fake` | `openai`, `openrouter`, or `fake` |
| `LLM_PROVIDER` / `LLM_MODEL` | `fake` / `upstage/solar-mini-4-5:free` | Synthesis provider and model |
| `MAX_CONTEXT_TOKENS` | `4000` | Packed retrieval evidence ceiling |
| `RETRIEVAL_MAX_PATHS` / `RETRIEVAL_MAX_PATHS_PER_ENTITY` | `4` / `3` | Global and per-start-entity path caps |
| `RETRIEVAL_FALLBACK_CHUNKS` / `RETRIEVAL_MAX_EVIDENCE_ITEMS` | `2` / `16` | No-path chunk fallback and context item limit |
| `RETRIEVAL_MAX_HOPS` | `3` | Maximum graph traversal depth |
| `RETRIEVAL_MIN_SIMILARITY` | `0.0` | Similarity threshold; use ~`0.30` with real embeddings |
| `API_KEY` / `MCP_CALLER_TOKEN` | empty | Required caller auth; fail closed outside local |

## Running the Services

- **HTTP API** (`make api`): `GET /health`, `POST /v1/ingest`, `POST /v1/query`,
  and `POST /v1/decisions/{id}/approve`. Tenants use `X-Tenant-Id` and callers
  use `X-API-Key`; non-local environments fail closed on missing credentials.
- **MCP server** (`make mcp`, stdio): `search_hybrid_context` and
  `trace_downstream_impact` are read-only; `create_impact_alert` is mutating and
  uses decision governance plus Redis Lua idempotency (repeated keys replay the
  original response) and per-tool rate limiting.
- **Outbox projector** (`uv run python -m src.ingestion.projector`): drains
  pending events to Neo4j and parks exhausted retries as `DEAD_LETTER`.

Mutating calls may be auto-approved, parked as `PENDING` for human approval, or
rejected for insufficient evidence. `MCP_CALLER_TENANT_ID` optionally pins MCP
calls to one tenant.

## Testing and Evaluation

| Command | Scope | Services |
| --- | --- | --- |
| `uv run pytest -m "not integration"` | Unit and offline eval tests | No |
| `make test-ci` | Ruff, mypy, and unit tests | No |
| `make test-integration` | Ingest → outbox → Neo4j, retrieval, guards, approvals, tenancy | Yes |
| `make eval` | Deterministic Acme Cloud gate | Yes |
| `make eval-challenge` | Deterministic 35-document Vault challenge gate | Yes |
| `make eval-supply-chain` | Deterministic supply-chain version, KEV supersession, and bridge gate | Yes |
| `make benchmark` | Live OpenRouter pytest benchmark (not in CI) | Yes + API key |
| `make live-dry` | Show planned live calls and cache hits/misses (`SUITE= PROVIDER= MODEL=`) | Yes |
| `make live` | Resumable live synthesis benchmark over cached embeddings | Yes + one free provider key |

All deterministic gates use suite-scoped embedding caches and recorded
synthesis, so CI needs no LLM key. The harness compares Hybrid GraphRAG with
vector-only retrieval and fails on retrieval, citation, refusal, stale-answer,
version-trap, or bridge coverage regressions. See
[docs/evaluation.md](docs/evaluation.md) for corpus structure, metric
definitions, recording, and validation.

For live results, `make list-presets` shows the free-tier OpenAI-compatible
provider presets (`nvidia`, `gemini`, `groq`, `sambanova`, `openrouter`,
`cerebras`, `custom`). Set the matching key in `.env`, then run e.g.
`make live SUITE=supply_chain PROVIDER=gemini MODEL=<current-free-model-id>`.
The runner reuses the committed embedding caches (no paid embedding calls),
saves every new synthesis to a gitignored per-model cache, exits `3` on a
partial run (quota or `MAX_CALLS`), and resumes when rerun. Run one live job at
a time against the shared Postgres/Neo4j stack. Live reports are written to
`evals/results/live/`; only complete reports should be cited. Free-tier prompt
data policies differ (Gemini may use free-tier inputs to improve Google
products), so only public suite data belongs on live free tiers.

## Evaluation Results

Replayed synthesis uses `upstage/solar-mini-4-5:free`; token counts are recorded
fixture usage.

**Acme Cloud** — 28 retrieval cases per mode (24 answerable, 4 unanswerable) plus
2 governance cases.

| Metric | Hybrid GraphRAG | Vector-only |
| --- | ---: | ---: |
| Evidence recall / precision | **1.000** / 0.583 | 0.469 / 0.325 |
| Path recall | **1.000** | **0.000** |
| Citation precision / recall | 0.804 / 0.923 | 0.965 / 0.379 |
| Required-fact coverage | **1.000** | 0.979 |
| Refusal accuracy / false refusals | 1.000 / 0.000 | 1.000 / 0.000 |
| Unsupported citations | **0** | **0** |
| p50 / p95 latency | 17 / 27 ms | 8 / 11 ms |
| Prompt / completion tokens | 8,664 / 1,803 | 8,751 / 1,041 |

**Vault Challenge** — 35 real HashiCorp Vault documentation pages; 13
retrieval/refusal cases per mode plus 2 governance cases.

| Metric | Hybrid GraphRAG | Vector-only |
| --- | ---: | ---: |
| Evidence recall / precision | **1.000** / 0.510 | 0.145 / 0.091 |
| Path recall | **1.000** | **0.000** |
| Citation precision / recall | 0.721 / 0.955 | 0.261 / 0.145 |
| Required-fact coverage | **0.970** | 0.712 |
| Bridge-case required-fact coverage (5 `bridge-*`) | **0.933** | 0.367 |
| Refusal accuracy / false refusals | 1.000 / 0.000 | 1.000 / 0.000 |
| Unsupported citations | **0** | **0** |
| p50 / p95 latency | 40 / 50 ms | 23 / 29 ms |
| Prompt / completion tokens | 4,382 / 714 | 9,182 / 1,630 |

Hybrid retrieval recovers every expected evidence item and all multi-hop bridge
paths while vector-only recovers no complete paths. Tuned path ranking and
selection raised Acme evidence precision from 0.329 to 0.583 and Vault evidence
precision from 0.182 to 0.510; deterministic path-citation narrowing raised
Vault citation precision from 0.382 to 0.721 while keeping unsupported
citations at zero.

## Project Site

The case study is published at
[mu7ammad-3lii.github.io/GraphEval-MCP](https://mu7ammad-3lii.github.io/GraphEval-MCP/)
from the static files in [`docs/`](docs/) via GitHub Pages (branch `main`,
folder `/docs`). Preview it locally with:

```bash
python3 -m http.server 8000 --directory docs
```

Then open <http://localhost:8000/>. The page uses relative assets and
self-hosted fonts, so it also works under the `/GraphEval-MCP/` project path.

## Repository Structure

- `src/ingestion/` — versioned ingestion, chunking, entity resolution, outbox, projector
- `src/retrieval/` — entity linking, vector/graph stores, RRF fusion, hybrid context
- `src/agent/` — grounding checks, decision engine, LLM synthesis, LangGraph agent
- `src/api/`, `src/mcp_server/`, `src/guards/`, `src/telemetry/`, `src/db/` — interfaces, guards, observability, storage
- `evals/` — Acme fixtures/gate plus Vault challenge and supply-chain suites; `migrations/` — Alembic schema

Ontology labels: `Entity`, `Component`, `Policy`, `Record`. Edge types:
`DEPENDS_ON`, `GOVERNED_BY`, `CONTAINS`, `AFFECTS`.

## Operational Notes

- **Auth and tenancy** — API keys and MCP caller tokens use constant-time
  comparison and fail closed outside local development; retrieval is tenant-scoped.
- **Guardrails** — traversal is cycle-free and capped at 3 hops; generic entity
  aliases/names are rejected; raw synthesis prose is never returned.
- **Fixture-backed gates** — committed recordings prove deterministic pipeline
  behavior, not continuous availability of a hosted model. Free OpenRouter quotas
  can expire; rerun `make record-eval-synthesis`, `make record-challenge-synthesis`,
  or `make record-supply-chain-synthesis` after retrieval changes or quota resets.
- **Raw Vault pages** — locally crawled Markdown lives in the gitignored
  `evals/suites/vault/raw/` directory and is never committed. Validate with
  `uv run python -m scripts.validate_eval_suite --suite vault --check-raw`.
- **Raw supply-chain data** — local Kaggle archives and OSV responses live in
  gitignored `evals/suites/supply_chain/raw/`. Validate derived fixtures and
  provenance with
  `uv run python -m scripts.validate_eval_suite --suite supply_chain --check-raw`.
