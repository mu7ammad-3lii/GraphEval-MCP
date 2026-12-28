# GraphEval-MCP

**Hybrid GraphRAG, governed tooling, and deterministic agent evaluation.**

![Terminal walkthrough of make demo](docs/assets/demo.gif)

Step through curated traces in the browser on the
[project site demo](https://mu7ammad-3lii.github.io/GraphEval-MCP/#demo), or run
`make demo` locally (recorded fixtures; `make demo DEMO_ARGS=--live` reads
the cached live synthesis). A longer write-up of the supply-chain suite is in
[docs/case-study-supply-chain.md](docs/case-study-supply-chain.md).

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
make demo                  # offline supply-chain walkthrough (recorded synthesis)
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
| `make baseline-bm25` | Offline BM25 retrieval-only baseline over the three suites | No |
| `make judge-calibration-dry` | Show planned judge calls and cache hits (no network) | No |
| `make judge-calibration` | Cross-provider judge calibration (`<=75` free-tier calls; not in CI) | No + free keys |
| `make benchmark` | Live OpenRouter pytest benchmark (not in CI) | Yes + API key |
| `make live-dry` | Show planned live calls and cache hits/misses (`SUITE= PROVIDER= MODEL=`) | Yes |
| `make live` | Resumable live synthesis benchmark over cached embeddings | Yes + one free provider key |
| `make live-summary` | Markdown tables and failure lists from complete live reports | No |
| `make demo` | Offline supply-chain walkthrough (recorded fixtures; `DEMO_ARGS=--live` reads the cache) | Yes |
| `make demo-export` | Regenerate `docs/assets/demo-traces.json` (`SOURCE=recorded` or `SOURCE=live PROVIDER= MODEL=`) | Yes |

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

For a no-stack walkthrough, the GitHub Pages site in `docs/` includes a
step-by-step replay of curated traces (`#demo`), generated by
`uv run python -m scripts.export_demo_traces` (or `make demo-export`). The
default export replays committed synthesis fixtures; `--source live --provider
gemini --model <model-id>` reads the resumable live cache in cache-only mode and
fails loudly on any miss. `make demo` prints the same style of trace in the
terminal using recorded fixtures, or `make demo DEMO_ARGS=--live` for cached
live synthesis.

## Evaluation Results

### Live benchmark (free-tier hosted models, 2026-12-28)

**Live synthesis, cached embeddings.** Three free-tier hosted models answered
every retrieval/refusal golden case through the same hybrid and vector-only
agents. Embeddings came from the committed `openai/text-embedding-3-small`
cache, so no embedding API calls were made. Each report records the exact provider, model ID,
temperature, prompt hash, and timestamps; only reports with
`metadata.status == "complete"` are included. These runs are not a CI gate.

#### Acme Cloud

| Model | Mode | n | Correct (95% CI) | Fact cov (95% CI) | Cit. P / R | Refusal | Unsup. | p50 ms | Tokens P / C |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gemini / gemini-3.1-flash-lite` | HYBRID_GRAPH | 28 | 27/28 0.964 (0.82-0.99) | 0.979 (0.94-1.00) | 0.896 / 0.972 | 1.000 | 0 | 6672 | 6,700 / 1,405 |
| `gemini / gemini-3.1-flash-lite` | VECTOR_ONLY | 28 | 27/28 0.964 (0.82-0.99) | 0.979 (0.94-1.00) | 1.000 / 0.428 | 1.000 | 0 | 7298 | 6,881 / 1,205 |
| `nvidia / nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` | HYBRID_GRAPH | 28 | 25/28 0.893 (0.73-0.96) | 0.938 (0.88-1.00) | 1.000 / 0.802 | 1.000 | 0 | 14543 | 7,549 / 12,049 |
| `nvidia / nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` | VECTOR_ONLY | 28 | 26/28 0.929 (0.77-0.98) | 0.958 (0.90-1.00) | 0.979 / 0.366 | 1.000 | 0 | 10652 | 7,668 / 8,443 |
| `groq / openai/gpt-oss-120b` | HYBRID_GRAPH | 28 | 24/28 0.857 (0.69-0.94) | 0.917 (0.83-0.98) | 0.979 / 0.847 | 1.000 | 0 | 692 | 9,021 / 4,955 |
| `groq / openai/gpt-oss-120b` | VECTOR_ONLY | 28 | 24/28 0.857 (0.69-0.94) | 0.917 (0.83-0.98) | 0.979 / 0.382 | 1.000 | 0 | 683 | 9,174 / 4,766 |

#### Vault Challenge

| Model | Mode | n | Correct (95% CI) | Fact cov (95% CI) | Cit. P / R | Refusal | Unsup. | p50 ms | Tokens P / C |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gemini / gemini-3.1-flash-lite` | HYBRID_GRAPH | 13 | 10/13 0.769 (0.50-0.92) | 0.909 (0.82-1.00) | 0.886 / 0.799 | 1.000 | 0 | 6672 | 3,479 / 668 |
| `gemini / gemini-3.1-flash-lite` | VECTOR_ONLY | 13 | 7/13 0.538 (0.29-0.77) | 0.545 (0.27-0.82) | 0.242 / 0.127 | 1.000 | 0 | 7688 | 8,509 / 1,051 |
| `nvidia / nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` | HYBRID_GRAPH | 13 | 8/13 0.615 (0.36-0.82) | 0.682 (0.44-0.91) | 0.818 / 0.642 | 1.000 | 0 | 10254 | 3,787 / 6,085 |
| `nvidia / nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` | VECTOR_ONLY | 13 | 5/13 0.385 (0.18-0.64) | 0.273 (0.00-0.55) | 0.273 / 0.081 | 1.000 | 0 | 13646 | 8,748 / 8,397 |
| `groq / openai/gpt-oss-120b` | HYBRID_GRAPH | 13 | 8/13 0.615 (0.36-0.82) | 0.742 (0.55-0.91) | 0.826 / 0.702 | 1.000 | 0 | 2757 | 4,509 / 2,676 |
| `groq / openai/gpt-oss-120b` | VECTOR_ONLY | 13 | 6/13 0.462 (0.23-0.71) | 0.394 (0.12-0.67) | 0.318 / 0.127 | 1.000 | 0 | 2673 | 9,400 / 3,014 |

#### Supply-chain

| Model | Mode | n | Correct (95% CI) | Fact cov (95% CI) | Cit. P / R | Refusal | Unsup. | p50 ms | Tokens P / C |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gemini / gemini-3.1-flash-lite` | HYBRID_GRAPH | 24 | 21/24 0.875 (0.69-0.96) | 0.895 (0.75-1.00) | 1.000 / 0.842 | 1.000 | 0 | 1937 | 8,881 / 1,871 |
| `gemini / gemini-3.1-flash-lite` | VECTOR_ONLY | 24 | 18/24 0.750 (0.55-0.88) | 0.763 (0.58-0.93) | 0.860 / 0.434 | 1.000 | 0 | 6662 | 14,746 / 1,671 |
| `nvidia / nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` | HYBRID_GRAPH | 24 | 19/24 0.792 (0.60-0.91) | 0.816 (0.65-0.95) | 1.000 / 0.632 | 1.000 | 0 | 11534 | 9,265 / 7,913 |
| `nvidia / nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` | VECTOR_ONLY | 24 | 16/24 0.667 (0.47-0.82) | 0.579 (0.37-0.79) | 0.754 / 0.404 | 1.000 | 0 | 13186 | 15,102 / 9,841 |
| `groq / openai/gpt-oss-120b` | HYBRID_GRAPH | 24 | 18/24 0.750 (0.55-0.88) | 0.746 (0.56-0.91) | 0.989 / 0.614 | 1.000 | 0 | 2661 | 10,006 / 4,467 |
| `groq / openai/gpt-oss-120b` | VECTOR_ONLY | 24 | 15/24 0.625 (0.43-0.79) | 0.579 (0.37-0.79) | 0.816 / 0.417 | 1.000 | 0 | 2700 | 15,251 / 5,046 |

Intervals are 95% Wilson intervals for correctness and percentile bootstrap
intervals for required-fact coverage over answerable cases. `n` counts
retrieval/refusal cases per mode (governance cases stay deterministic and are
excluded from live synthesis). Full machine-generated output:
`uv run python -m scripts.summarize_live`.

### External baseline: offline BM25 (retrieval-only, $0)

Pure-Python Okapi BM25 (`k1=1.5`, `b=0.75`, lowercase alphanumeric tokens)
over the **same latest-version chunks** (`120`/`16` token windows, `top_k=5`)
and golden cases, with no services, embeddings, or synthesis. Combined evidence
metrics include expected graph edges, which BM25 cannot retrieve; chunk-only
metrics evaluate only answerable cases with at least one expected chunk
(edge-only cases excluded from the denominator); path recall is `0.0` by
construction.

| Suite | Answerable | Evidence R / P (combined) | Chunk-only R / P | Path R |
| --- | ---: | ---: | ---: | ---: |
| Acme Cloud | 24 | 0.441 / 0.313 | 0.917 / 0.313 | 0.000 |
| Vault Challenge | 11 | 0.269 / 0.200 | 0.652 / 0.200 | 0.000 |
| Supply-chain | 19 | 0.447 / 0.232 | 0.842 / 0.232 | 0.000 |

Against the same combined expected-evidence sets, BM25 recall is close to
vector-only (`0.469` / `0.145` / `0.434`) and far below hybrid (`1.000` on all
three). Report: `evals/results/bm25_baseline.json`; rerun with
`make baseline-bm25`.

### Independent judge calibration (required-fact audit, 2026-12-28, not a CI gate)

The deterministic required-fact check is a case-insensitive substring test. To
audit it, a pre-frozen sample of 60 live `HYBRID_GRAPH` answers
(`evals/judge_calibration_sample.json`: 10 answerable cases each from Vault and
supply-chain × 3 generator models) was re-scored by a different provider's
judge model (`temperature=0.0`, one binary verdict per required fact). Gemini
answers were judged by NVIDIA, NVIDIA answers by Gemini, and Groq answers were
split 5/5 per suite. The run used 61 free-tier calls against a hard cap of 75,
and per-call verdicts are cached under the gitignored
`evals/results/judge_cache/`.

| Slice | Cases | Facts | Fact agreement | Cohen's κ | Det. cov | Judge cov | Δ | Judge-only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Overall | 60 | 105 | 0.933 | 0.762 | 0.839 | 0.886 | +0.047 | 7 |
| Gemini answers | 20 | 35 | 1.000 | 1.000 | 0.933 | 0.933 | 0.000 | 0 |
| NVIDIA answers | 20 | 35 | 0.914 | 0.720 | 0.783 | 0.842 | +0.058 | 3 |
| Groq answers | 20 | 35 | 0.886 | 0.650 | 0.800 | 0.883 | +0.083 | 4 |
| Vault Challenge | 30 | 51 | 0.902 | 0.738 | 0.756 | 0.822 | +0.067 | 5 |
| Supply-chain | 30 | 54 | 0.963 | 0.780 | 0.922 | 0.950 | +0.028 | 2 |

All 7 factual disagreements were **judge-only** (deterministic `0`, judge `1`);
there were no deterministic-only disagreements. The judge credited normalized
or paraphrased answers that the substring check missed, for example
`org.springframework:spring-webmvc@4.3.22.RELEASE` for the required fact
`Maven:org.springframework:spring-webmvc@4.3.22.RELEASE`, and Vault narrative
labels such as "payroll store" / "generated account" / "client token" for
`Payroll Database` / `Dynamic Database Credential` / `Vault Token`. This
suggests deterministic coverage is conservative on these hybrid answers, though
it is a 60-answer audit of one mode rather than a full correctness benchmark.
Report: `evals/results/judge_calibration.json`; rerun with
`make judge-calibration-dry` / `make judge-calibration`.

### What these results do and do not show

- **The runtime is still Hybrid GraphRAG.** Offline BM25 is an external
  evaluation baseline only (`evals/bm25.py` / `scripts/run_bm25_baseline.py`)
  and is never used by the agent, API, MCP server, or ingestion pipeline. It
  exists to show where simpler lexical retrieval competes.
- **Where the graph layer earns its keep:** relational and multi-hop retrieval.
  Hybrid recovers every expected path (`path_recall 1.000` vs `0.000` for both
  vector-only and BM25) and has higher deterministic evidence precision
  (`0.510–0.685` vs `0.091–0.325` vector-only and `0.200–0.313` BM25). On live
  Vault bridge questions, hybrid also improves answer accuracy and
  required-fact coverage over vector-only (for example Gemini `10/13` vs `7/13`
  and `0.909` vs `0.545`). Simpler single-hop questions are different: on Acme
  live synthesis, hybrid and vector-only correctness are identical for all
  three models, and BM25 chunk-only recall is high (`0.917` Acme, `0.842`
  supply-chain).
- **No universal GraphRAG claim:** deterministic hybrid evidence recall of
  `1.000` is partly structural — expected evidence includes graph edges and
  paths that only hybrid mode can return, while BM25's combined recall is capped
  because it cannot return edges. These fixtures support a narrower claim
  (representation choices help relationship-heavy questions), not that graphs
  are always necessary. The project is positioned as a well-engineered hybrid
  retrieval system with transparent baselines, and no MultiHop-RAG suite or
  ontology expansion is planned.

### CI regression gate (recorded fixtures)

Replayed synthesis uses committed recordings: `upstage/solar-mini-4-5:free`
for Acme Cloud and Vault, and `nvidia/nemotron-3.5-super-vl:free` for the
supply-chain suite. Token counts and latencies are deterministic replay
measurements, not hosted-model uptime claims.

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
| p50 / p95 latency | 29 / 112 ms | 14 / 15 ms |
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
| p50 / p95 latency | 46 / 177 ms | 24 / 30 ms |
| Prompt / completion tokens | 4,382 / 714 | 9,182 / 1,630 |

**Supply-chain** — 16 documents (five pinned dependency graphs, nine OSV
advisories, and two CISA KEV snapshots); 24 retrieval/refusal cases per mode
(19 answerable, 5 unanswerable) plus 2 governance cases. See
[the supply-chain case study](docs/case-study-supply-chain.md).

| Metric | Hybrid GraphRAG | Vector-only |
| --- | ---: | ---: |
| Evidence recall / precision | **1.000** / 0.685 | 0.434 / 0.221 |
| Path recall | **1.000** | **0.000** |
| Citation precision / recall | 0.989 / 0.921 | 0.807 / 0.434 |
| Required-fact coverage | **1.000** | 0.833 |
| Refusal accuracy / false refusals | 1.000 / **0.000** | 1.000 / 0.105 |
| Stale answers / forbidden-fact hits | **0 / 0** | **0 / 0** |
| Unsupported citations | **0** | **0** |
| p50 / p95 latency | 27 / 39 ms | 14 / 16 ms |
| Prompt / completion tokens | 9,265 / 13,179 | 15,102 / 15,546 |

Hybrid retrieval recovers every expected evidence item and all multi-hop bridge
paths while vector-only recovers no complete paths. Tuned path ranking and
selection raised Acme evidence precision from 0.329 to 0.583 and Vault evidence
precision from 0.182 to 0.510; deterministic path-citation narrowing raised
Vault citation precision from 0.382 to 0.721 while keeping unsupported
citations at zero. The supply-chain suite additionally exercises exact-version
hard boundaries, stale KEV supersession, and version-trap refusals.

## Known limitations & failure analysis

The deterministic verifier is lexical/structural, not a natural-language
entailment model. It strips claims whose citations are absent from retrieved
evidence and rejects unsupported numbers, durations, versions, identifiers,
and named entities, but it cannot detect every salient omission. The
supply-chain bridge case shows the gap: all three models retrieve and cite the
expected evidence, yet omit or shorten the intermediate
`cloudfoundry-identity-model@4.30.0` fact in their prose.

The tables below rank the three worst hybrid cases per suite across the
complete live reports (lowest required-fact coverage, then citation
precision/recall). They are real failures, not cherry-picked successes.

#### Acme Cloud

| Model | Case | Category | Fact cov | Cit. P / R | Flags |
| --- | --- | --- | ---: | ---: | --- |
| `gemini / gemini-3.1-flash-lite` | `multi-gateway-ledger-retention` | multi_hop | 0.500 | 0.667 / 1.000 | incorrect |
| `groq / openai/gpt-oss-120b` | `multi-gateway-ledger-retention` | multi_hop | 0.500 | 1.000 / 0.167 | incorrect |
| `nvidia / nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` | `single-gateway-targets` | single_hop | 0.500 | 1.000 / 0.333 | incorrect |

#### Vault Challenge

| Model | Case | Category | Fact cov | Cit. P / R | Flags |
| --- | --- | --- | ---: | ---: | --- |
| `groq / openai/gpt-oss-120b` | `ambiguous-lease-ownership` | ambiguous | 0.000 | 0.500 / 0.333 | incorrect |
| `nvidia / nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` | `ambiguous-lease-ownership` | ambiguous | 0.000 | 1.000 / 0.333 | incorrect |
| `nvidia / nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` | `single-audit-device-log` | single_hop | 0.000 | 1.000 / 0.500 | incorrect |

#### Supply-chain

| Model | Case | Category | Fact cov | Cit. P / R | Flags |
| --- | --- | --- | ---: | ---: | --- |
| `gemini / gemini-3.1-flash-lite` | `single-sharp-libheif` | single_hop | 0.000 | 1.000 / 0.500 | incorrect |
| `nvidia / nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` | `multi-geode-spring-version` | multi_hop | 0.000 | 1.000 / 0.500 | incorrect |
| `nvidia / nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` | `single-mlflow-authz` | single_hop | 0.000 | 1.000 / 0.500 | incorrect |

Other scope limits:

- **No universal GraphRAG claim:** these results support a narrower claim that
  representation choices help relationship-heavy retrieval, not that graphs are
  always necessary; see
  [What these results do and do not show](#what-these-results-do-and-do-not-show).
- **Ingestion boundary:** raw public datasets (for example MultiHop-RAG) are
  not ingested directly. `IngestionPipeline.ingest` / `POST /v1/ingest` require
  explicit `IngestionDocument` entities and edges, and the closed ontology
  (`Entity | Component | Policy | Record`; `DEPENDS_ON | GOVERNED_BY |
  CONTAINS | AFFECTS`) is intentional. Extraction from raw prose is an upstream
  adapter job; see [docs/evaluation.md](docs/evaluation.md).
- The BM25 baseline measures retrieval only: it has no graph edges, no
  synthesis, and no refusal behavior, so its combined recall is capped by
  expected edges.
- The judge calibration audits required-fact coverage on 60 hybrid answers
  from two suites and three models only. It is not a correctness, citation, or
  refusal benchmark, and the LLM judge itself can credit loose paraphrases.
- Live free-tier results test synthesis over cached embeddings, not live
  embedding calls, provider uptime, or continuous availability. Free-tier
  quotas and model IDs change without notice.
- The Acme corpus is synthetic and small by design; it is a regression gate,
  not a statistical benchmark. Vault and supply-chain fixtures are compact,
  point-in-time snapshots whose raw sources stay local-only and are audited
  through committed provenance hashes and selectors.
- Free-tier data policies differ (Gemini may use free-tier inputs to improve
  Google products); only public suite data belongs on free tiers.
- See [docs/evaluation.md](docs/evaluation.md) for metric definitions and the
  [supply-chain case study](docs/case-study-supply-chain.md) for provenance.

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
The `#demo` section reads `docs/assets/demo-traces.json`, regenerated with
`make demo-export` (recorded fixtures) or
`make demo-export SOURCE=live PROVIDER=gemini MODEL=gemini-3.1-flash-lite`.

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
