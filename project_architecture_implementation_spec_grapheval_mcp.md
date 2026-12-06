# `GraphEval-MCP`: Hybrid GraphRAG, Deterministic Tooling & Agent Evaluation Engine

## Overview

**`GraphEval-MCP`** is a production-grade Python system that combines **Hybrid GraphRAG** (Neo4j knowledge graph traversal + `pgvector` semantic search), a **Model Context Protocol (MCP)** server with deterministic safety guardrails, and an **automated CI evaluation and tracing harness**.

It solves a core limitation of standard vector RAG: while dense embeddings excel at local semantic similarity, they fail at **multi-hop dependency queries** across interconnected entities (e.g., tracing how a change in one upstream policy, component, or dependency impacts downstream records).

## System Architecture

```
                        ┌───────────────────────────────────────┐
                        │     Clients (Claude Code / Cursor /   │
                        │        FastAPI REST / LangGraph)      │
                        └───────────────────┬───────────────────┘
                                            │ MCP (stdio/SSE) or HTTP
                        ┌───────────────────▼───────────────────┐
                        │         MCP & Tool Gateway            │
                        │  • Pydantic v2 Strict Input Schemas   │
                        │  • Redis Token-Bucket Rate Limiter    │
                        │  • SHA-256 Idempotency Guard          │
                        └──────┬────────────┬────────────┬──────┘
                               │            │            │
              ┌────────────────┘            │            └────────────────┐
              ▼                             ▼                             ▼
┌──────────────────────────┐  ┌──────────────────────────┐  ┌──────────────────────────┐
│   Neo4j Knowledge Graph  │  │  PostgreSQL + pgvector   │  │   Redis State & Cache    │
│  • Typed Ontology Nodes  │  │  • Text Chunk Embeddings │  │  • Idempotency Keys      │
│  • Parameterized Cypher  │  │  • Canonical Entity Index│  │  • Sliding-Window Limits │
└──────────────────────────┘  └──────────────────────────┘  └──────────────────────────┘
                                            │
                        ┌───────────────────▼───────────────────┐
                        │      OpenTelemetry + Eval Harness     │
                        │  • Span Tracing (Retrieval/LLM/Tools) │
                        │  • Golden Dataset Regression Suite    │
                        └───────────────────────────────────────┘

```

## Core Modules & Engineering Design

### 1. Ontology-Constrained Graph Ingestion (`src/ingestion/`)

Unconstrained LLM entity extraction often causes "entity explosion" (duplicate nodes like `"Acme Corp"` vs. `"ACME Corporation"`). The ingestion pipeline enforces strict schema and deduplication controls:

* **Pydantic v2 Extraction Schema:** Forces structured extraction into predefined node labels (`Entity`, `Component`, `Policy`, `Dependency`, `Record`) and typed relationships (`DEPENDS_ON`, `GOVERNED_BY`, `CONTAINS`, `AFFECTS`).

* **Two-Stage Entity Resolution:** Before inserting into Neo4j, extracted entity names are normalized and compared via cosine similarity against canonical entity embeddings stored in `pgvector` (`threshold >= 0.92`), merging duplicates cleanly using `MERGE` in Cypher.

* **Dual-Write Indexing:** Stores raw document chunks with metadata pointers (`entity_ids`) in `pgvector` so graph nodes and unstructured text stay linked.

### 2. Hybrid Retrieval & Reciprocal Rank Fusion (`src/retrieval/`)

Rather than relying on fragile, LLM-generated raw Cypher queries, retrieval combines two deterministic paths:

* **Vector Path (`pgvector`):** Retrieves the top-$k$ semantically relevant text chunks for unstructured context.

* **Graph Path (`Neo4j`):** Resolves query entities to canonical node IDs and executes parameterized, read-only multi-hop Cypher traversals (`1..N` hops) to capture structural dependencies.

* **Fusion & Reranking:** Merges vector chunks and serialized graph paths using **Reciprocal Rank Fusion (RRF)**:
  

  $$
  \text{RRF}(d) = \sum_{r \in R} \frac{1}{k + \text{rank}_r(d)}
  $$

  
  where $k = 60$, producing a unified, grounded context window with explicit source citations.

### 3. Deterministic MCP Server & Tool Guardrails (`src/mcp_server/`)

Built with the official `mcp` Python SDK (`FastMCP`), exposing safe, auditable tools to both the internal `LangGraph` agent and external MCP clients:

* `search_hybrid_context(query: str, hops: int = 2)` — Read-only hybrid retrieval returning ranked chunks and subgraph paths.

* `trace_downstream_impact(entity_id: str, max_depth: int = 3)` — Parameterized Cypher traversal returning all affected downstream nodes and dependency chains.

* `create_impact_alert(target_id: str, severity: str, summary: str, idempotency_key: str)` — State-mutating tool protected by:

  1. **SHA-256 Idempotency:** Prevents duplicate alerts across agent retries.

  2. **Redis Rate Limiting:** Caps tool invocations per session/minute to prevent runaway agent loops.

  3. **Strict Pydantic Validation:** Rejects malformed arguments with actionable error messages so the agent can self-correct.

### 4. LangGraph Routing & Verification Loop (`src/agent/`)

A stateful `LangGraph` workflow that adapts retrieval depth to query complexity:

1. **Query Classifier:** Routes single-fact questions to fast vector lookup, and relational/dependency questions to full hybrid graph traversal.

2. **Synthesizer:** Generates an answer strictly grounded in retrieved node IDs and chunk citations.

3. **Self-Check / Verification Node:** Verifies that every claimed relationship in the draft answer exists in the retrieved subgraph; triggers one targeted re-retrieval if unsupported claims are detected.

### 5. Observability & Golden Evaluation Suite (`evals/` & `src/telemetry/`)

* **OpenTelemetry Instrumentation:** Emits structured spans for `embedding_ms`, `cypher_ms`, `llm_tokens`, and `tool_calls` (compatible with Jaeger, Phoenix, or Langfuse).

* **CI Regression Gate (`pytest`):** Evaluates the pipeline against a curated benchmark split into **Single-Hop** and **Multi-Hop** test cases, measuring:

  * **Context Recall & Entity Coverage** (did traversal hit the ground-truth nodes?)

  * **Faithfulness** (zero hallucinated edges or citations)

  * **Latency (**$p_{95}$**) & Token Cost per Query**

## Repository Structure

```
grapheval-mcp/
├── docker-compose.yml          # Neo4j 5, Postgres 16 (pgvector), Redis 7
├── pyproject.toml              # FastAPI, LangGraph, neo4j, psycopg, mcp, opentelemetry, pytest
├── src/
│   ├── config.py               # Pydantic Settings
│   ├── ingestion/
│   │   ├── schemas.py          # Strict node/edge Pydantic models
│   │   ├── resolver.py         # Embedding-based entity deduplication
│   │   └── pipeline.py         # Chunking + Neo4j MERGE + pgvector upsert
│   ├── retrieval/
│   │   ├── vector_store.py     # pgvector similarity search
│   │   ├── graph_store.py      # Parameterized Neo4j Cypher traversals
│   │   └── hybrid.py           # Reciprocal Rank Fusion (RRF)
│   ├── mcp_server/
│   │   ├── guards.py           # SHA-256 idempotency + Redis rate limiter
│   │   └── server.py           # FastMCP tool definitions
│   ├── agent/
│   │   └── graph.py            # LangGraph router, tool caller & verifier
│   └── api/
│       └── main.py             # FastAPI endpoints (/ingest, /query, /health)
├── evals/
│   ├── golden_dataset.json     # Single-hop & multi-hop Q&A with expected graph paths
│   └── test_evals.py           # Automated recall, faithfulness & latency assertions
└── README.md                   # Architecture diagram, benchmark table & setup guide

```

## Implementation Roadmap

1. **Phase 1 — Infrastructure & Schema:** Spin up `docker-compose.yml` (`Neo4j`, `pgvector`, `Redis`), define the Pydantic ontology, and implement the entity-resolved ingestion pipeline.

2. **Phase 2 — Hybrid Retriever & MCP Server:** Implement parameterized Cypher queries, RRF fusion, and the `FastMCP` server wrapped with Redis rate limiting and SHA-256 idempotency guards.

3. **Phase 3 — LangGraph Agent & FastAPI:** Wire the query router, verification node, and REST API endpoints with OpenTelemetry tracing.

4. **Phase 4 — Benchmarks & Documentation:** Run the `pytest` eval suite comparing **Vector-Only vs. Hybrid GraphRAG** on multi-hop queries and publish the benchmark metrics in `README.md`.