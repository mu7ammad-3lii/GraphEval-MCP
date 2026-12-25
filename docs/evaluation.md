# Evaluation

The evaluation harness supports suite-scoped fixtures selected with
`EVAL_SUITE` (default `acme`):

1. **Acme Cloud regression suite** — a synthetic corpus, 30-case golden
   dataset, committed OpenRouter embedding cache, and recorded synthesis
   outputs.
2. **Vault challenge suite** — 35 real HashiCorp Vault documentation pages with
   strict edge-provenance validation, a canonical entity registry, and
   bridge-entity multi-hop questions where target terms are omitted from the
   query.
3. **Deterministic gates** — ingest each corpus into disposable
   Postgres/Neo4j state, run the graph agent with cached embeddings and replayed
   synthesis, and fail CI when retrieval, citation, or refusal metrics regress.
4. **Live benchmark** — optionally repeats the same cases with live embeddings
   and synthesis and writes a separate report.

## Acme Cloud suite

`evals/corpus/acme_cloud.json` contains 11 synthetic documents covering 10
unique document IDs (the ledger runbook has v1 and v2). The corpus deliberately
mixes single-hop, multi-hop, ambiguous, and unanswerable questions over the
ontology `Entity | Component | Policy | Record` and relations
`DEPENDS_ON | GOVERNED_BY | CONTAINS | AFFECTS`.

`evals/golden_dataset.json` contains 30 cases:

| Category | Cases | Purpose |
| --- | --- | --- |
| `single_hop` | 8 | direct entity/relationship retrieval |
| `multi_hop` | 12 | bounded graph paths across 2–4 relations |
| `ambiguous` | 4 | alias-based linking without over-linking |
| `unanswerable` | 4 | refusal gate and empty-evidence handling |
| `governance` | 2 | local policy routing and approval/rejection |

Each retrieval case records expected evidence as semantic references (document
chunk or graph edge), expected query-linked entities, required answer facts, and
for multi-hop cases the exact expected edge sequence. The harness resolves those
references to IDs at runtime, so fixtures are stable across database IDs.

## Vault challenge suite

The challenge suite lives under `evals/suites/vault/`:

- `corpus.json` — 35 real pages from `developer.hashicorp.com/vault/docs/`,
  kept to at most 2,000 tokens per document, with 43 deduplicated canonical
  edges across 24 registered entities.
- `entities.json` — canonical entity names, types, and distinctive aliases.
  Generic names such as `token`, `policy`, `role`, or `lease` are rejected as
  standalone canonical entities or aliases.
- `provenance.json` — source URL, fetch timestamp/hash, and local raw path for
  every document, plus a verbatim quote and source URL for every edge.
- `golden_dataset.json` — 15 cases tuned for answer-quality comparison:

| Category | Cases | Purpose |
| --- | --- | --- |
| `multi_hop` | 5 | `bridge-*` questions whose target facts are absent from the query and require 2–3 graph edges |
| `single_hop` | 4 | direct policy/token/lease facts |
| `ambiguous` | 2 | similar objects requiring disambiguation |
| `unanswerable` | 2 | semantically distant questions that must be refused |
| `governance` | 2 | mutating request requiring approval and read-only audit lookup |

Raw crawled Markdown is stored locally in the gitignored
`evals/suites/vault/raw/` directory and is never committed. Run the strict
validator after editing the suite:

```bash
uv run python -m scripts.validate_eval_suite --suite vault --check-raw
```

It enforces the corpus bounds, unique document/source URIs, canonical entity
types, edge endpoints, digest/quote provenance against the declared 120-token
evidence chunks, golden references/paths, bridge fact omissions, and the
absence of raw-page or secret artifacts in git.

The Vault bridge cases compare answer quality, not only retrieval paths: the
gate checks that Hybrid GraphRAG required-fact coverage on the five `bridge-*`
multi-hop cases exceeds vector-only coverage by at least 0.2 while retaining
zero unsupported citations.

## Deterministic data

Both gates need no OpenRouter key at test time:

- `evals/embeddings/openrouter-text-embedding-3-small.json.gz` (Acme) and
  `evals/suites/vault/embeddings/openrouter-text-embedding-3-small.json.gz`
  (Vault) store corpus and query vectors from OpenRouter
  `openai/text-embedding-3-small`, keyed by model and text hash. Each cache also
  stores the corpus SHA-256, so stale fixtures fail loudly.
- `evals/recordings/synthesis.json` (Acme) and
  `evals/suites/vault/recordings/synthesis.json` (Vault) store the model, query,
  evidence fingerprint, answer, claims, citation IDs, confidence, and token
  counts for every replayed answer. The recording key is the model ID, query,
  and sorted evidence IDs; any retrieval change that alters the evidence set
  requires a new recording.

Run `make eval-embeddings` / `make eval-challenge-embeddings` after changing corpus
chunks, and `make record-eval-synthesis` / `make record-challenge-synthesis`
after changing retrieval or golden queries. Both require an LLM endpoint and
credentials. The recording script resumes existing entries and retries
rate-limited or unparseable responses.

Both suites' recordings use the free `upstage/solar-mini-4-5:free` model with
JSON mode and a 2500-token ceiling (`EVAL_LLM_MAX_TOKENS`). Fixtures can be
refreshed through any compatible OpenAI endpoint after retrieval changes.
Synthesis returns concise atomic claims with prompt-only aliases such as
`[E1]`, which the server maps to retrieved `chunk:<uuid>`, `edge:<uuid>`, or
`path:<path-id>` IDs. Bare evidence UUIDs from a model are normalized to their
prefixed ID. The deterministic verifier accepts only retrieved citations,
strips claims whose numbers, durations, versions, identifiers, quoted terms,
named entities, or content are not supported by the cited text, and renders the
final answer solely from verified claims. Before grounding, it narrows each
broad `path:` citation to the contiguous graph edge span matching the claim's
entities (or the best adjacent edge) plus each selected edge's backing chunk,
falling back to the original path citation if the narrowed set cannot ground
the claim.

The retrieval context is a ceiling, not a target. Paths are anchored at linked
query entities when available and ranked by endpoint and path token overlap
(including focus-clause and residual query tokens after removing linked entity
names), linked-node coverage, backing-chunk similarity, and length. Contained
subpaths are deduplicated after selection. `RETRIEVAL_MAX_PATHS` (default 4)
and `RETRIEVAL_MAX_PATHS_PER_ENTITY` (default 3) bound the selected paths;
hybrid mode emits those paths plus their backing chunks, falling back to the top
`RETRIEVAL_FALLBACK_CHUNKS` (default 2) vector chunks only when no path is
available. Vector-only mode keeps the top-k chunks. Context telemetry records
candidate path count, selected paths, item count, and token estimate.

## Graph document-version supersession

`canonical_edges` records the owning `document_id` and `doc_version` for every
edge. The ingestion pipeline ignores stale out-of-order document versions; a
newer version updates matching triples, inserts new edges, and emits delete
outbox events for edges absent from the new version. The projector applies
those deletes by edge ID, so Neo4j graph retrieval always serves the active
latest-version relationships. The `0004_edge_document_versions` migration
backfills ownership from `document_chunks` and adds the supporting constraint
and index.

## Metrics

| Metric | Definition | Gate |
| --- | --- | --- |
| Evidence recall | fraction of expected chunks/edges present in retrieved evidence | Acme must be 1.0; Vault hybrid must be >=0.9 |
| Evidence precision | expected evidence / retrieved evidence | reported; Vault hybrid must be >=0.5 |
| Entity coverage | expected query-linked entities actually linked | reported |
| Path recall | expected multi-hop edge sequences retrieved contiguously | Acme must be 1.0; Vault hybrid must be >=0.9; Vault vector-only must be 0.0 |
| Citation precision | expected evidence among cited evidence | reported; Vault hybrid must be >=0.7; supported citations enforced |
| Citation recall | expected evidence cited by the answer | Acme must be >0 for answerable cases |
| Unsupported citations | cited IDs absent from retrieved evidence | must be 0 |
| Required-fact coverage | required answer facts present in the answer text | Acme must be >=0.75 for answerable cases; Vault bridge hybrid recovery gate |
| Refusal accuracy | unanswerable cases correctly refused | must be 1.0 |
| False-refusal rate | answerable cases incorrectly refused | must be 0.0 |
| Stability | repeated replay produces identical answers/citations/refusal | must hold |
| Latency, tokens, cost | observational | report-only |

For scoring, a cited `path:<path-id>` is credited through the chunks and edges
stored in that retrieved path item (as well as the path itself for support
checking), so multi-hop citations are graded at atomic evidence granularity.
Credits are applied to the model's chosen evidence, not to unreferenced
retrieved context.

Core metrics fail the gate. Latency, token counts, and cost are written to the
report but do not fail CI.

## Commands

```bash
make eval                            # deterministic Acme gate (requires make up + migrate)
make eval-challenge                  # deterministic Vault challenge gate (requires services)
make benchmark                       # live OpenRouter benchmark (excluded from CI)
make eval-embeddings                 # rebuild the Acme embedding cache
make eval-challenge-embeddings       # rebuild the Vault embedding cache
make record-eval-synthesis           # rebuild the Acme synthesis recordings
make record-challenge-synthesis      # rebuild the Vault synthesis recordings
```

The deterministic gates write `evals/results/ci.json` and
`evals/results/vault_ci.json`; the live benchmarks write
`evals/results/benchmark.json` and `evals/results/vault_benchmark.json`. All
result files are generated artifacts ignored by git. CI uploads the
deterministic reports as artifacts.

## Known limitations

- The Acme corpus is synthetic and small by design; it is a regression gate, not
  a statistical benchmark.
- The Vault corpus is a point-in-time snapshot of official documentation, and
  the raw pages are intentionally local-only; provenance hashes and quotes allow
  auditing the committed corpus text.
- Synthesis recordings are fixtures from free hosted models. They prove the
  agent/verifier/retrieval pipeline is deterministic, not that a particular
  hosted model is always available.
- Grounding checks are deterministic lexical/structural guards, not semantic
  entailment proof; they catch unsupported hard facts and unrelated claims but
  rely on cited evidence and the recorded model for paraphrases.
- Free OpenRouter quotas can exhaust mid-recording. The recorder saves after
  each case, so rerunning it after the daily reset skips existing entries and
  records only what is missing.
