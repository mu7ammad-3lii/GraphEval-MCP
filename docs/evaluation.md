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
3. **Supply-chain suite** — version-pinned dependency graphs, OSV advisories,
   and superseding CISA KEV catalog snapshots covering exact-version transitive
   exposure, version traps, and stale-answer refusal.
4. **Deterministic gates** — ingest each corpus into disposable
   Postgres/Neo4j state, run the graph agent with cached embeddings and replayed
   synthesis, and fail CI when retrieval, citation, or refusal metrics regress.
5. **Live benchmark** — optionally repeats the same cases with **live
   synthesis over cached embeddings** (`scripts/run_live_benchmark.py`) and
   writes a separate report. The runner is resumable: every new model response
   is cached on disk, quota stops exit `3` with a `partial` report, and reruns
   resume from the cache. `make benchmark` remains the legacy OpenRouter pytest
   path (now also using cached embeddings).
6. **Offline BM25 baseline** — a network-free, retrieval-only lexical baseline
   (`evals/bm25.py`, `scripts/run_bm25_baseline.py`) over the same latest-version
   chunks and golden cases. It is not an agent run and never gates CI.
7. **Independent judge calibration** — a pre-frozen cross-provider audit of
   required-fact coverage on 60 live hybrid answers
   (`scripts/run_judge_calibration.py`), capped at 75 free-tier API calls and
   never gating CI.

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

## Supply-chain suite

The supply-chain suite lives under `evals/suites/supply_chain/` and is built
from local, gitignored Kaggle archives and cached OSV detail records:

- Dependency graph: `darkmatternet/open-source-supply-chain-risk-graph`
  (pinned dependency nodes/edges for Cloud Foundry Identity Server 4.30.0,
  Apache Geode Core 2.0.2, Next.js 16.3.1, Transformers 5.15.0, and MLflow
  3.15.1).
- Advisories: selected OSV/GHSA records joined at pinned package versions
  (including Spring4Shell, Commons IO, sharp/libheif, semver ReDoS, MLflow
  authorization bypass, and MLflow scorer deserialization).
- KEV snapshots: `thedevastator/cisa-known-vulnerabilities-and-exploits-catalogu`
  (2022-07-04) as `kev-catalog-snapshots` `doc_version=1` and
  `kaitoland/cisa-known-exploited-vulnerabilities-kev` (2026-10-12) as
  `doc_version=2`.

The committed fixtures are:

- `corpus.json` — 16 documents across 15 document IDs: five pinned dependency
  documents, nine OSV advisory documents, and two versions of the KEV catalog.
- `entities.json` — 68 canonical entities, including version-pinned package
  components such as `npm:sharp@0.35.3`, advisory `Record` entries, and the
  `CISA KEV Catalog` `Policy`.
- `provenance.json` — source dataset/archive SHA-256 hashes, selected graph row
  selectors, OSV record hashes, document text hashes/chunk counts, and verbatim
  edge quotes with chunk indexes.
- `golden_dataset.json` — 26 cases:

| Category | Cases | Purpose |
| --- | --- | --- |
| `single_hop` | 11 | exact-version advisory and latest KEV status checks |
| `multi_hop` | 6 | pinned transitive dependency chains, including 3 `bridge-*` questions |
| `ambiguous` | 2 | multiple advisories affecting one pinned package |
| `unanswerable` | 5 | 4 explicit version traps plus one semantically distant query |
| `governance` | 2 | mutating KEV exception requiring approval and read-only lookup |

Raw Kaggle archives and full OSV responses stay under the gitignored
`evals/suites/supply_chain/raw/` directory. The builder records only compact
derived fixtures and provenance hashes:

```bash
PYTHONPATH=. uv run python scripts/build_supply_chain_suite.py
uv run python -m scripts.validate_eval_suite --suite supply_chain --check-raw
```

The validator checks registry uniqueness/canonical spelling, corpus structure,
source archive/OSV record hashes, document text hashes and chunk counts,
verbatim edge quotes/chunk indexes, complete authorship-to-provenance coverage,
golden references/paths, bridge fact omissions, governance fields, tracked-raw
exclusion, and secret scanning.

Explicit `name@version` package identities are hard boundaries during entity
resolution, review linkage, and query matching, so sibling versions such as
`Maven:org.springframework:spring-beans@4.3.22.RELEASE` and `...@6.1.21` never
auto-merge under the similarity threshold. A query that names a version absent
from the corpus is refused instead of answering from a neighboring version.
Structured vulnerability IDs (`CVE-*`, `GHSA-*`, `PYSEC-*`, `RUSTSEC-*`,
`OSV-*`) are likewise isolated by a hard identity guard.

KEV supersession is catalog-wide: ingesting `doc_version=2` replaces active v1
edges in Neo4j, latest-only vector search excludes v1 chunks, and the removed
`CVE-2022-31460` entry is represented only by the v2 removal note. Golden cases
can declare `forbidden_facts` such as the stale 2022 due date or stale old due
date; any forbidden fact in an answer marks the case as a stale answer and
fails correctness. The gate requires `stale_answer_rate == 0` and
`forbidden_fact_hits == 0` in addition to the retrieval/citation thresholds.

## Deterministic data

All gates need no OpenRouter key at test time:

- `evals/embeddings/openrouter-text-embedding-3-small.json.gz` (Acme),
  `evals/suites/vault/embeddings/openrouter-text-embedding-3-small.json.gz`
  (Vault), and
  `evals/suites/supply_chain/embeddings/openrouter-text-embedding-3-small.json.gz`
  (supply chain) store corpus and query vectors from OpenRouter
  `openai/text-embedding-3-small`, keyed by model and text hash. Each cache also
  stores the corpus SHA-256, so stale fixtures fail loudly.
- `evals/recordings/synthesis.json` (Acme),
  `evals/suites/vault/recordings/synthesis.json` (Vault), and
  `evals/suites/supply_chain/recordings/synthesis.json` (supply chain) store the
  model, query, evidence fingerprint, answer, claims, citation IDs, confidence,
  and token counts for every replayed answer. The recording key is the model ID,
  query, and sorted evidence IDs; any retrieval change that alters the evidence
  set requires a new recording. The recorded `model_id` is the actual model
  requested during recording and is never rewritten to match another suite.

Run `make eval-embeddings` / `make eval-challenge-embeddings` /
`make eval-supply-chain-embeddings` after changing corpus chunks, and
`make record-eval-synthesis` / `make record-challenge-synthesis` /
`make record-supply-chain-synthesis` after changing retrieval or golden queries.
All require an LLM endpoint and credentials. The recording script resumes
existing entries and retries rate-limited or unparseable responses.

The Acme and Vault recordings use the free `upstage/solar-mini-4-5:free` model;
the supply-chain recording uses the free `nvidia/nemotron-3.5-super-vl:free`
model available at recording time, in JSON mode with a 2500-token ceiling
(`EVAL_LLM_MAX_TOKENS`). Fixtures can be refreshed through any compatible
OpenAI endpoint after retrieval changes, and each recording preserves the
actual model ID it used.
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

When a linked query entity pins an explicit `name@version`, selection keeps
complete version-resolved transitive chains: distinct backing-chunk support is
summed, chain length is not penalized, and a longer extension replaces an
already selected prefix so per-entity caps cannot crowd out a transitive
advisory path. This mode is scoped to explicit version identities and does not
alter Acme/Vault path selection.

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
| Evidence recall | fraction of expected chunks/edges present in retrieved evidence | Acme must be 1.0; Vault/supply-chain hybrid must be >=0.9 |
| Evidence precision | expected evidence / retrieved evidence | reported; Vault hybrid must be >=0.5 |
| Entity coverage | expected query-linked entities actually linked | reported |
| Path recall | expected multi-hop edge sequences retrieved contiguously | Acme must be 1.0; Vault/supply-chain hybrid must be >=0.9; Vault vector-only must be 0.0 |
| Citation precision | expected evidence among cited evidence | reported; Vault/supply-chain hybrid must be >=0.7; supported citations enforced |
| Citation recall | expected evidence cited by the answer | Acme must be >0 for answerable cases |
| Unsupported citations | cited IDs absent from retrieved evidence | must be 0 |
| Required-fact coverage | required answer facts present in the answer text | Acme must be >=0.75 for answerable cases; supply-chain hybrid must be >=0.9; bridge hybrid gain >=0.2 |
| Stale-answer rate | forbidden stale facts present in answers | supply-chain must be 0.0 |
| Forbidden-fact hits | count of stale facts matched in answers | supply-chain must be 0 |
| Refusal accuracy | unanswerable cases correctly refused | must be 1.0, including all supply-chain version traps |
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

## External baseline: offline BM25 (retrieval-only)

`evals/bm25.py` / `scripts/run_bm25_baseline.py` provide a pure-Python Okapi
BM25 baseline (`k1=1.5`, `b=0.75`, lowercase `[a-z0-9]+` tokenizer) that
requires no services, embedding API, or LLM calls. To stay
comparable with vector-only retrieval it:

- indexes only the latest `doc_version` per `document_id` (same latest-version
  filter as `PostgresVectorStore`);
- reuses `chunk_text` with the suite's `120`-token / `16`-overlap chunking and
  retrieves at most `retrieval_vector_top_k = 5` positive-scoring chunks;
- produces no graph edges, so multi-hop `path_recall` is `0.0` by construction.

Because BM25 returns chunks only, **combined** evidence recall/precision use
the same expected evidence (chunks plus edges) as the vector-only and hybrid
tables above: expected edges can never be retrieved. **Chunk-only**
recall/precision evaluate only answerable cases with at least one expected
chunk; edge-only cases are excluded from that denominator instead of being
scored `1.0`. Chunk-only precision equals combined precision here because the
retrieved set contains only chunks.

| Suite | Answerable | Evidence R / P (combined) | Chunk-only R / P | Path R |
| --- | ---: | ---: | ---: | ---: |
| Acme Cloud | 24 | 0.441 / 0.313 | 0.917 / 0.313 | 0.000 |
| Vault Challenge | 11 | 0.269 / 0.200 | 0.652 / 0.200 | 0.000 |
| Supply-chain | 19 | 0.447 / 0.232 | 0.842 / 0.232 | 0.000 |

Against the same combined evidence sets, offline BM25 recall is close to
vector-only recall (Acme `0.469`, Vault `0.145`, supply-chain `0.434`) and far
below hybrid recall (`1.000` on all three). Its chunk retrieval is strongest on
Acme (`0.917` chunk recall) and supply-chain (`0.842`), while Vault's semantic
bridge questions are hardest for both vector-only and lexical retrieval. The
full per-case report is committed at `evals/results/bm25_baseline.json`; rerun
it with `make baseline-bm25`.

## Independent judge calibration (not a CI gate)

The deterministic required-fact check is lexical: `fact.lower() in
answer.lower()` for every required fact. To audit that check without changing
the CI metric, `evals/judge_calibration.py` and
`scripts/run_judge_calibration.py` re-score a pre-frozen sample
(`evals/judge_calibration_sample.json`) of complete live `HYBRID_GRAPH`
answers from Vault and supply-chain:

- 10 answerable cases per suite × 3 generator models (`gemini`, `nvidia`,
  `groq`) = 60 answers. Vault includes all 10 answerable cases with required
  facts (`ambiguous-agent-or-proxy` has none and is excluded); supply-chain is
  stratified as 4 `multi_hop`, 2 `ambiguous`, and 4 `single_hop` cases.
- Cross-provider assignment: Gemini answers are judged by the NVIDIA judge
  model, NVIDIA answers by the Gemini judge model, and each suite splits Groq
  answers 5/5 between the two judges. No model judges its own output.
- The judge sees only the question, candidate answer, and numbered required
  facts, and must return a JSON list of binary verdicts at `temperature=0.0`.
  The system prompt and template are versioned by a SHA-256 hash recorded in
  the report.
- Each attempt increments a persisted ledger in the gitignored
  `evals/results/judge_cache/cache.json` before the request; the runner refuses
  to exceed 75 calls. Verdicts are cached per judge/model/content key, so a
  quota-stopped run resumes without repeating completed calls. The run is not
  part of `make test-ci`.

Results (60/60 cases, 105 required-fact decisions, 61 API calls used):

| Slice | Cases | Facts | Fact agreement | Cohen's κ | Det. cov | Judge cov | Δ | Judge-only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Overall | 60 | 105 | 0.933 | 0.762 | 0.839 | 0.886 | +0.047 | 7 |
| Gemini answers | 20 | 35 | 1.000 | 1.000 | 0.933 | 0.933 | 0.000 | 0 |
| NVIDIA answers | 20 | 35 | 0.914 | 0.720 | 0.783 | 0.842 | +0.058 | 3 |
| Groq answers | 20 | 35 | 0.886 | 0.650 | 0.800 | 0.883 | +0.083 | 4 |
| Vault Challenge | 30 | 51 | 0.902 | 0.738 | 0.756 | 0.822 | +0.067 | 5 |
| Supply-chain | 30 | 54 | 0.963 | 0.780 | 0.922 | 0.950 | +0.028 | 2 |

Per-fact agreement was 98/105 and case-coverage agreement was 53/60. All 7
disagreements were judge-only (deterministic `0`, judge `1`); there were no
deterministic-only disagreements. The judge credited canonicalized identifiers
and paraphrases that the substring rule missed—for example Groq's
`org.springframework:spring-webmvc@4.3.22.RELEASE` for the required fact
`Maven:org.springframework:spring-webmvc@4.3.22.RELEASE`, and Vault narrative
phrases ("payroll store", "generated account", "client token") for required
labels (`Payroll Database`, `Dynamic Database Credential`, `Vault Token`).
Deterministic coverage is therefore conservative on this sample.

Caveats: the judge is itself an LLM and may credit loose paraphrases; the
sample covers only hybrid answers from two suites and three models, and audits
required-fact coverage rather than answer correctness, citation validity, or
refusal behavior. The deterministic check remains the CI gate and the reporting
metric. The full per-answer verdicts and disagreement list are committed at
`evals/results/judge_calibration.json`; rerun with `make judge-calibration-dry`
(no network) or `make judge-calibration`.

## Ingestion boundary: closed ontology and extraction

Public datasets such as MultiHop-RAG cannot be ingested directly. The runtime
entry points (`IngestionPipeline.ingest` and `POST /v1/ingest`) accept a
validated `IngestionDocument` with explicit ontology-constrained entities and
edges, and the evaluation loader (`load_corpus` / `load_golden`) expects
fixture-shaped `CorpusFile` and `GoldenDataset` JSON with chunk/edge evidence
references and expected paths. Once converted, chunking, embedding lookup,
entity resolution, transactional persistence, outbox projection, retrieval,
and scoring run automatically.

The closed ontology (`Entity | Component | Policy | Record` and
`DEPENDS_ON | GOVERNED_BY | CONTAINS | AFFECTS`) is intentional: it is enforced
by Pydantic schemas, PostgreSQL constraints, and graph-store path validation.
Extraction from raw prose or public QA datasets is therefore an upstream
adapter responsibility (for example `scripts/build_supply_chain_suite.py`), not
part of the deterministic transactional ingestion pipeline. A future public
suite would need a dedicated builder with a frozen subset, provenance, audited
entity/edge extraction, evidence-to-chunk alignment, golden-case conversion,
and its own embedding cache. The current decision is not to add a full
MultiHop-RAG graph suite without a narrower research goal, because hand-built
graphs and required paths would measure the adapter rather than provide
independent external validation.

## Commands

```bash
make baseline-bm25                    # offline BM25 retrieval-only baseline (no services/keys)
make judge-calibration-dry            # show planned judge calls and cache hits
make judge-calibration                # cross-provider judge calibration (free keys, cap 75 calls)
make eval                            # deterministic Acme gate (requires make up + migrate)
make eval-challenge                  # deterministic Vault challenge gate (requires services)
make eval-supply-chain               # deterministic supply-chain gate (requires services)
make benchmark                       # live OpenRouter pytest benchmark (excluded from CI)
make list-presets                    # show free-tier live provider presets
make live-dry SUITE=supply_chain PROVIDER=gemini MODEL=<model-id>
make live SUITE=supply_chain PROVIDER=gemini MODEL=<model-id>
make demo                            # offline supply-chain walkthrough (requires services)
make demo DEMO_ARGS=--live            # same walkthrough from the cached live synthesis
make demo-export                     # regenerate docs/assets/demo-traces.json from fixtures
make demo-export SOURCE=live PROVIDER=gemini MODEL=<model-id>  # cache-only live export
make live-summary                   # markdown tables/failures from complete live reports
uv run python -m scripts.summarize_live
make eval-embeddings                 # rebuild the Acme embedding cache
make eval-challenge-embeddings       # rebuild the Vault embedding cache
make eval-supply-chain-embeddings    # rebuild the supply-chain embedding cache
make record-eval-synthesis           # rebuild the Acme synthesis recordings
make record-challenge-synthesis      # rebuild the Vault synthesis recordings
make record-supply-chain-synthesis   # rebuild the supply-chain synthesis recordings
```

The deterministic gates write `evals/results/ci.json`,
`evals/results/vault_ci.json`, and `evals/results/supply_chain_ci.json`; the
legacy live pytest path writes `evals/results/benchmark.json`,
`evals/results/vault_benchmark.json`, and
`evals/results/supply_chain_benchmark.json`. Generated results are ignored by
git except finalized live runner reports under
`evals/results/live/<suite>__<provider>__<model-slug>.json`, the BM25 baseline
`evals/results/bm25_baseline.json`, and the judge calibration report
`evals/results/judge_calibration.json`; disposable caches stay under
`evals/results/live/cache/` and `evals/results/judge_cache/` and remain local.
CI uploads the deterministic reports as artifacts. `scripts/summarize_live.py` reads only
complete reports with `metadata.remaining_calls == 0`, prints partial-run warnings to stderr,
and computes Wilson intervals for correctness plus bootstrap mean intervals for
required-fact coverage.

## Replay demo traces

`evals/demo_cases.json` pins the curated cases shown in the site's `#demo`
section (supply-chain bridge cases, the version trap, one Vault bridge case, and
one Acme multi-hop case, both retrieval modes when available).
`scripts/export_demo_traces.py` runs the same harness over cached embeddings and
writes `docs/assets/demo-traces.json`:

- default (`--source recorded`): replays the committed synthesis recordings, so
  it is fully offline and deterministic; traces are labelled
  `source: "recorded_fixtures"`;
- `--source live`: reads the resumable live cache in cache-only mode
  (`ResumableSynthesis(cache_only=True)`), fails with a clear error on any cache
  miss, and never makes API calls; traces are labelled `source: "live_cache"`
  and keep the original recorded timestamp.

When the default output path is used, the exporter also refreshes the
no-JavaScript fallback inside `docs/index.html` so it always matches the default
trace. The committed `docs/assets/demo-traces.json` was exported with
`--source live --provider gemini --model gemini-3.1-flash-lite` after the Gemini
live runs completed; regenerating with no flags replaces it with the recorded
fixture replay. Unit tests validate the trace schema, curated case ids, paired
modes, fallback sync, and the absence of secret-like strings.

## Known limitations

- The Acme corpus is synthetic and small by design; it is a regression gate, not
  a statistical benchmark.
- The Vault corpus is a point-in-time snapshot of official documentation, and
  the raw pages are intentionally local-only; provenance hashes and quotes allow
  auditing the committed corpus text.
- The supply-chain suite is a compact point-in-time slice of Kaggle dependency
  graphs, OSV advisories, and CISA KEV snapshots. Raw archives and full OSV
  responses are local-only; committed provenance hashes, row selectors, and
  quotes make the derived fixtures auditable without redistributing raw data.
- Synthesis recordings are fixtures from free hosted models. They prove the
  agent/verifier/retrieval pipeline is deterministic, not that a particular
  hosted model is always available.
- Grounding checks are deterministic lexical/structural guards, not semantic
  entailment proof; they catch unsupported hard facts and unrelated claims but
  rely on cited evidence and the recorded model for paraphrases.
- Free OpenRouter quotas can exhaust mid-recording. The recorder saves after
  each case, so rerunning it after the daily reset skips existing entries and
  records only what is missing.
- Free-tier limits and model rosters change without notice; verify model IDs and
  quotas in each provider console before a live run. Live reports record the
  exact provider, base URL, model ID, temperature, max tokens, prompt hash, and
  embedding source in metadata. Partial reports (`metadata.status == "partial"`)
  are resume checkpoints, not final results.
- Live free tiers may have data-use policies that differ from paid ones (for
  example, Google AI Studio free-tier prompts may be used to improve Google
  products). Only public evaluation data may be sent to free tiers; never send
  private or user content.
- Embedding caches are pinned per suite (`openai/text-embedding-3-small`,
  1536 dims). Live runs never re-embed; changing the embedding model for an
  existing suite would invalidate comparability with recorded reports.
