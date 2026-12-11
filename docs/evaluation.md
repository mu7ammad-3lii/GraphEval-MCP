# Evaluation

The evaluation suite has three layers:

1. **Fixtures** — a synthetic Acme Cloud corpus, a 30-case golden dataset, a
   committed OpenRouter embedding cache, and recorded OpenRouter synthesis
   outputs.
2. **Deterministic gate** — ingests the corpus into disposable Postgres/Neo4j
   state, runs the graph agent with cached embeddings and replayed synthesis,
   and fails CI when core retrieval, citation, or refusal metrics regress.
3. **Live benchmark** — optionally repeats the same cases with live OpenRouter
   embeddings and synthesis and writes a separate report.

## Corpus and golden set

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

## Deterministic data

The deterministic gate needs no OpenRouter key:

- `evals/embeddings/openrouter-text-embedding-3-small.json.gz` stores all corpus
  and query vectors from OpenRouter `openai/text-embedding-3-small`, keyed by
  model and text hash. The cache also stores the corpus SHA-256, so stale
  fixtures fail loudly.
- `evals/recordings/synthesis.json` stores the model, query, evidence
  fingerprint, answer, claims, citation IDs, confidence, and token counts for
  every replayed answer. The recording key is the model ID, query, and sorted
  evidence IDs; any retrieval change that alters the evidence set requires a new
  recording.

Run `make eval-embeddings` after changing corpus chunks and
`make record-eval-synthesis` after changing retrieval or golden queries. Both
require `OPENROUTER_API_KEY`. The recording script resumes existing entries and
retries rate-limited or unparseable responses.

The committed recordings use the free
`nvidia/nemotron-3-ultra-550b-a55b:free` OpenRouter model with JSON mode and a
2500-token ceiling (`EVAL_LLM_MAX_TOKENS`) so reasoning models have room for
both thought and answer tokens. Synthesis citations are normalized when a model
returns a bare evidence UUID instead of the prefixed `chunk:`/`path:` ID.

## Metrics

| Metric | Definition | Gate |
| --- | --- | --- |
| Evidence recall | fraction of expected chunks/edges present in retrieved evidence | must be 1.0 |
| Evidence precision | expected evidence / retrieved evidence | reported |
| Entity coverage | expected query-linked entities actually linked | must be 1.0 |
| Path recall | expected multi-hop edge sequences retrieved contiguously | must be 1.0 |
| Citation precision | expected evidence among cited evidence | reported; supported citations enforced |
| Citation recall | expected evidence cited by the answer | must be >0 for answerable cases |
| Unsupported citations | cited IDs absent from retrieved evidence | must be 0 |
| Required-fact coverage | required answer facts present in the answer text | must be >=0.75 for answerable cases |
| Refusal accuracy | unanswerable cases correctly refused | must be 1.0 |
| False-refusal rate | answerable cases incorrectly refused | must be 0.0 |
| Stability | repeated replay produces identical answers/citations/refusal | must hold |
| Latency, tokens, cost | observational | report-only |

Core metrics fail the gate. Latency, token counts, and cost are written to the
report but do not fail CI.

## Commands

```bash
make eval                     # deterministic gate (requires make up + migrate)
make benchmark                # live OpenRouter benchmark (excluded from CI)
make eval-embeddings          # rebuild the committed embedding cache
make record-eval-synthesis    # rebuild the committed synthesis recordings
```

The deterministic gate writes `evals/results/ci.json`; the live benchmark writes
`evals/results/benchmark.json`. Both files are generated artifacts and are
ignored by git. CI uploads the deterministic report as an artifact.

## Known limitations

- The corpus is synthetic and small by design; it is a regression gate, not a
  statistical benchmark.
- Graph document-version supersession is deferred: vector retrieval is tested
  against the latest document version, while `canonical_edges` has no
  `doc_version` column.
- Synthesis recordings are fixtures from a free OpenRouter model. They prove the
  agent/verifier/retrieval pipeline is deterministic, not that a particular
  hosted model is always available.
- The live benchmark uses free shared-pool models and may need retries; it is
  intentionally not part of CI.
- Free OpenRouter quotas can exhaust mid-recording. The recorder saves after
  each case, so rerunning it after the daily reset skips existing entries and
  records only what is missing.
