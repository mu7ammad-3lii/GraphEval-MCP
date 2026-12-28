# Live benchmark reports

This directory holds **finalized** live-synthesis benchmark reports produced by
`scripts/run_live_benchmark.py` (one JSON per suite × provider × model):

```bash
make up && make migrate
make live SUITE=supply_chain PROVIDER=gemini MODEL=<current-free-model-id>
```

What the numbers mean:

- **Live synthesis, cached embeddings.** The LLM answered each query live on the
  date recorded in the report metadata. Embeddings came from the committed
  `openai/text-embedding-3-small` cache (`<suite>/embeddings/*.json.gz`) through
  `CachedEmbeddingProvider`, so no embedding API calls were made.
- **Resumable.** Each new model response is cached under
  `evals/results/live/cache/<provider>/<model>.json` (gitignored, disposable).
  Rerunning the same command resumes from the cache.
- **Partial reports.** `metadata.status` is `partial` while a run is waiting for
  quota or a higher `--max-calls`; only `complete` reports should be cited as
  final results. `metadata.remaining_calls > 0` marks an incomplete run.
- **Run one job at a time.** Every invocation resets and re-ingests its suite in
  the shared Postgres/Neo4j stack.

## Finalized runs (2026-12-28)

Nine complete reports cover three suites (`acme`, `vault`, `supply_chain`) x
three free-tier models:

- `gemini/gemini-3.1-flash-lite` (preset `gemini`)
- `nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` (preset `nvidia`)
- `openai/gpt-oss-120b` (preset `groq`)

All runs used both retrieval modes at temperature `0.0`. Each report records
the provider, model, prompt hash, embedding source (`cache:`), cache counters,
and timestamps in `metadata`; finalized files have `status: "complete"` and
`remaining_calls: 0`. Generate the README/site tables with
`uv run python -m scripts.summarize_live` (or `make live-summary`); it skips
partial reports and reports them on stderr.

Do not hand-edit these files. Regenerating or replacing a report with another
model requires a new run and a new file name (`<suite>__<provider>__<model-slug>.json`).
Keep the caches and intermediate files out of git.
