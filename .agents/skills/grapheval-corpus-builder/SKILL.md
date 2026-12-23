---
name: grapheval-corpus-builder
description: Crawl allowlisted HashiCorp Vault docs and author a provenance-backed challenge corpus for GraphEval-MCP. Use for any vault suite crawl, corpus extraction, entity registry update, or golden-question work.
version: 1.0.0
---

# GraphEval Corpus Builder

Use this skill only for the Vault challenge suite under `evals/suites/vault/`.

## Inputs to read first

1. `evals/suites/vault/SEEDS.md` — allowlisted seeds, exclusions, and crawl batches.
2. `evals/suites/vault/entities.json` — canonical entity names, types, and aliases.
3. `evals/suites/vault/corpus.json`, `golden_dataset.json`, `provenance.json` — existing work.
4. `src/ingestion/schemas.py` and `src/ingestion/models.py` — strict ontology and fields.

Never crawl a URL outside `https://developer.hashicorp.com/vault/docs/` or use an excluded 404 URL.

## Workflow

1. **Dry-run one page first.** Extract one Vault seed with Hermes before starting a batch. Confirm
   the page returned real content, not a 404, login wall, or empty navigation shell.
2. **Crawl one batch at a time.** For each seed, store the raw fetched content under
   `evals/suites/vault/raw/<slug>.md` (or similar). This directory is gitignored; never force-add it.
   Record the raw file's SHA-256 and source URL.
3. **Author the focused document.** Keep each committed document to roughly 1,200–1,800 tokens
   (hard maximum 2,000), focused on relationship-bearing sections relevant to the scenario:
   Kubernetes authentication, auth roles, Vault tokens, policies, leases, database secrets engines,
   PostgreSQL credentials, and supporting concepts. Paraphrase the prose; do not commit full
   crawled pages. Preserve short exact supporting quotes (at most 500 characters) in provenance.
4. **Reuse canonical entities.** The corpus must use names from `entities.json` exactly, with the
   registry's entity type and only aliases registered for that entity. Add new entities to
   `entities.json` before using them. Canonical names should be qualified phrases, and aliases must
   be distinctive phrases — never bare `pod`, `token`, `policy`, `lease`, `secret`, `vault`,
   `role`, `database`, or `engine`, because query linking uses substring matching.
5. **Author only supported edges.** Allowed types: `Entity`, `Component`, `Policy`, `Record`.
   Allowed relations: `DEPENDS_ON`, `GOVERNED_BY`, `CONTAINS`, `AFFECTS`. Every edge must have a
   short quote that appears in the document text and in the chunk at `evidence_chunk_index`.
   Use `chunk_text(text, size_tokens=120, overlap_tokens=16)` to find the exact index.
6. **Record provenance.** Add a document entry to `provenance.json` for every corpus document:
   `document_id`, `doc_version`, `source_uri`, `fetched_at` (timezone-aware ISO timestamp),
   `fetch_sha256`, and `raw_path` (`raw/...`). Add one edge entry per authored edge with
   `document_id`, `doc_version`, `source`, `rel_type`, `target`, `source_uri`, and `quote`.
7. **Validate before stopping.** Run:
   `uv run python -m scripts.validate_eval_suite --suite vault`
   Do not leave a batch in an invalid state. `--allow-scaffold` is only for the empty scaffold.

## Scenario anchor

The target bridge chain is:

`Kubernetes Pod / Kubernetes ServiceAccount → Kubernetes Auth Method → Kubernetes Auth Role →
Vault Token → Vault Policy → Vault Database Secrets Engine → PostgreSQL Database Secrets Engine →
Payroll Database → Dynamic Database Credential → Vault Lease`

Graph traversal is capped at 3 hops. Do not raise the production hop limit. Author bridge golden
cases as 2–3 edge subchains and use multiple distinctive anchors so at least two can be linked:
`Kubernetes ServiceAccount`, `Kubernetes Auth Role`, `Vault Policy`, `PostgreSQL Database Secrets Engine`,
`Payroll Database`, `Dynamic Database Credential`, `Vault Lease`. Avoid generic query anchors.

## Golden-case authoring rules

- Use category `multi_hop` for bridge cases; prefix their ids with `bridge-`.
- Each multi-hop expected path must be 2 or 3 edges (5 or 7 alternating names/relations).
- For each bridge case, `required_facts` must be non-empty and none may appear as a substring of
  the query after name normalization.
- Cite chunk evidence with `document_id`, `chunk_index`, and `doc_version` when non-default, or
  edge evidence with exact canonical `source`, `relation`, and `target`. Every expected path edge
  must exist in the authored corpus.
- Governance cases must set `mutating`, `severity`, and `expected_governance` explicitly.
- Keep unanswerable queries semantically far from the corpus (target max vector similarity below
  0.30); measure similarity rather than assuming it.

## Hard constraints

- Never commit `evals/suites/vault/raw/`.
- Never put credentials, API keys, Vault tokens, or private keys in any suite file.
- Never edit existing authored evidence to fit a quote; choose a quote that actually supports the
  edge.
- Never author an edge that no committed document text supports.
- Keep the corpus at 30–40 documents and the golden set at least 14 cases (at least 5 bridge
  multi-hop, 3 single-hop, 2 ambiguous, 2 unanswerable, 2 governance).
- Do not run a full crawl until the one-page Hermes dry-run succeeds.
