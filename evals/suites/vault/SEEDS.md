# Vault Challenge Suite — Crawl Seeds

Scope: allowlisted HashiCorp Developer Vault documentation used to build a real-documentation
challenge corpus for GraphEval-MCP. Seeds were verified on 2026-12-23 and returned HTTP 200.

## Allowlist and exclusions

- Host: `https://developer.hashicorp.com`
- Path prefix: `/vault/docs/` only (no `/vault/tutorials/`, no versioned `/vault/docs/v1.*` trees)
- Canonical URLs: HTTPS, no query string, no fragment, no trailing slash
- Exclude API-reference URLs that currently 404:
  - `/vault/docs/auth/kubernetes/api`
  - `/vault/docs/secrets/databases/rotation`
  - `/vault/docs/secrets/databases/db-credential-rotation`
- Do not add generated/search pages, release notes, or non-Vault product docs.
- Keep crawled raw pages under `raw/` only; `raw/` is gitignored and must never be committed.
- The final corpus should contain 30–40 focused documents derived from these seeds, with short
  verbatim excerpts only in provenance and paraphrased prose in the committed corpus.

## Seed batches

### Batch 1 — Auth, tokens, leases and identity (13)

- https://developer.hashicorp.com/vault/docs/auth/kubernetes
- https://developer.hashicorp.com/vault/docs/auth/approle
- https://developer.hashicorp.com/vault/docs/auth/token
- https://developer.hashicorp.com/vault/docs/concepts/auth
- https://developer.hashicorp.com/vault/docs/concepts/tokens
- https://developer.hashicorp.com/vault/docs/concepts/policies
- https://developer.hashicorp.com/vault/docs/concepts/lease
- https://developer.hashicorp.com/vault/docs/concepts/identity
- https://developer.hashicorp.com/vault/docs/concepts/response-wrapping
- https://developer.hashicorp.com/vault/docs/concepts/password-policies
- https://developer.hashicorp.com/vault/docs/concepts/duration-format
- https://developer.hashicorp.com/vault/docs/commands/auth/enable
- https://developer.hashicorp.com/vault/docs/commands/auth/tune

### Batch 2 — Database secrets, commands and policies (15)

- https://developer.hashicorp.com/vault/docs/secrets/databases
- https://developer.hashicorp.com/vault/docs/secrets/databases/postgresql
- https://developer.hashicorp.com/vault/docs/secrets/databases/mysql-maria
- https://developer.hashicorp.com/vault/docs/secrets/databases/custom
- https://developer.hashicorp.com/vault/docs/secrets/kv/kv-v2
- https://developer.hashicorp.com/vault/docs/secrets/kubernetes
- https://developer.hashicorp.com/vault/docs/commands/secrets/enable
- https://developer.hashicorp.com/vault/docs/commands/secrets/tune
- https://developer.hashicorp.com/vault/docs/commands/token/create
- https://developer.hashicorp.com/vault/docs/commands/token/lookup
- https://developer.hashicorp.com/vault/docs/commands/token/renew
- https://developer.hashicorp.com/vault/docs/commands/lease/renew
- https://developer.hashicorp.com/vault/docs/commands/policy/write
- https://developer.hashicorp.com/vault/docs/commands/policy/list
- https://developer.hashicorp.com/vault/docs/commands/policy/read

### Batch 3 — Agent, audit, configuration and internals (10)

- https://developer.hashicorp.com/vault/docs/agent-and-proxy/agent
- https://developer.hashicorp.com/vault/docs/agent-and-proxy/agent/template
- https://developer.hashicorp.com/vault/docs/agent-and-proxy/autoauth
- https://developer.hashicorp.com/vault/docs/agent-and-proxy/proxy
- https://developer.hashicorp.com/vault/docs/audit
- https://developer.hashicorp.com/vault/docs/audit/best-practices
- https://developer.hashicorp.com/vault/docs/audit/schema
- https://developer.hashicorp.com/vault/docs/configuration
- https://developer.hashicorp.com/vault/docs/internals/architecture
- https://developer.hashicorp.com/vault/docs/internals/token

## Operational notes

- Run one Hermes extraction dry-run on `auth/kubernetes` before crawling all seeds.
- Crawl in the three batches above; validate and commit after each batch only when requested.
- Prefer the scenario's bridge chain when authoring edges:
  `Kubernetes Pod / ServiceAccount -> Kubernetes Auth Method -> Kubernetes Auth Role ->
  Vault Token -> Vault Policy -> Database Secrets Engine -> PostgreSQL Database ->
  Dynamic Database Credential -> Vault Lease`.
- The graph traversal cap is 3 hops. Author bridge cases as 2–3 edge subchains with multiple
  anchors rather than a single 8-edge path.
- Never use the excluded 404 URLs as evidence or source URIs.
