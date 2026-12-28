# Supply-chain CVE impact copilot: a case study

GraphEval-MCP includes a public, version-pinned supply-chain suite that asks the
kind of question AppSec and platform teams actually need answered:

> From `Maven:org.cloudfoundry.identity:cloudfoundry-identity-server@4.30.0`,
> which transitively reached Spring web component is affected by the critical
> remote code execution flaw?

Answering it requires following a dependency chain and then joining it to an
advisory:

```text
cloudfoundry-identity-server@4.30.0
  --DEPENDS_ON--> cloudfoundry-identity-model@4.30.0
  --DEPENDS_ON--> spring-webmvc@4.3.22.RELEASE
  --AFFECTS--> CVE-2022-22965
```

A vector index can retrieve chunks that mention Spring or CVE-2022-22965, but
only hybrid graph retrieval can recover and cite the complete path from this
service to the vulnerable component. The suite also tests the opposite failure
mode: a version that does **not** appear in the corpus must trigger a refusal,
not an answer borrowed from a neighbouring version.

## Data and provenance

The committed fixtures in `evals/suites/supply_chain/` are derived from pinned
public snapshots; raw archives stay gitignored under `raw/` and are verified by
hash in `provenance.json`:

- **Dependency graphs:** selected nodes and edges from the
  `darkmatternet/open-source-supply-chain-risk-graph` Kaggle dataset for Cloud
  Foundry Identity Server 4.30.0, Apache Geode Core 2.0.2, Next.js 16.3.1,
  Transformers 5.15.0, and MLflow 3.15.1.
- **Advisories:** selected OSV/GHSA records joined at pinned versions
  (Spring4Shell, Spring upload DoS, Commons IO traversal, `sharp`/libheif,
  `semver` ReDoS, Transformers, and MLflow).
- **Policy snapshots:** the CISA KEV catalog as `doc_version=1` (2022-07-04) and
  `doc_version=2` (2026-10-12), so catalogue supersession and removals are
  represented explicitly.

The suite contains 16 documents across 15 document IDs, 68 canonical entities,
and 26 golden cases: 11 single-hop, 6 multi-hop (3 `bridge-*`), 2 ambiguous,
5 unanswerable (4 explicit version traps plus one out-of-domain question), and
2 governance cases. Exact `name@version` package identities and structured CVE /
GHSA IDs are hard boundaries during entity resolution and review linkage, and
KEV supersession is catalogue-wide: ingesting the newer snapshot replaces
stale active edges, and answers containing superseded due dates fail as stale.

## Results

### Deterministic regression gate (recorded fixtures)

From `evals/results/supply_chain_ci.json`, 24 retrieval/refusal cases per mode
(19 answerable, 5 unanswerable):

| Metric | Hybrid GraphRAG | Vector-only |
| --- | ---: | ---: |
| Evidence recall / precision | **1.000** / 0.685 | 0.434 / 0.221 |
| Path recall | **1.000** | 0.000 |
| Citation precision / recall | 0.989 / **0.921** | 0.807 / 0.434 |
| Required-fact coverage | **1.000** | 0.833 |
| Refusal accuracy / false refusals | 1.000 / **0.000** | 1.000 / 0.105 |
| Stale answers / forbidden-fact hits | **0 / 0** | **0 / 0** |
| Unsupported citations | **0** | **0** |
| p50 latency | 27 ms | 14 ms |
| Prompt / completion tokens | 9,265 / 13,179 | 15,102 / 15,546 |

Recorded latency is deterministic replay timing, not a hosted-model uptime
claim. Hybrid passes every retrieval/refusal case; vector-only misses all three
transitive bridge paths and false-refuses on two answerable cases.

### Live synthesis over cached embeddings (2026-12-28)

Free-tier hosted models answered the same cases over committed cached
embeddings; see `evals/results/live/` for the raw reports. All three models kept
refusal accuracy at 1.000 and unsupported citations at zero.

| Model | Mode | Correct | Fact coverage | Citation P / R | p50 ms | Prompt / completion tokens |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `gemini / gemini-3.1-flash-lite` | Hybrid | 21/24 | 0.895 | 1.000 / 0.842 | 1,937 | 8,881 / 1,871 |
| `gemini / gemini-3.1-flash-lite` | Vector-only | 18/24 | 0.763 | 0.860 / 0.434 | 6,662 | 14,746 / 1,671 |
| `nvidia / nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` | Hybrid | 19/24 | 0.816 | 1.000 / 0.632 | 11,534 | 9,265 / 7,913 |
| `nvidia / nvidia/nemotron-3-nano-omni-30b-a3b-reasoning` | Vector-only | 16/24 | 0.579 | 0.754 / 0.404 | 13,186 | 15,102 / 9,841 |
| `groq / openai/gpt-oss-120b` | Hybrid | 18/24 | 0.746 | 0.989 / 0.614 | 2,661 | 10,006 / 4,467 |
| `groq / openai/gpt-oss-120b` | Vector-only | 15/24 | 0.579 | 0.816 / 0.417 | 2,700 | 15,251 / 5,046 |

Hybrid wins on every model in correctness, fact coverage, and citation recall.
Every model still gets the flagship bridge case wrong in hybrid mode: each
retrieves the expected evidence (recall 1.000) but compresses the answer and
omits the intermediate `cloudfoundry-identity-model@4.30.0` node from its prose
(Groq also shortens the component coordinates), leaving required-fact coverage
between 0.333 and 0.667. The verifier checks that claims are grounded in cited
evidence; it does not guarantee that every mandatory fact appears in the prose.

### What the suite guards against

- **Transitive exposure:** `bridge-cloudfoundry-spring4shell`,
  `bridge-next-transitive-semver`, and `bridge-mlflow-transitive-skinny` require
  following pinned dependency chains to the affected package or advisory.
- **Stale policy data:** KEV catalogue removal (`CVE-2022-31460`) and due-date
  updates must come from the newer snapshot; stale facts are forbidden.
- **Version traps:** queries naming `npm:next@16.3.0`,
  `PyPI:transformers@5.14.0`, `Maven:...:spring-beans@6.1.20`, or
  `npm:sharp@0.35.2` must be refused because those exact versions are absent
  from the corpus.
- **Ambiguity:** two advisories affecting one package must both be reported
  with distinct citations.
- **Governance:** the deterministic gate also exercises a mutating KEV exception
  that requires approval and a read-only KEV lookup (not part of the live
  synthesis loop).

## Try it

```bash
make up && make migrate
uv run python -m scripts.apply_neo4j_schema

make eval-supply-chain                       # deterministic gate (no LLM key)
make demo                                    # terminal walkthrough (recorded fixtures)
make demo-export                             # regenerate docs/assets/demo-traces.json
make live-dry SUITE=supply_chain PROVIDER=gemini MODEL=<current-model-id>
make live SUITE=supply_chain PROVIDER=gemini MODEL=<current-model-id>
```

The static site at `docs/index.html#demo` steps through curated supply-chain,
Vault, and Acme traces interactively; `docs/evaluation.md` documents the metric
definitions, data provenance, and validator.

## Known limitations

- Public dependency and KEV snapshots are pinned; refreshing them requires
  rebuilding the suite and updating provenance hashes.
- The verifier is deterministic and lexical/structural, not a natural-language
  entailment model: it proves claims cite retrieved evidence but cannot detect
  every salient omission, as the live bridge-case failure shows.
- The live benchmark tests synthesis over cached embeddings, not live embedding
  calls or continuous provider availability.
