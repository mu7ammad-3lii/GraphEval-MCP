"""Configuration and fixed paths for the evaluation suite."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from uuid import UUID

from src.config import Settings

EVAL_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = EVAL_ROOT.parent


@dataclass(frozen=True, slots=True)
class SuitePaths:
    """Suite-scoped paths for fixtures, recordings, and generated reports."""

    name: str
    root: Path
    corpus_path: Path
    golden_path: Path
    embedding_cache_path: Path
    synthesis_recordings_path: Path
    results_path: Path
    benchmark_results_path: Path


SUITE_PATHS: dict[str, SuitePaths] = {
    "acme": SuitePaths(
        name="acme",
        root=EVAL_ROOT,
        corpus_path=EVAL_ROOT / "corpus" / "acme_cloud.json",
        golden_path=EVAL_ROOT / "golden_dataset.json",
        embedding_cache_path=EVAL_ROOT / "embeddings" / "openrouter-text-embedding-3-small.json.gz",
        synthesis_recordings_path=EVAL_ROOT / "recordings" / "synthesis.json",
        results_path=EVAL_ROOT / "results" / "ci.json",
        benchmark_results_path=EVAL_ROOT / "results" / "benchmark.json",
    ),
    "vault": SuitePaths(
        name="vault",
        root=EVAL_ROOT / "suites" / "vault",
        corpus_path=EVAL_ROOT / "suites" / "vault" / "corpus.json",
        golden_path=EVAL_ROOT / "suites" / "vault" / "golden_dataset.json",
        embedding_cache_path=EVAL_ROOT
        / "suites"
        / "vault"
        / "embeddings"
        / "openrouter-text-embedding-3-small.json.gz",
        synthesis_recordings_path=EVAL_ROOT / "suites" / "vault" / "recordings" / "synthesis.json",
        results_path=EVAL_ROOT / "results" / "vault_ci.json",
        benchmark_results_path=EVAL_ROOT / "results" / "vault_benchmark.json",
    ),
    "supply_chain": SuitePaths(
        name="supply_chain",
        root=EVAL_ROOT / "suites" / "supply_chain",
        corpus_path=EVAL_ROOT / "suites" / "supply_chain" / "corpus.json",
        golden_path=EVAL_ROOT / "suites" / "supply_chain" / "golden_dataset.json",
        embedding_cache_path=EVAL_ROOT
        / "suites"
        / "supply_chain"
        / "embeddings"
        / "openrouter-text-embedding-3-small.json.gz",
        synthesis_recordings_path=EVAL_ROOT
        / "suites"
        / "supply_chain"
        / "recordings"
        / "synthesis.json",
        results_path=EVAL_ROOT / "results" / "supply_chain_ci.json",
        benchmark_results_path=EVAL_ROOT / "results" / "supply_chain_benchmark.json",
    ),
}
SUPPORTED_SUITES = tuple(SUITE_PATHS)


def current_suite() -> str:
    """Resolve the active suite from ``EVAL_SUITE`` (defaults to acme)."""
    configured = os.environ.get("EVAL_SUITE", "acme").strip().lower() or "acme"
    if configured not in SUITE_PATHS:
        supported = ", ".join(SUPPORTED_SUITES)
        raise ValueError(f"unsupported EVAL_SUITE {configured!r}; expected one of: {supported}")
    return configured


def suite_paths(name: str | None = None) -> SuitePaths:
    """Return path configuration for an explicit suite or the active env suite."""
    selected = current_suite() if name is None else name.strip().lower()
    if selected not in SUITE_PATHS:
        supported = ", ".join(SUPPORTED_SUITES)
        raise ValueError(f"unsupported suite {selected!r}; expected one of: {supported}")
    return SUITE_PATHS[selected]


_ACME_PATHS = SUITE_PATHS["acme"]
CORPUS_PATH = _ACME_PATHS.corpus_path
GOLDEN_PATH = _ACME_PATHS.golden_path
EMBEDDING_CACHE_PATH = _ACME_PATHS.embedding_cache_path
SYNTHESIS_RECORDINGS_PATH = _ACME_PATHS.synthesis_recordings_path
RESULTS_PATH = _ACME_PATHS.results_path
BENCHMARK_RESULTS_PATH = _ACME_PATHS.benchmark_results_path

EVAL_TENANT = UUID("00000000-0000-0000-0000-0000000000e4")
EVAL_OTHER_TENANT = UUID("00000000-0000-0000-0000-0000000000e5")

EMBEDDING_MODEL = "openai/text-embedding-3-small"
EMBEDDING_DIMS = 1536
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_LLM_MODEL = "upstage/solar-mini-4-5:free"


def _common() -> dict[str, object]:
    return {
        "environment": "evaluation",
        "default_tenant_id": EVAL_TENANT,
        "database_url": os.environ.get(
            "DATABASE_URL", "postgresql://grapheval:grapheval@localhost:5432/grapheval"
        ),
        "neo4j_uri": os.environ.get("NEO4J_URI", "bolt://localhost:7687"),
        "neo4j_user": os.environ.get("NEO4J_USER", "neo4j"),
        "neo4j_password": os.environ.get("NEO4J_PASSWORD", "grapheval-secret"),
        "neo4j_database": os.environ.get("NEO4J_DATABASE", "neo4j"),
        "redis_url": os.environ.get("REDIS_URL", "redis://localhost:6379/0"),
        "embedding_model": EMBEDDING_MODEL,
        "embedding_dims": EMBEDDING_DIMS,
        "chunk_size_tokens": 120,
        "chunk_overlap_tokens": 16,
        "max_context_tokens": 2500,
        "retrieval_vector_top_k": 5,
        "retrieval_graph_limit": 30,
        "retrieval_max_paths": 4,
        "retrieval_max_paths_per_entity": 3,
        "retrieval_fallback_chunks": 2,
        "retrieval_default_hops": 3,
        "retrieval_max_hops": 3,
        "retrieval_min_similarity": 0.30,
        "graph_fusion_weight": 0.5,
        "link_threshold": 0.85,
        "tool_rate_limit_per_minute": 10_000,
    }


def eval_settings() -> Settings:
    """Fully offline settings: cached embeddings and replayed synthesis."""
    values = _common()
    values.update(
        {
            "embedding_provider": "fake",
            "llm_provider": "fake",
        }
    )
    return Settings(_env_file=None, **values)  # type: ignore[arg-type]


def live_settings() -> Settings:
    """Settings for one-time cache/recording builds and live benchmarks."""
    values = _common()
    values.update(
        {
            "embedding_provider": "openrouter",
            "embedding_base_url": os.environ.get("EMBEDDING_BASE_URL", OPENROUTER_BASE_URL),
            "llm_provider": "openrouter",
            "llm_model": os.environ.get("LLM_MODEL", DEFAULT_LLM_MODEL),
            "llm_base_url": os.environ.get("LLM_BASE_URL", OPENROUTER_BASE_URL),
            "llm_max_tokens": int(os.environ.get("EVAL_LLM_MAX_TOKENS", "2500")),
            "llm_timeout_seconds": float(os.environ.get("EVAL_LLM_TIMEOUT_SECONDS", "90")),
        }
    )
    return Settings(_env_file=".env", **values)  # type: ignore[arg-type]
