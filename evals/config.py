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


def live_synthesis_settings(
    provider: str,
    model: str,
    *,
    temperature: float = 0.0,
    max_tokens: int | None = None,
    require_key: bool = True,
    env_file: str | os.PathLike[str] | None = ".env",
) -> Settings:
    """Live LLM settings that reuse committed embedding caches.

    ``embedding_provider`` is ``fake`` because the live runner injects
    ``CachedEmbeddingProvider`` explicitly, so no embedding API calls are made.
    The provider key is read from the environment or ``env_file`` (``.env``).
    """
    from evals.providers import MissingAPIKeyError, missing_key_message, resolve_preset

    preset = resolve_preset(provider)
    model_id = model.strip()
    if not model_id:
        raise ValueError("model must be a non-empty model id")
    base_values = _common()
    key_field = preset.key_env.lower()
    values: dict[str, object] = {
        **base_values,
        "embedding_provider": "fake",
        "llm_provider": "openrouter" if preset.slug == "openrouter" else "openai",
        "llm_model": model_id,
        "llm_temperature": temperature,
        "llm_max_tokens": (
            max_tokens
            if max_tokens is not None
            else int(os.environ.get("EVAL_LLM_MAX_TOKENS", "2500"))
        ),
        "llm_timeout_seconds": float(os.environ.get("EVAL_LLM_TIMEOUT_SECONDS", "90")),
        # Retries are handled by the runner so it can pace calls and stop on quota errors.
        "llm_max_retries": 0,
        "llm_structured_method": "json_text",
    }
    if preset.base_url is not None:
        values["llm_base_url"] = preset.base_url
    # For ``custom``, omit llm_base_url so Settings reads LLM_BASE_URL from env/.env.
    candidate = Settings(_env_file=env_file, **values)  # type: ignore[arg-type]
    resolved_base_url = (candidate.llm_base_url or "").strip()
    if not resolved_base_url:
        if preset.base_url is None:
            raise ValueError(
                "provider 'custom' requires LLM_BASE_URL to be set to an OpenAI-compatible endpoint"
            )
        raise ValueError(f"provider {preset.slug!r} has no base URL")
    values["llm_base_url"] = resolved_base_url
    secret = getattr(candidate, key_field, None)
    key = secret.get_secret_value().strip() if secret is not None else ""
    if not key:
        if require_key:
            raise MissingAPIKeyError(missing_key_message(preset))
        key = "dry-run-placeholder"
    # ``src.agent.llm._api_key`` reads openai_api_key for llm_provider='openai'
    # and openrouter_api_key for llm_provider='openrouter'.
    if preset.slug == "openrouter":
        values["openrouter_api_key"] = key
    else:
        values["openai_api_key"] = key
    return Settings(_env_file=env_file, **values)  # type: ignore[arg-type]
