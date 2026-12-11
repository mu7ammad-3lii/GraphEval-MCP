"""Configuration and fixed paths for the evaluation suite."""

from __future__ import annotations

import os
from pathlib import Path
from uuid import UUID

from src.config import Settings

EVAL_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = EVAL_ROOT.parent
CORPUS_PATH = EVAL_ROOT / "corpus" / "acme_cloud.json"
GOLDEN_PATH = EVAL_ROOT / "golden_dataset.json"
EMBEDDING_CACHE_PATH = EVAL_ROOT / "embeddings" / "openrouter-text-embedding-3-small.json.gz"
SYNTHESIS_RECORDINGS_PATH = EVAL_ROOT / "recordings" / "synthesis.json"
RESULTS_PATH = EVAL_ROOT / "results" / "ci.json"
BENCHMARK_RESULTS_PATH = EVAL_ROOT / "results" / "benchmark.json"

EVAL_TENANT = UUID("00000000-0000-0000-0000-0000000000e4")
EVAL_OTHER_TENANT = UUID("00000000-0000-0000-0000-0000000000e5")

EMBEDDING_MODEL = "openai/text-embedding-3-small"
EMBEDDING_DIMS = 1536
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_LLM_MODEL = "nvidia/nemotron-3-ultra-550b-a55b:free"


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
