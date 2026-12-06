"""Typed application configuration loaded from the environment / .env."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal
from uuid import UUID

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

EmbeddingProviderName = Literal["openai", "fake"]


class Settings(BaseSettings):
    """Single source of runtime configuration."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    environment: str = "local"
    default_tenant_id: UUID = UUID("00000000-0000-0000-0000-000000000001")

    # PostgreSQL (source of truth)
    database_url: str = "postgresql://grapheval:grapheval@localhost:5432/grapheval"
    postgres_pool_min_size: int = 1
    postgres_pool_max_size: int = 10

    # Neo4j (rebuildable projection)
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: SecretStr = SecretStr("grapheval-secret")
    neo4j_readonly_user: str = "readonly"
    neo4j_readonly_password: SecretStr = SecretStr("readonly-secret")
    neo4j_database: str = "neo4j"

    # Redis
    redis_url: str = "redis://localhost:6379/0"

    # Embeddings
    embedding_provider: EmbeddingProviderName = "fake"
    embedding_model: str = "text-embedding-3-small"
    embedding_dims: int = 1536
    openai_api_key: SecretStr | None = None

    # Entity resolution
    merge_threshold: float = 0.92
    review_threshold: float = 0.85
    link_threshold: float = 0.85
    uuid_namespace: UUID = UUID("9f4c2f1e-6a2b-4c3d-8e7f-1a2b3c4d5e6f")

    # Chunking (token-based, tiktoken)
    chunk_size_tokens: int = 512
    chunk_overlap_tokens: int = 64
    tokenizer_encoding: str = "cl100k_base"

    # Retrieval (Phase 2)
    max_context_tokens: int = 4000
    rrf_k: int = 60
    retrieval_vector_top_k: int = 10
    retrieval_graph_limit: int = 25
    retrieval_default_hops: int = 2
    retrieval_max_hops: int = 4
    trace_max_depth: int = 3

    # Tool guardrails (Phase 2)
    tool_rate_limit_per_minute: int = 60
    idempotency_ttl_seconds: int = 86_400

    # Outbox projector
    projector_batch_size: int = 100
    projector_max_retries: int = 5
    projector_poll_interval_seconds: float = 1.0

    # Telemetry
    otel_enabled: bool = False
    otel_exporter_otlp_endpoint: str | None = None
    otel_sample_ratio: float = Field(default=1.0, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_thresholds(self) -> Settings:
        if self.chunk_overlap_tokens >= self.chunk_size_tokens:
            raise ValueError("chunk_overlap_tokens must be smaller than chunk_size_tokens")
        if self.review_threshold >= self.merge_threshold:
            raise ValueError("review_threshold must be smaller than merge_threshold")
        if self.retrieval_default_hops > self.retrieval_max_hops:
            raise ValueError("retrieval_default_hops must not exceed retrieval_max_hops")
        return self

    @field_validator(
        "chunk_size_tokens",
        "max_context_tokens",
        "rrf_k",
        "retrieval_vector_top_k",
        "retrieval_graph_limit",
        "retrieval_default_hops",
        "retrieval_max_hops",
        "trace_max_depth",
        "tool_rate_limit_per_minute",
        "idempotency_ttl_seconds",
    )
    @classmethod
    def _positive(cls, value: int) -> int:
        if value <= 0:
            raise ValueError("value must be positive")
        return value


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
