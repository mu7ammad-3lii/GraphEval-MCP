"""Typed application configuration loaded from the environment / .env."""

from __future__ import annotations

from functools import lru_cache
from typing import Literal
from uuid import UUID

from pydantic import Field, SecretStr, field_validator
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
    default_tenant_id: str = "default"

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

    # Chunking
    chunk_size: int = 800
    chunk_overlap: int = 100

    # Outbox projector
    projector_batch_size: int = 50
    projector_max_attempts: int = 5
    projector_poll_interval_seconds: float = 1.0

    # Telemetry
    otel_enabled: bool = False
    otel_exporter_otlp_endpoint: str | None = None
    otel_sample_ratio: float = Field(default=1.0, ge=0.0, le=1.0)

    @field_validator("chunk_overlap")
    @classmethod
    def _overlap_lt_size(cls, value: int, info: object) -> int:
        size = getattr(info, "data", {}).get("chunk_size", 800)
        if value >= size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return value

    @field_validator("review_threshold")
    @classmethod
    def _review_lt_merge(cls, value: float, info: object) -> float:
        merge = getattr(info, "data", {}).get("merge_threshold", 0.92)
        if value >= merge:
            raise ValueError("review_threshold must be smaller than merge_threshold")
        return value


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()
