"""Factory resolving the configured embedding provider."""

from __future__ import annotations

from src.config import Settings
from src.providers.base import EmbeddingProvider
from src.providers.fake import FakeEmbeddingProvider
from src.providers.openai import OpenAIEmbeddingProvider


def build_embedding_provider(settings: Settings) -> EmbeddingProvider:
    """Instantiate the embedding provider selected by configuration."""
    if settings.embedding_provider == "fake":
        return FakeEmbeddingProvider(model_id="fake-embedding", dims=settings.embedding_dims)

    api_key = settings.openai_api_key.get_secret_value() if settings.openai_api_key else ""
    return OpenAIEmbeddingProvider(
        api_key=api_key,
        model=settings.embedding_model,
        dims=settings.embedding_dims,
    )
