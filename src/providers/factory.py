"""Factory resolving the configured embedding provider."""

from __future__ import annotations

from src.config import Settings
from src.providers.base import EmbeddingProvider
from src.providers.fake import FakeEmbeddingProvider
from src.providers.openai import OpenAIEmbeddingProvider

_DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


def build_embedding_provider(settings: Settings) -> EmbeddingProvider:
    """Instantiate the embedding provider selected by configuration."""
    if settings.embedding_provider == "fake":
        return FakeEmbeddingProvider(model_id="fake-embedding", dims=settings.embedding_dims)

    if settings.embedding_provider == "openrouter":
        secret = settings.openrouter_api_key
        api_key = secret.get_secret_value() if secret is not None else ""
        if not api_key:
            raise ValueError("openrouter_api_key is required for OpenRouter embeddings")
        model = settings.embedding_model
        if "/" not in model:
            model = f"openai/{model}"
        return OpenAIEmbeddingProvider(
            api_key=api_key,
            model=model,
            dims=settings.embedding_dims,
            base_url=settings.embedding_base_url or _DEFAULT_OPENROUTER_BASE_URL,
        )

    api_key = settings.openai_api_key.get_secret_value() if settings.openai_api_key else ""
    return OpenAIEmbeddingProvider(
        api_key=api_key,
        model=settings.embedding_model,
        dims=settings.embedding_dims,
        base_url=settings.embedding_base_url,
    )
