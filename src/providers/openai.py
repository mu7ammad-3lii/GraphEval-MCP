"""OpenAI embedding backend (default production provider)."""

from __future__ import annotations

from openai import OpenAI


class OpenAIEmbeddingProvider:
    """Batches requests against the OpenAI embeddings API."""

    def __init__(
        self,
        *,
        api_key: str,
        model: str = "text-embedding-3-small",
        dims: int = 1536,
        base_url: str | None = None,
        batch_size: int = 256,
        client: OpenAI | None = None,
    ) -> None:
        if not api_key and client is None:
            raise ValueError("api_key is required for OpenAIEmbeddingProvider")
        self._client = client or OpenAI(api_key=api_key, base_url=base_url)
        self._model = model
        self._dims = dims
        self._batch_size = batch_size

    @property
    def model_id(self) -> str:
        return self._model

    @property
    def dims(self) -> int:
        return self._dims

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            response = self._client.embeddings.create(
                input=batch,
                model=self._model,
                dimensions=self._dims,
            )
            ordered = sorted(response.data, key=lambda item: item.index)
            vectors.extend(list(item.embedding) for item in ordered)
        return vectors
