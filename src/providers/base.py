"""Embedding provider abstraction so the stack is provider-agnostic."""

from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Minimal embedding contract shared by all backends."""

    @property
    def model_id(self) -> str:
        """Stable identifier of the embedding model (stored with vectors)."""
        ...

    @property
    def dims(self) -> int:
        """Vector dimensionality produced by :meth:`embed`."""
        ...

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts, preserving input order."""
        ...
