"""Deterministic, network-free embedding backend for tests and CI."""

from __future__ import annotations

import hashlib
import math
import random


class FakeEmbeddingProvider:
    """Hash-seeded pseudo-random embeddings.

    The same ``(text, model_id, dims)`` triple always produces the same
    normalized vector, which keeps unit tests and offline CI reproducible
    without any API calls.
    """

    def __init__(self, *, model_id: str = "fake-embedding", dims: int = 1536) -> None:
        if dims <= 0:
            raise ValueError("dims must be positive")
        self._model_id = model_id
        self._dims = dims

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def dims(self) -> int:
        return self._dims

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    def _embed_one(self, text: str) -> list[float]:
        digest = hashlib.sha256(f"{self._model_id}:{text}".encode()).digest()
        rng = random.Random(int.from_bytes(digest, "big"))
        vector = [rng.uniform(-1.0, 1.0) for _ in range(self._dims)]
        norm = math.sqrt(sum(component * component for component in vector))
        if norm == 0.0:  # pragma: no cover - astronomically unlikely
            return [0.0] * self._dims
        return [component / norm for component in vector]
