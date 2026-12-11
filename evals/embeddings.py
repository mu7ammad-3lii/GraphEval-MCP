"""Committed, network-free embedding cache for the evaluation suite."""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
from typing import Any

from evals.config import EMBEDDING_CACHE_PATH


def embedding_key(model_id: str, text: str) -> str:
    return hashlib.sha256(f"{model_id}:{text}".encode()).hexdigest()


class CachedEmbeddingProvider:
    """Reads frozen vectors and fails loudly on missing entries."""

    def __init__(self, path: Path = EMBEDDING_CACHE_PATH) -> None:
        self._path = path
        if not path.exists():
            raise FileNotFoundError(
                f"embedding cache not found at {path}; run `make eval-embeddings`"
            )
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            payload: dict[str, Any] = json.load(handle)
        self._model_id = str(payload["model_id"])
        self._dims = int(payload["dims"])
        raw_vectors = payload["vectors"]
        if not isinstance(raw_vectors, dict):
            raise ValueError("embedding cache vectors must be an object")
        self._vectors: dict[str, list[float]] = {
            str(key): [float(value) for value in vector] for key, vector in raw_vectors.items()
        }
        for key, vector in self._vectors.items():
            if len(vector) != self._dims:
                raise ValueError(
                    f"embedding cache entry {key} has {len(vector)} dims, expected {self._dims}"
                )

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def dims(self) -> int:
        return self._dims

    def embed(self, texts: list[str]) -> list[list[float]]:
        missing: list[str] = []
        vectors: list[list[float]] = []
        for text in texts:
            vector = self._vectors.get(embedding_key(self._model_id, text))
            if vector is None:
                missing.append(text)
                continue
            vectors.append(vector)
        if missing:
            previews = "\n".join(f"- {text[:120]!r}" for text in missing[:5])
            raise KeyError(
                f"embedding cache is missing {len(missing)} text(s):\n{previews}\n"
                "Run `make eval-embeddings` to rebuild it."
            )
        return vectors
