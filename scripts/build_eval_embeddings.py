"""Build the committed OpenRouter embedding cache for the evaluation suite."""

from __future__ import annotations

import gzip
import json
from datetime import UTC, datetime
from pathlib import Path

from evals.config import (
    CORPUS_PATH,
    EMBEDDING_CACHE_PATH,
    GOLDEN_PATH,
    live_settings,
)
from evals.corpus import corpus_hash, load_corpus, load_golden
from evals.embeddings import embedding_key
from src.ingestion.chunking import chunk_text
from src.ingestion.normalization import normalize_name
from src.providers.factory import build_embedding_provider


def collect_texts() -> list[str]:
    settings = live_settings()
    texts: set[str] = set()
    for document in load_corpus():
        contents = chunk_text(
            document.text,
            size_tokens=settings.chunk_size_tokens,
            overlap_tokens=settings.chunk_overlap_tokens,
            encoding_name=settings.tokenizer_encoding,
        )
        texts.update(contents)
        for entity in document.entities:
            texts.add(normalize_name(entity.name))
            texts.update(normalize_name(alias) for alias in entity.aliases)
    for case in load_golden().cases:
        texts.add(case.query)
    return sorted(texts)


def build_cache() -> tuple[Path, int, str]:
    settings = live_settings()
    provider = build_embedding_provider(settings)
    texts = collect_texts()
    vectors: list[list[float]] = []
    batch_size = 64
    for start in range(0, len(texts), batch_size):
        vectors.extend(provider.embed(texts[start : start + batch_size]))
    if len(vectors) != len(texts):
        raise RuntimeError("embedding provider returned an unexpected vector count")
    dims = provider.dims
    payload = {
        "schema_version": 1,
        "provider": settings.embedding_provider,
        "model_id": provider.model_id,
        "dims": dims,
        "corpus_sha256": corpus_hash(CORPUS_PATH),
        "generated_at": datetime.now(UTC).isoformat(),
        "source_files": {
            "corpus": str(CORPUS_PATH.relative_to(CORPUS_PATH.parents[2])),
            "golden": str(GOLDEN_PATH.relative_to(GOLDEN_PATH.parents[1])),
        },
        "vectors": {
            embedding_key(provider.model_id, text): vector
            for text, vector in zip(texts, vectors, strict=True)
        },
    }
    EMBEDDING_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = EMBEDDING_CACHE_PATH.with_suffix(f"{EMBEDDING_CACHE_PATH.suffix}.tmp")
    with gzip.open(temporary, "wt", encoding="utf-8") as handle:
        json.dump(payload, handle, separators=(",", ":"))
    temporary.replace(EMBEDDING_CACHE_PATH)
    return EMBEDDING_CACHE_PATH, len(texts), provider.model_id


def main() -> None:
    path, count, model_id = build_cache()
    print(f"wrote {count} embeddings for {model_id} to {path}")


if __name__ == "__main__":
    main()
