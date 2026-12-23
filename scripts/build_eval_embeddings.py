"""Build the committed OpenRouter embedding cache for an evaluation suite."""

from __future__ import annotations

import argparse
import gzip
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from evals.config import (
    PROJECT_ROOT,
    SUPPORTED_SUITES,
    live_settings,
    suite_paths,
)
from evals.corpus import corpus_hash, load_corpus, load_golden
from evals.embeddings import embedding_key
from src.ingestion.chunking import chunk_text
from src.ingestion.normalization import normalize_name
from src.providers.factory import build_embedding_provider


def collect_texts(suite: str | None = None) -> list[str]:
    settings = live_settings()
    paths = suite_paths(suite)
    texts: set[str] = set()
    for document in load_corpus(paths.corpus_path):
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
    for case in load_golden(paths.golden_path).cases:
        texts.add(case.query)
    return sorted(texts)


def _display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def build_cache(suite: str | None = None) -> tuple[Path, int, str]:
    paths = suite_paths(suite)
    settings = live_settings()
    provider = build_embedding_provider(settings)
    texts = collect_texts(paths.name)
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
        "corpus_sha256": corpus_hash(paths.corpus_path),
        "generated_at": datetime.now(UTC).isoformat(),
        "source_files": {
            "corpus": _display_path(paths.corpus_path),
            "golden": _display_path(paths.golden_path),
        },
        "vectors": {
            embedding_key(provider.model_id, text): vector
            for text, vector in zip(texts, vectors, strict=True)
        },
    }
    cache_path = paths.embedding_cache_path
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache_path.with_suffix(f"{cache_path.suffix}.tmp")
    with gzip.open(temporary, "wt", encoding="utf-8") as handle:
        json.dump(payload, handle, separators=(",", ":"))
    temporary.replace(cache_path)
    return cache_path, len(texts), provider.model_id


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite",
        choices=SUPPORTED_SUITES,
        default=None,
        help="evaluation suite (defaults to EVAL_SUITE or acme)",
    )
    args = parser.parse_args(argv)
    path, count, model_id = build_cache(args.suite)
    print(f"wrote {count} embeddings for {model_id} to {path}")


if __name__ == "__main__":
    main()
