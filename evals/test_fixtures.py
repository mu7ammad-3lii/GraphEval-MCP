"""Network-free checks for committed corpus, golden, and embedding fixtures."""

from __future__ import annotations

import gzip
import json
from collections import Counter

from scripts.build_eval_embeddings import collect_texts

from evals.config import EMBEDDING_CACHE_PATH
from evals.corpus import corpus_hash, load_corpus, load_golden, validate_references
from evals.embeddings import CachedEmbeddingProvider


def test_corpus_and_golden_references_are_consistent() -> None:
    corpus = load_corpus()
    golden = load_golden()
    validate_references(golden)

    assert len(corpus) == 11
    assert len({document.document_id for document in corpus}) == 10
    assert len(golden.cases) == 30
    assert Counter(case.category for case in golden.cases) == {
        "single_hop": 8,
        "multi_hop": 12,
        "ambiguous": 4,
        "unanswerable": 4,
        "governance": 2,
    }
    assert all(case.expected_paths for case in golden.cases if case.category == "multi_hop")
    assert all(not case.answerable for case in golden.cases if case.category == "unanswerable")


def test_embedding_cache_covers_every_corpus_text_and_query() -> None:
    with gzip.open(EMBEDDING_CACHE_PATH, "rt", encoding="utf-8") as handle:
        payload = json.load(handle)
    provider = CachedEmbeddingProvider()
    texts = collect_texts()

    assert payload["corpus_sha256"] == corpus_hash()
    assert provider.model_id == payload["model_id"]
    assert provider.dims == payload["dims"] == 1536
    assert len(payload["vectors"]) == len(texts)
    vectors = provider.embed(texts)
    assert len(vectors) == len(texts)
    assert all(len(vector) == provider.dims for vector in vectors)
