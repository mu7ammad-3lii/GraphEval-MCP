"""Network-free checks for committed corpus, golden, and embedding fixtures."""

from __future__ import annotations

import gzip
import json
from collections import Counter

import pytest
from scripts.build_eval_embeddings import collect_texts

from evals.config import suite_paths
from evals.corpus import corpus_hash, load_corpus, load_golden, validate_references
from evals.embeddings import CachedEmbeddingProvider


@pytest.mark.parametrize(
    ("suite", "documents", "unique_documents", "categories"),
    [
        (
            "acme",
            11,
            10,
            {
                "single_hop": 8,
                "multi_hop": 12,
                "ambiguous": 4,
                "unanswerable": 4,
                "governance": 2,
            },
        ),
        (
            "vault",
            35,
            35,
            {
                "single_hop": 4,
                "multi_hop": 5,
                "ambiguous": 2,
                "unanswerable": 2,
                "governance": 2,
            },
        ),
        (
            "supply_chain",
            16,
            15,
            {
                "single_hop": 11,
                "multi_hop": 6,
                "ambiguous": 2,
                "unanswerable": 5,
                "governance": 2,
            },
        ),
    ],
)
def test_corpus_and_golden_references_are_consistent(
    suite: str,
    documents: int,
    unique_documents: int,
    categories: dict[str, int],
) -> None:
    paths = suite_paths(suite)
    corpus = load_corpus(paths.corpus_path)
    golden = load_golden(paths.golden_path)
    validate_references(golden, paths.corpus_path)

    assert len(corpus) == documents
    assert len({document.document_id for document in corpus}) == unique_documents
    assert len(golden.cases) == sum(categories.values())
    assert Counter(case.category for case in golden.cases) == categories
    assert all(case.expected_paths for case in golden.cases if case.category == "multi_hop")
    assert all(not case.answerable for case in golden.cases if case.category == "unanswerable")


@pytest.mark.parametrize("suite", ["acme", "vault", "supply_chain"])
def test_embedding_cache_covers_every_corpus_text_and_query(suite: str) -> None:
    paths = suite_paths(suite)
    with gzip.open(paths.embedding_cache_path, "rt", encoding="utf-8") as handle:
        payload = json.load(handle)
    provider = CachedEmbeddingProvider(paths.embedding_cache_path)
    texts = collect_texts(suite)

    assert payload["corpus_sha256"] == corpus_hash(paths.corpus_path)
    assert provider.model_id == payload["model_id"]
    assert provider.dims == payload["dims"] == 1536
    assert len(payload["vectors"]) == len(texts)
    vectors = provider.embed(texts)
    assert len(vectors) == len(texts)
    assert all(len(vector) == provider.dims for vector in vectors)
