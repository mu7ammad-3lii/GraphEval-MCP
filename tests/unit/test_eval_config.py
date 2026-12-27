"""Unit tests for suite-scoped evaluation paths."""

from __future__ import annotations

from pathlib import Path

import pytest
from evals.config import EVAL_ROOT, SUPPORTED_SUITES, current_suite, suite_paths


def test_supported_suites_include_acme_vault_and_supply_chain() -> None:
    assert SUPPORTED_SUITES == ("acme", "vault", "supply_chain")


def test_suite_paths_keep_acme_layout() -> None:
    paths = suite_paths("acme")

    assert paths.root == EVAL_ROOT
    assert paths.corpus_path == EVAL_ROOT / "corpus" / "acme_cloud.json"
    assert paths.golden_path == EVAL_ROOT / "golden_dataset.json"
    assert paths.embedding_cache_path == (
        EVAL_ROOT / "embeddings" / "openrouter-text-embedding-3-small.json.gz"
    )
    assert paths.synthesis_recordings_path == EVAL_ROOT / "recordings" / "synthesis.json"
    assert paths.results_path == EVAL_ROOT / "results" / "ci.json"
    assert paths.benchmark_results_path == EVAL_ROOT / "results" / "benchmark.json"


def test_suite_paths_are_scoped_for_vault() -> None:
    paths = suite_paths("vault")

    assert paths.root == EVAL_ROOT / "suites" / "vault"
    assert paths.corpus_path == EVAL_ROOT / "suites" / "vault" / "corpus.json"
    assert paths.golden_path == EVAL_ROOT / "suites" / "vault" / "golden_dataset.json"
    assert paths.embedding_cache_path == (
        EVAL_ROOT / "suites" / "vault" / "embeddings" / "openrouter-text-embedding-3-small.json.gz"
    )
    assert paths.synthesis_recordings_path == (
        EVAL_ROOT / "suites" / "vault" / "recordings" / "synthesis.json"
    )
    assert paths.results_path == EVAL_ROOT / "results" / "vault_ci.json"
    assert paths.benchmark_results_path == EVAL_ROOT / "results" / "vault_benchmark.json"


def test_suite_paths_are_scoped_for_supply_chain() -> None:
    paths = suite_paths("supply_chain")

    assert paths.root == EVAL_ROOT / "suites" / "supply_chain"
    assert paths.corpus_path == EVAL_ROOT / "suites" / "supply_chain" / "corpus.json"
    assert paths.golden_path == EVAL_ROOT / "suites" / "supply_chain" / "golden_dataset.json"
    assert paths.embedding_cache_path == (
        EVAL_ROOT
        / "suites"
        / "supply_chain"
        / "embeddings"
        / "openrouter-text-embedding-3-small.json.gz"
    )
    assert paths.synthesis_recordings_path == (
        EVAL_ROOT / "suites" / "supply_chain" / "recordings" / "synthesis.json"
    )
    assert paths.results_path == EVAL_ROOT / "results" / "supply_chain_ci.json"
    assert paths.benchmark_results_path == (
        EVAL_ROOT / "results" / "supply_chain_benchmark.json"
    )


def test_current_suite_defaults_to_acme(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("EVAL_SUITE", raising=False)

    assert current_suite() == "acme"
    assert suite_paths().name == "acme"


def test_current_suite_reads_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EVAL_SUITE", " Vault ")

    assert current_suite() == "vault"
    assert suite_paths().corpus_path == suite_paths("vault").corpus_path


def test_invalid_suite_fails_clearly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EVAL_SUITE", "unknown")

    with pytest.raises(ValueError, match="unsupported EVAL_SUITE"):
        current_suite()
    with pytest.raises(ValueError, match="unsupported suite"):
        suite_paths("unknown")


def test_paths_are_pathlib_instances() -> None:
    for paths in (
        suite_paths("acme"),
        suite_paths("vault"),
        suite_paths("supply_chain"),
    ):
        assert all(
            isinstance(value, Path)
            for value in (
                paths.corpus_path,
                paths.golden_path,
                paths.embedding_cache_path,
                paths.synthesis_recordings_path,
                paths.results_path,
                paths.benchmark_results_path,
            )
        )
