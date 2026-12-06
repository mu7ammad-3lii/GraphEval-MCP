"""Unit tests for normalization and token-aware chunking."""

from __future__ import annotations

import pytest
from src.ingestion.chunking import chunk_text
from src.ingestion.normalization import normalize_name


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Acme Corp", "acme corp"),
        ("  ACME   Corporation  ", "acme corporation"),
        ("ACME-Corp_Inc.", "acme corp inc"),
        ("Caf\u00e9", "caf\u00e9"),
        ("!!!", ""),
    ],
)
def test_normalize_name(raw: str, expected: str) -> None:
    assert normalize_name(raw) == expected


def test_normalize_is_idempotent() -> None:
    once = normalize_name("Nova\u00a0Systems, Inc.")
    assert normalize_name(once) == once


def test_chunk_text_covers_all_words_with_overlap() -> None:
    words = [f"w{i}" for i in range(20)]
    chunks = chunk_text(" ".join(words), size_tokens=5, overlap_tokens=1)

    assert len(chunks) > 1
    combined = " ".join(chunks).split()
    assert all(word in combined for word in words)
    # Overlap means the first and second chunks share at least one word.
    assert set(chunks[0].split()) & set(chunks[1].split())


def test_chunk_text_empty() -> None:
    assert chunk_text("   ", size_tokens=4, overlap_tokens=1) == []


def test_chunk_text_rejects_bad_overlap() -> None:
    with pytest.raises(ValueError):
        chunk_text("a b c", size_tokens=2, overlap_tokens=2)
