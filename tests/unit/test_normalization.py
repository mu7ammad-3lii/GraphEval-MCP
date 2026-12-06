"""Unit tests for normalization and deterministic chunking."""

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


def test_chunk_text_overlap_and_coverage() -> None:
    words = [f"w{i}" for i in range(10)]
    chunks = chunk_text(" ".join(words), size=4, overlap=1)

    assert chunks[0] == "w0 w1 w2 w3"
    assert chunks[1] == "w3 w4 w5 w6"
    assert chunks[-1].endswith("w9")
    # Every word appears in at least one chunk.
    combined = " ".join(chunks)
    assert all(word in combined.split() for word in words)


def test_chunk_text_empty() -> None:
    assert chunk_text("   ", size=4, overlap=1) == []


def test_chunk_text_rejects_bad_overlap() -> None:
    with pytest.raises(ValueError):
        chunk_text("a b c", size=2, overlap=2)
