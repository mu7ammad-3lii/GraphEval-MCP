"""Deterministic, token-aware text chunking using tiktoken."""

from __future__ import annotations

from functools import lru_cache

import tiktoken


@lru_cache(maxsize=8)
def _encoding(name: str) -> tiktoken.Encoding:
    return tiktoken.get_encoding(name)


def chunk_text(
    text: str,
    *,
    size_tokens: int,
    overlap_tokens: int,
    encoding_name: str = "cl100k_base",
) -> list[str]:
    """Split ``text`` into overlapping token windows.

    ``size_tokens`` and ``overlap_tokens`` are measured with tiktoken, matching
    the embedding model's tokenizer and the later context-budget accounting.
    """
    if size_tokens <= 0:
        raise ValueError("size_tokens must be positive")
    if overlap_tokens < 0 or overlap_tokens >= size_tokens:
        raise ValueError("overlap_tokens must satisfy 0 <= overlap_tokens < size_tokens")

    encoding = _encoding(encoding_name)
    tokens = encoding.encode(text)
    if not tokens:
        return []

    step = size_tokens - overlap_tokens
    chunks: list[str] = []
    start = 0
    while start < len(tokens):
        window = tokens[start : start + size_tokens]
        chunk = encoding.decode(window).strip()
        if chunk:
            chunks.append(chunk)
        if start + size_tokens >= len(tokens):
            break
        start += step
    return chunks
