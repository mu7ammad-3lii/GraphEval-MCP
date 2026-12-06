"""Deterministic, token-aware text chunking using tiktoken."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

# tiktoken downloads BPE files on first use into a temp dir by default, which is
# lost on reboot. Persist them under the user cache so offline runs keep working.
_DEFAULT_CACHE = Path.home() / ".cache" / "grapheval" / "tiktoken"
_CACHE_DIR = Path(os.environ.get("TIKTOKEN_CACHE_DIR") or _DEFAULT_CACHE)
_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("TIKTOKEN_CACHE_DIR", str(_CACHE_DIR))

import tiktoken  # noqa: E402  (must follow TIKTOKEN_CACHE_DIR setup)


@lru_cache(maxsize=8)
def _encoding(name: str) -> tiktoken.Encoding:
    return tiktoken.get_encoding(name)


def count_tokens(text: str, *, encoding_name: str = "cl100k_base") -> int:
    """Return the token count used by the configured embedding tokenizer."""
    return len(_encoding(encoding_name).encode(text))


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
