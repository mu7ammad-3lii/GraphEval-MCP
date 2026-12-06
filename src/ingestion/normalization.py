"""Name normalization used for aliasing, deduplication and deterministic IDs."""

from __future__ import annotations

import re
import unicodedata

_WHITESPACE = re.compile(r"\s+")
_SEPARATORS = re.compile(r"[\W_]+", re.UNICODE)


def normalize_name(value: str) -> str:
    """Return the canonical comparison key for an entity name.

    The transform is deterministic and idempotent so it can be safely applied
    before alias lookups and UUIDv5 minting:

    * Unicode NFKC normalization
    * case-folding
    * punctuation/separators (hyphens, underscores) collapsed to spaces
    * whitespace collapsing and trimming
    """
    normalized = unicodedata.normalize("NFKC", value).casefold()
    normalized = _SEPARATORS.sub(" ", normalized)
    normalized = _WHITESPACE.sub(" ", normalized).strip()
    return normalized
