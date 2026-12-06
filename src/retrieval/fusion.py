"""Reciprocal Rank Fusion and token-budgeted context packing."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from src.ingestion.chunking import count_tokens
from src.retrieval.models import RetrievalItem


def reciprocal_rank_fusion(rankings: Iterable[Sequence[str]], *, k: int = 60) -> dict[str, float]:
    """Fuse several ranked id lists using ``1 / (k + rank)``.

    Items absent from a ranking contribute nothing for that path, which is the
    standard RRF behaviour. Returns a mapping of item id to fused score.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item_id in enumerate(ranking, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + rank)
    return scores


def order_by_fusion(
    items: dict[str, RetrievalItem], scores: dict[str, float]
) -> list[RetrievalItem]:
    """Order items by fused score, breaking ties deterministically."""
    return sorted(
        (item for item in items.values() if item.item_id in scores),
        key=lambda item: (-scores[item.item_id], item.kind != "chunk", item.item_id),
    )


def pack_within_budget(
    items: Sequence[RetrievalItem],
    *,
    max_tokens: int,
    encoding_name: str = "cl100k_base",
) -> tuple[list[RetrievalItem], int, bool]:
    """Greedily keep the highest-ranked items that fit the token budget.

    Returns ``(kept_items, token_estimate, truncated)``. Once an item does not
    fit, packing stops so provenance order is preserved.
    """
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    kept: list[RetrievalItem] = []
    used = 0
    truncated = False
    for item in items:
        cost = count_tokens(item.text, encoding_name=encoding_name)
        if used + cost > max_tokens:
            truncated = True
            break
        kept.append(item)
        used += cost
    return kept, used, truncated
