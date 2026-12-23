"""Reciprocal Rank Fusion and token-budgeted context packing."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from src.ingestion.chunking import count_tokens
from src.retrieval.models import RetrievalItem


def reciprocal_rank_fusion(
    rankings: Iterable[Sequence[str]],
    *,
    k: int = 60,
    weights: Sequence[float] | None = None,
) -> dict[str, float]:
    """Fuse several ranked id lists using weight-adjusted RRF.

    ``weights`` aligns with ``rankings``; ``alpha`` for the graph path and
    ``1 - alpha`` for the vector path implement the graph trust weight. Items
    absent from a ranking contribute nothing for that path.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    ranking_list = list(rankings)
    if weights is None:
        weight_list = [1.0] * len(ranking_list)
    else:
        weight_list = list(weights)
        if len(weight_list) != len(ranking_list):
            raise ValueError("weights must align with rankings")
    scores: dict[str, float] = {}
    for weight, ranking in zip(weight_list, ranking_list, strict=True):
        for rank, item_id in enumerate(ranking, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + weight / (k + rank)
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
    max_items: int | None = None,
) -> tuple[list[RetrievalItem], int, bool]:
    """Greedily keep the highest-ranked items that fit the token/item budgets.

    Returns ``(kept_items, token_estimate, truncated)``. Once an item does not
    fit, packing stops so provenance order is preserved.
    """
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    if max_items is not None and max_items <= 0:
        raise ValueError("max_items must be positive")
    kept: list[RetrievalItem] = []
    used = 0
    truncated = False
    for item in items:
        if max_items is not None and len(kept) >= max_items:
            truncated = True
            break
        cost = count_tokens(item.text, encoding_name=encoding_name)
        if used + cost > max_tokens:
            truncated = True
            break
        kept.append(item)
        used += cost
    return kept, used, truncated
