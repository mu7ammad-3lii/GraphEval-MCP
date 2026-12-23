"""Unit tests for RRF fusion and token budgeting."""

from __future__ import annotations

from src.ingestion.chunking import count_tokens
from src.retrieval.fusion import (
    order_by_fusion,
    pack_within_budget,
    reciprocal_rank_fusion,
)
from src.retrieval.models import RetrievalItem


def _item(item_id: str, text: str = "word", kind: str = "chunk") -> RetrievalItem:
    return RetrievalItem(item_id=item_id, kind=kind, text=text, score=0.0)  # type: ignore[arg-type]


def test_rrf_rewards_items_present_in_both_rankings() -> None:
    scores = reciprocal_rank_fusion([["a", "b"], ["b", "c"]], k=60)

    assert scores["b"] > scores["a"]
    assert scores["b"] > scores["c"]
    assert scores["a"] > 0


def test_rrf_rejects_invalid_k() -> None:
    try:
        reciprocal_rank_fusion([["a"]], k=0)
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("expected ValueError")


def test_order_by_fusion_breaks_ties_chunks_first() -> None:
    items = {item.item_id: item for item in (_item("path:1", kind="path"), _item("chunk:1"))}
    scores = {"path:1": 0.5, "chunk:1": 0.5}

    ordered = order_by_fusion(items, scores)

    assert [item.item_id for item in ordered] == ["chunk:1", "path:1"]


def test_pack_within_budget_stops_at_limit() -> None:
    items = [_item(f"chunk:{index}") for index in range(3)]
    budget = count_tokens(items[0].text) + count_tokens(items[1].text)

    kept, used, truncated = pack_within_budget(items, max_tokens=budget)

    assert [item.item_id for item in kept] == ["chunk:0", "chunk:1"]
    assert used <= budget
    assert truncated is True


def test_pack_within_budget_keeps_everything_when_it_fits() -> None:
    items = [_item("chunk:0"), _item("chunk:1")]

    kept, _used, truncated = pack_within_budget(items, max_tokens=1000)

    assert len(kept) == 2
    assert truncated is False


def test_pack_within_budget_enforces_max_items() -> None:
    items = [_item(f"chunk:{index}") for index in range(4)]

    kept, _used, truncated = pack_within_budget(items, max_tokens=1000, max_items=2)

    assert [item.item_id for item in kept] == ["chunk:0", "chunk:1"]
    assert truncated is True


def test_pack_within_budget_rejects_invalid_max_items() -> None:
    try:
        pack_within_budget([_item("chunk:0")], max_tokens=100, max_items=0)
    except ValueError:
        pass
    else:  # pragma: no cover
        raise AssertionError("expected ValueError")
