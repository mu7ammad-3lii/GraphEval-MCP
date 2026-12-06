"""Spec-compatible facade for query-time entity linking."""

from src.retrieval.entity_linker import EntityDirectory, QueryEntityLinker

__all__ = ["EntityDirectory", "QueryEntityLinker"]
