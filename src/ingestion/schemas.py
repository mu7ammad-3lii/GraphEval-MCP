"""Strict Pydantic v2 extraction schemas for ontology-constrained ingestion."""

from __future__ import annotations

from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from src.ingestion.models import NodeLabel, RelationType
from src.ingestion.normalization import normalize_name

Severity = Literal["low", "medium", "high", "critical"]


class ExtractedEntity(BaseModel):
    """A single entity extracted from a document, constrained to the ontology."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=256)
    entity_type: NodeLabel
    aliases: list[str] = Field(default_factory=list)
    properties: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _distinct_aliases(self) -> ExtractedEntity:
        normalized = {normalize_name(self.name)}
        for alias in self.aliases:
            candidate = normalize_name(alias)
            if not candidate:
                raise ValueError(f"entity {self.name!r} has a blank alias")
            if candidate in normalized:
                raise ValueError(f"entity {self.name!r} has a duplicate alias {alias!r}")
            normalized.add(candidate)
        return self


class ExtractedEdge(BaseModel):
    """A directed, typed relationship between two declared entities."""

    model_config = ConfigDict(extra="forbid")

    source: str = Field(min_length=1, max_length=256)
    target: str = Field(min_length=1, max_length=256)
    rel_type: RelationType
    source_type: NodeLabel
    target_type: NodeLabel
    evidence_chunk_index: int = Field(default=0, ge=0)
    weight: float = Field(default=1.0, ge=0.0)
    properties: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _no_self_loops(self) -> ExtractedEdge:
        if normalize_name(self.source) == normalize_name(self.target):
            raise ValueError("self-referential edges are not allowed")
        return self


class IngestionDocument(BaseModel):
    """A document plus its ontology-constrained extracted graph."""

    model_config = ConfigDict(extra="forbid")

    tenant_id: UUID
    document_id: str | None = Field(default=None, max_length=256)
    doc_version: int = Field(default=1, ge=1)
    title: str = Field(min_length=1, max_length=512)
    source_uri: str | None = Field(default=None, max_length=2048)
    text: str = Field(min_length=1)
    entities: list[ExtractedEntity] = Field(default_factory=list)
    edges: list[ExtractedEdge] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_graph(self) -> IngestionDocument:
        declared: dict[str, NodeLabel] = {}
        for entity in self.entities:
            key = normalize_name(entity.name)
            if key in declared:
                raise ValueError(f"duplicate entity declaration: {entity.name!r}")
            declared[key] = entity.entity_type

        for edge in self.edges:
            for side, label in (("source", edge.source_type), ("target", edge.target_type)):
                key = normalize_name(getattr(edge, side))
                if key not in declared:
                    raise ValueError(
                        f"edge {edge.rel_type!r} references undeclared {side} {getattr(edge, side)!r}"
                    )
                if declared[key] != label:
                    raise ValueError(
                        f"edge {side} {getattr(edge, side)!r} type mismatch: "
                        f"declared {declared[key]!r}, edge says {label!r}"
                    )
        return self
