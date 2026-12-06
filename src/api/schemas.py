"""Request/response schemas for the versioned HTTP API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from src.ingestion.schemas import IngestionDocument


class IngestRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document: IngestionDocument
    project: bool = False


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=4000)
    hops: int | None = Field(default=None, ge=1, le=3)
    top_k: int | None = Field(default=None, ge=1, le=50)


class DecisionActionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["approve", "reject"] = "approve"
    reason: str | None = Field(default=None, max_length=2000)
