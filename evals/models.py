"""Schemas for the Acme Cloud evaluation corpus, golden set and results."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from src.agent.decision import Governance, RetrievalMode
from src.ingestion.models import RelationType
from src.ingestion.schemas import ExtractedEdge, ExtractedEntity, Severity

EvalCategory = Literal["single_hop", "multi_hop", "ambiguous", "unanswerable", "governance"]


class CorpusDocument(BaseModel):
    """A corpus document with its authored ontology-constrained graph."""

    model_config = ConfigDict(extra="forbid")

    document_id: str = Field(min_length=1, max_length=256)
    doc_version: int = Field(default=1, ge=1)
    title: str = Field(min_length=1, max_length=512)
    source_uri: str | None = Field(default=None, max_length=2048)
    text: str = Field(min_length=1)
    entities: list[ExtractedEntity] = Field(default_factory=list)
    edges: list[ExtractedEdge] = Field(default_factory=list)


class CorpusFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    description: str = ""
    documents: list[CorpusDocument]


class EvidenceRef(BaseModel):
    """A semantic reference to a ground-truth chunk or graph edge."""

    model_config = ConfigDict(extra="forbid")

    document_id: str | None = None
    chunk_index: int | None = Field(default=None, ge=0)
    doc_version: int | None = Field(default=None, ge=1)
    source: str | None = None
    relation: RelationType | None = None
    target: str | None = None

    @model_validator(mode="after")
    def _exactly_one_kind(self) -> EvidenceRef:
        chunk_fields = (self.document_id, self.chunk_index)
        edge_fields = (self.source, self.relation, self.target)
        is_chunk = all(value is not None for value in chunk_fields)
        is_edge = all(value is not None for value in edge_fields)
        if is_chunk == is_edge:
            raise ValueError("evidence must be either a chunk or an edge reference")
        if self.doc_version is not None and not is_chunk:
            raise ValueError("doc_version is only valid for chunk references")
        return self

    @property
    def is_chunk(self) -> bool:
        return self.document_id is not None

    @property
    def is_edge(self) -> bool:
        return self.source is not None


class GoldenCase(BaseModel):
    """One evaluation question with its expected evidence and outcome."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1, max_length=128)
    category: EvalCategory
    query: str = Field(min_length=1, max_length=2000)
    expected_entities: list[str] = Field(default_factory=list)
    expected_evidence: list[EvidenceRef] = Field(default_factory=list)
    expected_paths: list[list[str]] = Field(default_factory=list)
    required_facts: list[str] = Field(default_factory=list)
    forbidden_facts: list[str] = Field(default_factory=list)
    answerable: bool = True
    mutating: bool = False
    severity: Severity | None = None
    expected_governance: Governance | None = None
    expected_retrieval_mode: RetrievalMode | None = None

    @model_validator(mode="after")
    def _category_contract(self) -> GoldenCase:
        if self.category == "unanswerable" and self.answerable:
            raise ValueError("unanswerable cases must set answerable=false")
        if self.category == "governance" and self.expected_governance is None:
            raise ValueError("governance cases need expected_governance")
        if self.category == "multi_hop" and not self.expected_paths:
            raise ValueError("multi-hop cases need at least one expected path")
        if self.category in {"single_hop", "multi_hop", "ambiguous"} and not self.expected_evidence:
            raise ValueError("retrieval cases need expected evidence")
        for path in self.expected_paths:
            if len(path) < 3 or len(path) % 2 == 0:
                raise ValueError("expected paths must alternate names and relations")
        return self


class GoldenDataset(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    description: str = ""
    cases: list[GoldenCase]


class CaseResult(BaseModel):
    """One query/mode observation, suitable for JSON reports."""

    case_id: str
    category: EvalCategory
    mode: str
    query: str
    answer: str
    expected_evidence_ids: list[str] = Field(default_factory=list)
    retrieved_evidence_ids: list[str] = Field(default_factory=list)
    cited_evidence_ids: list[str] = Field(default_factory=list)
    expected_entity_ids: list[str] = Field(default_factory=list)
    linked_entity_ids: list[str] = Field(default_factory=list)
    expected_path_edge_ids: list[list[str]] = Field(default_factory=list)
    retrieved_path_edge_ids: list[list[str]] = Field(default_factory=list)
    evidence_recall: float = 0.0
    evidence_precision: float = 0.0
    entity_coverage: float = 0.0
    path_recall: float = 0.0
    citation_precision: float = 0.0
    citation_recall: float = 0.0
    unsupported_citations: int = 0
    required_fact_coverage: float = 0.0
    expected_forbidden_facts: list[str] = Field(default_factory=list)
    forbidden_fact_hits: list[str] = Field(default_factory=list)
    stale_answer: bool = False
    refused: bool = False
    false_refusal: bool = False
    verifier_flag: bool = False
    retrieval_attempts: int = 0
    max_vector_similarity: float = 0.0
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    decision: dict[str, object] = Field(default_factory=dict)
    correctness: bool = False
    error: str | None = None

    @property
    def signature(self) -> tuple[object, ...]:
        return (
            self.answer,
            tuple(self.cited_evidence_ids),
            self.refused,
            self.verifier_flag,
            self.mode,
        )


class ModeSummary(BaseModel):
    mode: str
    cases: int
    answerable_cases: int
    unanswerable_cases: int
    evidence_recall: float
    evidence_precision: float
    entity_coverage: float
    path_recall: float
    citation_precision: float
    citation_recall: float
    unsupported_citations: int
    required_fact_coverage: float
    stale_answer_rate: float = 0.0
    forbidden_fact_hits: int = 0
    refusal_accuracy: float
    false_refusal_rate: float
    stability: float
    p50_latency_ms: float
    p95_latency_ms: float
    total_prompt_tokens: int
    total_completion_tokens: int
    total_cost_usd: float


class EvalReport(BaseModel):
    schema_version: int = 1
    generated_at: str
    corpus_schema_version: int
    corpus_hash: str
    embedding_model: str
    modes: list[ModeSummary]
    cases: list[CaseResult]
    metadata: dict[str, object] = Field(default_factory=dict)
