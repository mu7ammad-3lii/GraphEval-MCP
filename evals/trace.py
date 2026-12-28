"""Schemas and helpers for committed demo traces shown on the project site."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from src.agent.graph import AgentResponse

from evals.models import CaseResult, GoldenCase

TraceSource = Literal["live_cache", "recorded_fixtures"]
TraceMode = Literal["HYBRID_GRAPH", "VECTOR_ONLY"]
TraceSuite = Literal["acme", "vault", "supply_chain"]


def _default_modes() -> list[TraceMode]:
    return ["HYBRID_GRAPH", "VECTOR_ONLY"]


class TraceEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    evidence_id: str
    kind: Literal["chunk", "edge", "path"]
    label: str
    text: str
    expected: bool = False
    cited: bool = False
    extra: dict[str, object] = Field(default_factory=dict)


class TraceClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str
    citations: list[str] = Field(default_factory=list)


class TracePath(BaseModel):
    model_config = ConfigDict(extra="forbid")

    edges: list[str] = Field(default_factory=list)
    nodes: list[str] = Field(default_factory=list)


class DemoCaseTrace(BaseModel):
    model_config = ConfigDict(extra="forbid")

    suite: str
    case_id: str
    category: str
    mode: str
    title: str = ""
    query: str
    answer: str
    refused: bool
    claims: list[TraceClaim] = Field(default_factory=list)
    evidence: list[TraceEvidence] = Field(default_factory=list)
    paths: list[TracePath] = Field(default_factory=list)
    expected_facts: list[str] = Field(default_factory=list)
    forbidden_facts: list[str] = Field(default_factory=list)
    verifier_flag: bool = False
    retrieval_attempts: int = 0
    metrics: dict[str, float | int | bool] = Field(default_factory=dict)
    source: TraceSource = "recorded_fixtures"
    provider: str
    model: str
    recorded_at: str


class DemoTraceFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    generated_at: str
    embedding_model: str
    cases: dict[str, list[DemoCaseTrace]] = Field(default_factory=dict)


class DemoPick(BaseModel):
    model_config = ConfigDict(extra="forbid")

    suite: TraceSuite
    case_id: str = Field(min_length=1)
    modes: list[TraceMode] = Field(default_factory=_default_modes)
    title: str = ""


class DemoConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    provider: str = "gemini"
    model: str = "gemini-3.1-flash-lite"
    picks: list[DemoPick]


def trace_key(suite: str, case_id: str) -> str:
    """Stable key for one curated case (traces for each mode live under it)."""
    return f"{suite}:{case_id}"


def excerpt(text: str, limit: int = 400) -> str:
    """Collapse whitespace and cap text at ``limit`` characters."""
    normalized = " ".join(text.split())
    if len(normalized) <= limit:
        return normalized
    return normalized[: limit - 1].rstrip() + "…"


def _as_int(value: object, default: int) -> int:
    if isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return default
    return default


def _as_float(value: object, default: float) -> float:
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return default
    return default


def _chunk_label(metadata: Mapping[str, object], titles: Mapping[tuple[str, int], str]) -> str:
    document_id = str(metadata.get("document_id", "") or "")
    doc_version = _as_int(metadata.get("doc_version"), 1)
    chunk_index = _as_int(metadata.get("chunk_index"), 0)
    title = titles.get((document_id, doc_version)) or document_id or "document"
    version = f" v{doc_version}" if doc_version > 1 else ""
    return f"{title}{version} \u203a chunk {chunk_index}"


def _metadata_edges(metadata: Mapping[str, object]) -> list[dict[str, str]]:
    raw = metadata.get("edges")
    if not isinstance(raw, list):
        return []
    edges: list[dict[str, str]] = []
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        source = entry.get("source")
        relation = entry.get("relation_type")
        target = entry.get("target")
        if not (isinstance(source, str) and isinstance(relation, str) and isinstance(target, str)):
            continue
        edges.append({"source": source, "relation_type": relation, "target": target})
    return edges


def _trace_path(metadata: Mapping[str, object]) -> TracePath | None:
    edges = _metadata_edges(metadata)
    if not edges:
        return None
    nodes: list[str] = []
    labels: list[str] = []
    for edge in edges:
        source = edge["source"]
        target = edge["target"]
        if not nodes:
            nodes.append(source)
        nodes.append(target)
        labels.append(f"{source} --{edge['relation_type']}--> {target}")
    return TracePath(edges=labels, nodes=nodes)


def _trace_evidence(
    item: Mapping[str, object],
    *,
    expected_ids: set[str],
    cited_ids: set[str],
    direct_cited_ids: set[str],
    titles: Mapping[tuple[str, int], str],
) -> TraceEvidence | None:
    evidence_id = str(item.get("evidence_id", "") or "")
    if not evidence_id:
        return None
    raw_chunks = item.get("chunk_ids")
    raw_edges = item.get("edge_ids")
    chunk_ids = [f"chunk:{value}" for value in raw_chunks] if isinstance(raw_chunks, list) else []
    edge_ids = [f"edge:{value}" for value in raw_edges] if isinstance(raw_edges, list) else []
    refs = {evidence_id, *chunk_ids, *edge_ids}

    raw_metadata = item.get("metadata")
    metadata: dict[str, object] = dict(raw_metadata) if isinstance(raw_metadata, dict) else {}
    edges = _metadata_edges(metadata)

    if evidence_id.startswith("chunk:"):
        kind: Literal["chunk", "edge", "path"] = "chunk"
        label = _chunk_label(metadata, titles)
    elif evidence_id.startswith("path:"):
        kind = "path"
        count = len(edges)
        label = f"Graph path · {count} edge{'s' if count != 1 else ''}"
    else:
        kind = "edge"
        label = evidence_id

    extra: dict[str, object] = {
        "score": round(_as_float(item.get("score"), 0.0), 4),
    }
    if chunk_ids:
        extra["chunk_ids"] = chunk_ids
    if edge_ids:
        extra["edge_ids"] = edge_ids

    return TraceEvidence(
        evidence_id=evidence_id,
        kind=kind,
        label=label,
        text=excerpt(str(item.get("text", "") or "")),
        expected=bool(refs & expected_ids),
        cited=bool(refs & cited_ids) or evidence_id in direct_cited_ids,
        extra=extra,
    )


def build_demo_trace(
    *,
    suite: str,
    case: GoldenCase,
    mode: str,
    response: AgentResponse,
    result: CaseResult,
    provider: str,
    model: str,
    source: TraceSource,
    recorded_at: str,
    titles: Mapping[tuple[str, int], str],
    title: str = "",
) -> DemoCaseTrace:
    """Turn one agent response and its scored result into a portable trace."""
    expected_ids = set(result.expected_evidence_ids)
    cited_ids = set(result.cited_evidence_ids)
    direct_cited_ids = {citation.citation_id for citation in response.citations}

    evidence: list[TraceEvidence] = []
    paths: list[TracePath] = []
    for item in response.evidence:
        trace_evidence = _trace_evidence(
            item,
            expected_ids=expected_ids,
            cited_ids=cited_ids,
            direct_cited_ids=direct_cited_ids,
            titles=titles,
        )
        if trace_evidence is None:
            continue
        evidence.append(trace_evidence)
        if trace_evidence.kind == "path":
            raw_metadata = item.get("metadata")
            if isinstance(raw_metadata, dict):
                trace_path = _trace_path(raw_metadata)
                if trace_path is not None:
                    paths.append(trace_path)

    claims = [
        TraceClaim(text=claim.text, citations=list(claim.citation_ids)) for claim in response.claims
    ]
    metrics: dict[str, float | int | bool] = {
        "evidence_recall": round(result.evidence_recall, 4),
        "evidence_precision": round(result.evidence_precision, 4),
        "path_recall": round(result.path_recall, 4),
        "citation_precision": round(result.citation_precision, 4),
        "citation_recall": round(result.citation_recall, 4),
        "required_fact_coverage": round(result.required_fact_coverage, 4),
        "unsupported_citations": result.unsupported_citations,
        "correctness": result.correctness,
        "refused": result.refused,
        "false_refusal": result.false_refusal,
        "stale_answer": result.stale_answer,
        "latency_ms": round(result.latency_ms, 1),
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
    }
    return DemoCaseTrace(
        suite=suite,
        case_id=case.id,
        category=case.category,
        mode=mode,
        title=title or case.id,
        query=case.query,
        answer=result.answer,
        refused=result.refused,
        claims=claims,
        evidence=evidence,
        paths=paths,
        expected_facts=list(case.required_facts),
        forbidden_facts=list(case.forbidden_facts),
        verifier_flag=result.verifier_flag,
        retrieval_attempts=result.retrieval_attempts,
        metrics=metrics,
        source=source,
        provider=provider,
        model=model,
        recorded_at=recorded_at,
    )
