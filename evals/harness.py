"""Evaluation harness: ingest, retrieve, replay synthesis and score results."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

from neo4j import Driver
from psycopg_pool import ConnectionPool
from src.agent.decision import (
    DecisionContext,
    DecisionProvider,
    DecisionResult,
    build_decision_provider,
)
from src.agent.graph import AgentResponse, HybridAgent
from src.agent.llm import SynthesisProvider
from src.config import Settings
from src.db.postgres import create_pool, make_uow_factory
from src.ingestion.neo4j_client import create_driver
from src.ingestion.normalization import normalize_name
from src.ingestion.pipeline import IngestionPipeline
from src.ingestion.projector import Projector
from src.ingestion.resolver import EntityResolver
from src.ingestion.schemas import IngestionDocument
from src.providers.base import EmbeddingProvider
from src.retrieval.entity_directory import PostgresEntityDirectory
from src.retrieval.entity_linker import QueryEntityLinker
from src.retrieval.graph_store import Neo4jGraphStore
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.vector_store import PostgresVectorStore

from evals.config import EVAL_OTHER_TENANT, EVAL_TENANT, eval_settings
from evals.embeddings import CachedEmbeddingProvider
from evals.metrics import calculate_mode_summary, path_is_covered
from evals.models import (
    CaseResult,
    EvalReport,
    EvidenceRef,
    GoldenCase,
    ModeSummary,
)

_TRUNCATE = """
TRUNCATE decision_requests, impact_alerts, outbox_events, canonical_edges,
         document_chunks, documents, canonical_entity_aliases, canonical_entities,
         tool_audit_log
RESTART IDENTITY CASCADE
"""


class FixedDecisionProvider:
    """Force one retrieval mode so vector-only and hybrid are directly comparable."""

    def __init__(self, mode: str, alpha: float = 0.5) -> None:
        self.result = DecisionResult(
            retrieval_mode=mode,
            governance="AUTO_APPROVE",
            risk_score=0.0,
            confidence=0.5,
            reason_codes=["evaluation_fixed_mode"],
            alpha=max(0.1, min(0.9, alpha)),
            provider="evaluation",
        )

    def evaluate(self, context: DecisionContext) -> DecisionResult:
        return self.result


@dataclass
class Expectations:
    evidence_ids: list[str]
    entity_ids: list[str]
    path_edge_ids: list[list[str]]


@dataclass
class EvalStack:
    settings: Settings
    pool: ConnectionPool
    driver: Driver
    embedder: EmbeddingProvider
    retriever: HybridRetriever
    pipeline: IngestionPipeline
    projector: Projector

    def close(self) -> None:
        self.pool.close()
        self.driver.close()


def build_stack(
    *,
    settings: Settings | None = None,
    embedder: EmbeddingProvider | None = None,
) -> EvalStack:
    current = settings or eval_settings()
    current_embedder = embedder or CachedEmbeddingProvider()
    pool = create_pool(current)
    driver = create_driver(current)
    graph_store = Neo4jGraphStore(
        driver,
        database=current.neo4j_database,
        timeout_seconds=current.retrieval_graph_timeout_seconds,
    )
    retriever = HybridRetriever(
        vector_store=PostgresVectorStore(pool),
        graph_store=graph_store,
        linker=QueryEntityLinker(embedder=current_embedder, settings=current),
        directory=PostgresEntityDirectory(pool),
        embedder=current_embedder,
        settings=current,
    )
    pipeline = IngestionPipeline(
        uow_factory=make_uow_factory(pool),
        resolver=EntityResolver(embedder=current_embedder, settings=current),
        embedder=current_embedder,
        settings=current,
    )
    return EvalStack(
        settings=current,
        pool=pool,
        driver=driver,
        embedder=current_embedder,
        retriever=retriever,
        pipeline=pipeline,
        projector=Projector(pool=pool, driver=driver, settings=current),
    )


def reset_storage(stack: EvalStack) -> None:
    with stack.pool.connection() as conn:
        conn.execute(_TRUNCATE)
    with stack.driver.session(database=stack.settings.neo4j_database) as session:
        for tenant in (EVAL_TENANT, EVAL_OTHER_TENANT):
            session.run(
                "MATCH (n:OntologyNode {tenant_id: $tenant_id}) DETACH DELETE n",
                tenant_id=str(tenant),
            ).consume()


def ingest_corpus(stack: EvalStack, documents: Sequence[IngestionDocument]) -> None:
    for document in documents:
        stack.pipeline.ingest(document)
    for _ in range(100):
        if stack.projector.run_once() == 0:
            return
    raise RuntimeError("projector did not drain the eval outbox")


def make_agent(
    stack: EvalStack,
    synthesis: SynthesisProvider,
    *,
    mode: str = "HYBRID_GRAPH",
) -> HybridAgent:
    alpha = stack.settings.graph_fusion_weight
    return HybridAgent(
        retriever=stack.retriever,
        decision=FixedDecisionProvider(mode, alpha=alpha),
        synthesis=synthesis,
        settings=stack.settings,
    )


def make_vector_agent(stack: EvalStack, synthesis: SynthesisProvider) -> HybridAgent:
    return HybridAgent(
        retriever=stack.retriever,
        decision=FixedDecisionProvider("VECTOR_ONLY", alpha=0.1),
        synthesis=synthesis,
        settings=stack.settings,
    )


def build_expectations(
    stack: EvalStack, cases: Sequence[GoldenCase], *, tenant: UUID = EVAL_TENANT
) -> dict[str, Expectations]:
    return {
        case.id: Expectations(
            evidence_ids=resolve_evidence_ids(stack.pool, tenant, case.expected_evidence),
            entity_ids=resolve_entity_ids(stack.pool, tenant, case.expected_entities),
            path_edge_ids=[
                resolve_path_edge_ids(stack.pool, tenant, path) for path in case.expected_paths
            ],
        )
        for case in cases
        if case.category != "governance"
    }


def resolve_entity_ids(pool: ConnectionPool, tenant: UUID, names: Sequence[str]) -> list[str]:
    ids: list[str] = []
    with pool.connection() as conn:
        for name in names:
            row: Any = conn.execute(
                "SELECT canonical_id FROM canonical_entities "
                "WHERE tenant_id = %s AND normalized_name = %s",
                (tenant, normalize_name(name)),
            ).fetchone()
            if row is None:
                raise KeyError(f"canonical entity not found: {name!r}")
            ids.append(str(row["canonical_id"]))
    return ids


def resolve_evidence_ids(
    pool: ConnectionPool, tenant: UUID, refs: Sequence[EvidenceRef]
) -> list[str]:
    ids: list[str] = []
    with pool.connection() as conn:
        for ref in refs:
            if ref.is_chunk:
                assert ref.document_id is not None
                assert ref.chunk_index is not None
                row: Any = conn.execute(
                    "SELECT chunk_id FROM document_chunks "
                    "WHERE tenant_id = %s AND document_id = %s AND chunk_index = %s "
                    "AND doc_version = COALESCE(%s, ("
                    "  SELECT max(doc_version) FROM documents "
                    "  WHERE tenant_id = %s AND document_id = %s"
                    "))",
                    (
                        tenant,
                        ref.document_id,
                        ref.chunk_index,
                        ref.doc_version,
                        tenant,
                        ref.document_id,
                    ),
                ).fetchone()
                if row is None:
                    raise KeyError(f"chunk not found: {ref.model_dump()}")
                ids.append(f"chunk:{row['chunk_id']}")
            else:
                assert ref.source is not None
                assert ref.relation is not None
                assert ref.target is not None
                row = conn.execute(
                    "SELECT e.edge_id FROM canonical_edges e "
                    "JOIN canonical_entities s ON s.canonical_id = e.source_id "
                    "JOIN canonical_entities t ON t.canonical_id = e.target_id "
                    "WHERE e.tenant_id = %s AND e.relation_type = %s "
                    "AND s.normalized_name = %s AND t.normalized_name = %s",
                    (
                        tenant,
                        ref.relation,
                        normalize_name(ref.source),
                        normalize_name(ref.target),
                    ),
                ).fetchone()
                if row is None:
                    raise KeyError(f"edge not found: {ref.model_dump()}")
                ids.append(f"edge:{row['edge_id']}")
    return ids


def resolve_path_edge_ids(pool: ConnectionPool, tenant: UUID, path: Sequence[str]) -> list[str]:
    edge_ids: list[str] = []
    for index in range(0, len(path) - 2, 2):
        source, relation, target = path[index], path[index + 1], path[index + 2]
        row: Any = None
        with pool.connection() as conn:
            row = conn.execute(
                "SELECT e.edge_id FROM canonical_edges e "
                "JOIN canonical_entities s ON s.canonical_id = e.source_id "
                "JOIN canonical_entities t ON t.canonical_id = e.target_id "
                "WHERE e.tenant_id = %s AND e.relation_type = %s "
                "AND s.normalized_name = %s AND t.normalized_name = %s",
                (tenant, relation, normalize_name(source), normalize_name(target)),
            ).fetchone()
        if row is None:
            raise KeyError(f"path edge not found: {source!r} {relation!r} {target!r}")
        edge_ids.append(f"edge:{row['edge_id']}")
    return edge_ids


def _retrieved_evidence(response: AgentResponse) -> tuple[set[str], list[list[str]]]:
    ids: set[str] = set()
    paths: list[list[str]] = []
    for item in response.evidence:
        for chunk_id in item.get("chunk_ids", []):
            ids.add(f"chunk:{chunk_id}")
        edge_ids = [f"edge:{edge_id}" for edge_id in item.get("edge_ids", [])]
        ids.update(edge_ids)
        if item.get("source_type") == "edge" and edge_ids:
            paths.append(edge_ids)
    return ids, paths


def _linked_entity_ids(response: AgentResponse) -> set[str]:
    return {str(entity["canonical_id"]) for entity in response.linked_entities}


def _cited_ids(response: AgentResponse) -> set[str]:
    cited: set[str] = set()
    path_ids: set[str] = set()
    for citation in response.citations:
        if citation.citation_id.startswith("path:"):
            path_ids.add(citation.citation_id)
        else:
            cited.add(citation.citation_id)
    if path_ids:
        for item in response.evidence:
            if item.get("evidence_id") not in path_ids:
                continue
            cited.update(f"chunk:{chunk_id}" for chunk_id in item.get("chunk_ids", []))
            cited.update(f"edge:{edge_id}" for edge_id in item.get("edge_ids", []))
    return cited


def _coverage(expected: Sequence[str], actual: set[str]) -> float:
    if not expected:
        return 1.0
    return len(set(expected) & actual) / len(set(expected))


def _precision(expected: Sequence[str], actual: set[str]) -> float:
    if not actual:
        return 1.0 if not expected else 0.0
    return len(set(expected) & actual) / len(actual)


def _path_recall(expected_paths: Sequence[Sequence[str]], actual: Sequence[Sequence[str]]) -> float:
    if not expected_paths:
        return 1.0
    covered = sum(1 for expected in expected_paths if path_is_covered(expected, actual))
    return covered / len(expected_paths)


def _fact_coverage(case: GoldenCase, answer: str) -> float:
    if not case.required_facts:
        return 1.0
    lowered = answer.lower()
    return sum(1 for fact in case.required_facts if fact.lower() in lowered) / len(
        case.required_facts
    )


def _forbidden_fact_hits(case: GoldenCase, answer: str) -> list[str]:
    if not case.forbidden_facts:
        return []
    lowered = answer.lower()
    return [fact for fact in case.forbidden_facts if fact.lower() in lowered]


def score_response(
    *,
    case: GoldenCase,
    expectations: Expectations,
    response: AgentResponse,
    mode: str,
    latency_ms: float,
) -> CaseResult:
    """Score one agent response with the deterministic harness metrics."""
    retrieved_ids, retrieved_paths = _retrieved_evidence(response)
    cited_ids = _cited_ids(response)
    expected_ids = set(expectations.evidence_ids)
    supported_ids = retrieved_ids | {
        item["evidence_id"]
        for item in response.evidence
        if isinstance(item.get("evidence_id"), str)
    }
    unsupported = len(cited_ids - supported_ids)
    refused = bool(response.insufficient_evidence)
    false_refusal = bool(case.answerable and refused)
    fact_coverage = _fact_coverage(case, response.answer)
    forbidden_hits = _forbidden_fact_hits(case, response.answer)
    citation_precision = _precision(expectations.evidence_ids, cited_ids)
    citation_recall = _coverage(expectations.evidence_ids, cited_ids)
    evidence_recall = _coverage(expectations.evidence_ids, retrieved_ids)
    evidence_precision = _precision(expectations.evidence_ids, set(retrieved_ids))
    entity_coverage = _coverage(expectations.entity_ids, _linked_entity_ids(response))
    path_recall = _path_recall(expectations.path_edge_ids, retrieved_paths)
    correctness = (
        refused
        if not case.answerable
        else (not refused and fact_coverage == 1.0 and unsupported == 0 and not forbidden_hits)
    )
    return CaseResult(
        case_id=case.id,
        category=case.category,
        mode=mode,
        query=case.query,
        answer=response.answer,
        expected_evidence_ids=sorted(expected_ids),
        retrieved_evidence_ids=sorted(retrieved_ids),
        cited_evidence_ids=sorted(cited_ids),
        expected_entity_ids=expectations.entity_ids,
        linked_entity_ids=sorted(_linked_entity_ids(response)),
        expected_path_edge_ids=expectations.path_edge_ids,
        retrieved_path_edge_ids=retrieved_paths,
        evidence_recall=evidence_recall,
        evidence_precision=evidence_precision,
        entity_coverage=entity_coverage,
        path_recall=path_recall,
        citation_precision=citation_precision,
        citation_recall=citation_recall,
        unsupported_citations=unsupported,
        required_fact_coverage=fact_coverage,
        expected_forbidden_facts=list(case.forbidden_facts),
        forbidden_fact_hits=forbidden_hits,
        stale_answer=bool(forbidden_hits),
        refused=refused,
        false_refusal=false_refusal,
        verifier_flag=response.verifier_flag,
        retrieval_attempts=response.retrieval_attempts,
        max_vector_similarity=response.max_vector_similarity,
        latency_ms=latency_ms,
        prompt_tokens=int(response.usage.get("prompt_tokens", 0)),
        completion_tokens=int(response.usage.get("completion_tokens", 0)),
        cost_usd=float(response.usage.get("cost_usd", 0.0)),
        decision=dict(response.decision),
        correctness=correctness,
    )


async def evaluate_case(
    *,
    agent: HybridAgent,
    case: GoldenCase,
    expectations: Expectations,
    mode: str,
    tenant: UUID = EVAL_TENANT,
) -> CaseResult:
    started = time.perf_counter()
    response = await agent.aquery(tenant, case.query)
    latency_ms = (time.perf_counter() - started) * 1000.0
    return score_response(
        case=case,
        expectations=expectations,
        response=response,
        mode=mode,
        latency_ms=latency_ms,
    )


def evaluate_governance(settings: Settings, case: GoldenCase) -> tuple[str, str]:
    provider: DecisionProvider = build_decision_provider(settings)
    high_risk = case.mutating and case.severity in {"high", "critical"}
    has_expected_entities = bool(case.expected_entities)
    if has_expected_entities:
        link_confidence = 1.0
        resolved_count = len(case.expected_entities)
    elif high_risk:
        link_confidence = 0.1
        resolved_count = 0
    else:
        link_confidence = 1.0
        resolved_count = 3
    result = provider.evaluate(
        DecisionContext(
            tenant_id=EVAL_TENANT,
            query=case.query,
            intent_type="mutation" if case.mutating else "lookup",
            mutating=case.mutating,
            entity_link_confidence=link_confidence,
            resolved_entity_count=resolved_count,
            hops_requested=2,
            severity=case.severity,
            caller_id="evaluation",
        )
    )
    return result.governance, result.retrieval_mode


def summarize(
    results: Sequence[CaseResult],
    *,
    mode: str,
    stability: float = 1.0,
) -> ModeSummary:
    return calculate_mode_summary(results, mode=mode, stability=stability)


def write_report(
    *,
    path: Path,
    results: Sequence[CaseResult],
    modes: Sequence[ModeSummary],
    settings: Settings,
    corpus_hash: str,
    metadata: dict[str, object] | None = None,
) -> EvalReport:
    report = EvalReport(
        generated_at=datetime.now(UTC).isoformat(),
        corpus_schema_version=1,
        corpus_hash=corpus_hash,
        embedding_model=settings.embedding_model,
        modes=list(modes),
        cases=list(results),
        metadata={
            "embedding_dims": settings.embedding_dims,
            "chunk_size_tokens": settings.chunk_size_tokens,
            "retrieval_min_similarity": settings.retrieval_min_similarity,
            "retrieval_vector_top_k": settings.retrieval_vector_top_k,
            **(metadata or {}),
        },
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return report
