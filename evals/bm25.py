"""Offline BM25 retrieval-only baseline over the evaluation suites.

The goal is an apples-to-apples lexical baseline for the existing hybrid and
vector-only retrieval numbers, with **no** synthesis, embeddings, or database:

* only the latest ``doc_version`` per ``document_id`` is indexed, matching
  ``PostgresVectorStore``'s latest-version search;
* chunks come from the same ``chunk_text`` call (120/16 tokens by default) and
  top-k is the same ``retrieval_vector_top_k`` (5);
* BM25 returns up to ``top_k`` chunks with a positive score, and no graph
  edges, so combined evidence recall/precision includes expected edges that can
  never be retrieved;
* chunk-only recall/precision evaluate only cases with at least one expected
  chunk (edge-only cases are excluded from that denominator, not scored 1.0);
* multi-hop path recall is 0.0 by construction.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from statistics import mean

from pydantic import BaseModel, ConfigDict
from src.ingestion.chunking import chunk_text
from src.ingestion.normalization import normalize_name

from evals.config import eval_settings, suite_paths
from evals.corpus import corpus_documents, corpus_hash, load_golden, validate_references
from evals.models import CorpusDocument, EvalCategory, GoldenCase, GoldenDataset

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenization shared by documents and queries."""
    return _TOKEN_RE.findall(text.lower())


def chunk_evidence_id(document_id: str, doc_version: int, chunk_index: int) -> str:
    """Stable offline identifier for an expected or retrieved chunk."""
    return f"chunk:{document_id}:{doc_version}:{chunk_index}"


def edge_evidence_id(source: str, relation: str, target: str) -> str:
    """Stable offline identifier for an expected graph edge (never retrieved by BM25)."""
    return f"edge:{normalize_name(source)}|{relation}|{normalize_name(target)}"


@dataclass(frozen=True, slots=True)
class IndexedChunk:
    document_id: str
    doc_version: int
    chunk_index: int
    content: str

    @property
    def evidence_id(self) -> str:
        return chunk_evidence_id(self.document_id, self.doc_version, self.chunk_index)


@dataclass(frozen=True, slots=True)
class BM25Hit:
    chunk: IndexedChunk
    score: float

    @property
    def evidence_id(self) -> str:
        return self.chunk.evidence_id


def latest_documents(documents: Sequence[CorpusDocument]) -> list[CorpusDocument]:
    """Keep only the highest ``doc_version`` per ``document_id``, in stable order."""
    latest: dict[str, CorpusDocument] = {}
    for document in documents:
        current = latest.get(document.document_id)
        if current is None or document.doc_version > current.doc_version:
            latest[document.document_id] = document
    return [latest[document_id] for document_id in sorted(latest)]


class BM25Index:
    """Pure-Python Okapi BM25 index over latest-version corpus chunks."""

    def __init__(
        self,
        documents: Sequence[CorpusDocument],
        *,
        chunk_size_tokens: int,
        chunk_overlap_tokens: int,
        encoding_name: str = "cl100k_base",
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if k1 <= 0:
            raise ValueError("k1 must be positive")
        if not 0.0 <= b <= 1.0:
            raise ValueError("b must be between 0 and 1")
        self.k1 = k1
        self.b = b
        latest = latest_documents(documents)
        self.latest_versions: dict[str, int] = {
            document.document_id: document.doc_version for document in latest
        }
        chunks: list[IndexedChunk] = []
        frequencies: list[Counter[str]] = []
        lengths: list[int] = []
        document_frequency: Counter[str] = Counter()
        for document in latest:
            for chunk_index, content in enumerate(
                chunk_text(
                    document.text,
                    size_tokens=chunk_size_tokens,
                    overlap_tokens=chunk_overlap_tokens,
                    encoding_name=encoding_name,
                )
            ):
                tokens = tokenize(content)
                term_frequencies = Counter(tokens)
                chunks.append(
                    IndexedChunk(
                        document_id=document.document_id,
                        doc_version=document.doc_version,
                        chunk_index=chunk_index,
                        content=content,
                    )
                )
                frequencies.append(term_frequencies)
                lengths.append(len(tokens))
                document_frequency.update(term_frequencies.keys())
        self.chunks: tuple[IndexedChunk, ...] = tuple(chunks)
        self._frequencies = frequencies
        self._lengths = lengths
        count = len(chunks)
        self._average_length = sum(lengths) / count if count else 0.0
        self._idf: dict[str, float] = {
            term: math.log(1.0 + (count - df + 0.5) / (df + 0.5))
            for term, df in document_frequency.items()
        }

    def search(self, query: str, *, top_k: int = 5) -> list[BM25Hit]:
        """Return up to ``top_k`` positive-scoring chunks ordered by BM25 score."""
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if not self.chunks:
            return []
        query_terms = list(dict.fromkeys(tokenize(query)))
        if not query_terms:
            return []
        average_length = self._average_length or 1.0
        hits: list[BM25Hit] = []
        for index, chunk in enumerate(self.chunks):
            frequencies = self._frequencies[index]
            length = self._lengths[index]
            score = 0.0
            for term in query_terms:
                tf = frequencies.get(term, 0)
                if not tf:
                    continue
                idf = self._idf[term]
                denominator = tf + self.k1 * (1.0 - self.b + self.b * length / average_length)
                score += idf * (tf * (self.k1 + 1.0)) / denominator
            if score > 0.0:
                hits.append(BM25Hit(chunk=chunk, score=score))
        hits.sort(
            key=lambda hit: (
                -hit.score,
                hit.chunk.document_id,
                hit.chunk.doc_version,
                hit.chunk.chunk_index,
            )
        )
        return hits[:top_k]


def expected_evidence(
    case: GoldenCase, latest_versions: Mapping[str, int]
) -> tuple[list[str], list[str]]:
    """Resolve golden evidence refs to offline IDs (all evidence, chunk-only subset)."""
    all_ids: list[str] = []
    chunk_ids: list[str] = []
    for ref in case.expected_evidence:
        if ref.is_chunk:
            assert ref.document_id is not None
            assert ref.chunk_index is not None
            if ref.doc_version is not None:
                version = ref.doc_version
            else:
                if ref.document_id not in latest_versions:
                    raise KeyError(f"unknown document_id in expected evidence: {ref.document_id!r}")
                version = latest_versions[ref.document_id]
            key = chunk_evidence_id(ref.document_id, version, ref.chunk_index)
            all_ids.append(key)
            chunk_ids.append(key)
        else:
            assert ref.source is not None
            assert ref.relation is not None
            assert ref.target is not None
            all_ids.append(edge_evidence_id(ref.source, ref.relation, ref.target))
    return all_ids, chunk_ids


def _recall(expected: Sequence[str], actual: set[str]) -> float:
    expected_set = set(expected)
    if not expected_set:
        return 1.0
    return len(expected_set & actual) / len(expected_set)


def _precision(expected: Sequence[str], actual: set[str]) -> float:
    expected_set = set(expected)
    if not actual:
        return 1.0 if not expected_set else 0.0
    return len(expected_set & actual) / len(actual)


class BM25CaseResult(BaseModel):
    """Retrieval-only observation for one golden case."""

    model_config = ConfigDict(extra="forbid")

    case_id: str
    category: EvalCategory
    answerable: bool
    query: str
    expected_evidence_ids: list[str]
    retrieved_evidence_ids: list[str]
    expected_chunk_ids: list[str]
    evidence_recall: float | None = None
    evidence_precision: float | None = None
    chunk_recall: float | None = None
    chunk_precision: float | None = None
    path_recall: float | None = None


class BM25Summary(BaseModel):
    """Aggregate retrieval-only metrics for one suite."""

    model_config = ConfigDict(extra="forbid")

    cases: int
    answerable_cases: int
    unanswerable_cases: int
    evaluated_cases: int
    multi_hop_cases: int
    evidence_recall: float
    evidence_precision: float
    chunk_cases: int
    chunk_recall: float
    chunk_precision: float
    path_recall: float


class BM25Method(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = "bm25"
    k1: float
    b: float
    top_k: int
    chunk_size_tokens: int
    chunk_overlap_tokens: int
    encoding_name: str
    tokenizer: str = "lowercase [a-z0-9]+"
    latest_doc_version_only: bool = True
    synthesis: bool = False
    embeddings: bool = False
    notes: str = (
        "Offline lexical retrieval baseline. Returns up to top_k positive-scoring chunks; "
        "no graph edges are retrieved, so path recall is 0.0 and combined evidence metrics "
        "include expected edges that BM25 cannot return. Chunk-only metrics exclude cases "
        "without expected chunks."
    )


class SuiteBM25Report(BaseModel):
    model_config = ConfigDict(extra="forbid")

    suite: str
    corpus_hash: str
    documents_indexed: int
    chunks_indexed: int
    summary: BM25Summary
    cases: list[BM25CaseResult]


class BM25BaselineReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    generated_at: str
    metadata: BM25Method
    suites: list[SuiteBM25Report]


def evaluate_golden(
    documents: Sequence[CorpusDocument],
    golden: GoldenDataset,
    *,
    chunk_size_tokens: int,
    chunk_overlap_tokens: int,
    encoding_name: str = "cl100k_base",
    top_k: int = 5,
    k1: float = 1.5,
    b: float = 0.75,
) -> tuple[BM25Index, list[BM25CaseResult], BM25Summary]:
    """Run BM25 over one corpus/golden pair and compute retrieval-only metrics."""
    index = BM25Index(
        documents,
        chunk_size_tokens=chunk_size_tokens,
        chunk_overlap_tokens=chunk_overlap_tokens,
        encoding_name=encoding_name,
        k1=k1,
        b=b,
    )
    results: list[BM25CaseResult] = []
    for case in golden.cases:
        if case.category == "governance":
            continue
        expected_ids, expected_chunk_ids = expected_evidence(case, index.latest_versions)
        retrieved_ids = [hit.evidence_id for hit in index.search(case.query, top_k=top_k)]
        retrieved = set(retrieved_ids)
        if case.answerable:
            evidence_recall: float | None = _recall(expected_ids, retrieved)
            evidence_precision: float | None = _precision(expected_ids, retrieved)
            chunk_recall: float | None = None
            chunk_precision: float | None = None
            if expected_chunk_ids:
                chunk_recall = _recall(expected_chunk_ids, retrieved)
                chunk_precision = _precision(expected_chunk_ids, retrieved)
            path_recall: float | None = 0.0 if case.category == "multi_hop" else None
        else:
            evidence_recall = None
            evidence_precision = None
            chunk_recall = None
            chunk_precision = None
            path_recall = None
        results.append(
            BM25CaseResult(
                case_id=case.id,
                category=case.category,
                answerable=case.answerable,
                query=case.query,
                expected_evidence_ids=expected_ids,
                retrieved_evidence_ids=retrieved_ids,
                expected_chunk_ids=expected_chunk_ids,
                evidence_recall=evidence_recall,
                evidence_precision=evidence_precision,
                chunk_recall=chunk_recall,
                chunk_precision=chunk_precision,
                path_recall=path_recall,
            )
        )
    return index, results, summarize_bm25(results)


def summarize_bm25(results: Sequence[BM25CaseResult]) -> BM25Summary:
    """Aggregate answerable evidence metrics, with chunk-only denominators disjoint."""
    answerable = [result for result in results if result.answerable]
    evaluated = [result for result in answerable if result.expected_evidence_ids]
    chunk_cases = [result for result in answerable if result.expected_chunk_ids]
    multi_hop = [result for result in answerable if result.category == "multi_hop"]
    return BM25Summary(
        cases=len(results),
        answerable_cases=len(answerable),
        unanswerable_cases=sum(1 for result in results if not result.answerable),
        evaluated_cases=len(evaluated),
        multi_hop_cases=len(multi_hop),
        evidence_recall=mean(
            result.evidence_recall for result in evaluated if result.evidence_recall is not None
        )
        if evaluated
        else 0.0,
        evidence_precision=mean(
            result.evidence_precision
            for result in evaluated
            if result.evidence_precision is not None
        )
        if evaluated
        else 0.0,
        chunk_cases=len(chunk_cases),
        chunk_recall=mean(
            result.chunk_recall for result in chunk_cases if result.chunk_recall is not None
        )
        if chunk_cases
        else 0.0,
        chunk_precision=mean(
            result.chunk_precision for result in chunk_cases if result.chunk_precision is not None
        )
        if chunk_cases
        else 0.0,
        # BM25 retrieves chunks only; no graph path can ever be covered.
        path_recall=0.0,
    )


def evaluate_suite(suite: str, *, top_k: int | None = None) -> SuiteBM25Report:
    """Evaluate one registered suite fully offline from committed fixtures."""
    paths = suite_paths(suite)
    settings = eval_settings()
    golden = load_golden(paths.golden_path)
    validate_references(golden, paths.corpus_path)
    documents = corpus_documents(paths.corpus_path)
    resolved_top_k = settings.retrieval_vector_top_k if top_k is None else top_k
    index, results, summary = evaluate_golden(
        documents,
        golden,
        chunk_size_tokens=settings.chunk_size_tokens,
        chunk_overlap_tokens=settings.chunk_overlap_tokens,
        encoding_name=settings.tokenizer_encoding,
        top_k=resolved_top_k,
    )
    return SuiteBM25Report(
        suite=paths.name,
        corpus_hash=corpus_hash(paths.corpus_path),
        documents_indexed=len(index.latest_versions),
        chunks_indexed=len(index.chunks),
        summary=summary,
        cases=results,
    )


def build_report(
    suites: Sequence[str] | None = None, *, top_k: int | None = None
) -> BM25BaselineReport:
    """Evaluate the requested suites and wrap them in one auditable report."""
    selected = list(suites) if suites else ["acme", "vault", "supply_chain"]
    settings = eval_settings()
    resolved_top_k = settings.retrieval_vector_top_k if top_k is None else top_k
    suite_reports = [evaluate_suite(name, top_k=resolved_top_k) for name in selected]
    return BM25BaselineReport(
        generated_at=datetime.now(UTC).isoformat(timespec="seconds"),
        metadata=BM25Method(
            k1=1.5,
            b=0.75,
            top_k=resolved_top_k,
            chunk_size_tokens=settings.chunk_size_tokens,
            chunk_overlap_tokens=settings.chunk_overlap_tokens,
            encoding_name=settings.tokenizer_encoding,
        ),
        suites=suite_reports,
    )


def render_markdown(report: BM25BaselineReport) -> str:
    """Render a compact markdown summary table for README/docs."""
    lines = [
        "| Suite | Answerable | Evidence R / P (combined) | Chunk-only R / P | Path R |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    titles = {"acme": "Acme Cloud", "vault": "Vault Challenge", "supply_chain": "Supply-chain"}
    for suite in report.suites:
        summary = suite.summary
        title = titles.get(suite.suite, suite.suite)
        lines.append(
            f"| {title} | {summary.evaluated_cases} | "
            f"{summary.evidence_recall:.3f} / {summary.evidence_precision:.3f} | "
            f"{summary.chunk_recall:.3f} / {summary.chunk_precision:.3f} | "
            f"{summary.path_recall:.3f} |"
        )
    return "\n".join(lines)
