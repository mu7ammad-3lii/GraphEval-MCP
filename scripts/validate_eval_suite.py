"""Strict validation for real-documentation evaluation suites."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit
from uuid import UUID

from evals.corpus import validate_references
from evals.models import CorpusDocument, CorpusFile, GoldenCase, GoldenDataset
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from src.ingestion.chunking import chunk_text, count_tokens
from src.ingestion.models import NodeLabel, RelationType
from src.ingestion.normalization import normalize_name
from src.ingestion.schemas import ExtractedEdge, IngestionDocument

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SUITE_ROOTS = {
    "vault": PROJECT_ROOT / "evals" / "suites" / "vault",
}
ALLOWED_HOSTS = frozenset({"developer.hashicorp.com"})
ALLOWED_PATH_PREFIX = "/vault/docs/"
VERSIONED_PATH = re.compile(r"^/vault/docs/v\d+(?:\.\d+)*\.x(?:/|$)")
CHUNK_SIZE_TOKENS = 120
CHUNK_OVERLAP_TOKENS = 16
MIN_DOCUMENTS = 30
MAX_DOCUMENTS = 40
MAX_DOCUMENT_TOKENS = 2000
MAX_QUOTE_CHARS = 500
MIN_GOLDEN_CASES = 14
MIN_SINGLE_HOP = 3
MIN_BRIDGE_CASES = 5
MIN_AMBIGUOUS = 2
MIN_UNANSWERABLE = 2
MIN_GOVERNANCE = 2
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("OpenAI/OpenRouter key", re.compile(r"\bsk-(?:or-v1-)?[A-Za-z0-9_-]{20,}\b")),
    ("Vault token", re.compile(r"\bhvs\.[A-Za-z0-9_-]{10,}\b")),
    ("GitHub token", re.compile(r"\b(?:ghp|github_pat)_[A-Za-z0-9_]{20,}\b")),
    ("private key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    (
        "credential assignment",
        re.compile(
            r"""(?ix)(?:api[_-]?key|access[_-]?token|secret[_-]?key|client[_-]?secret)"""
            r"""\s*[:=]\s*["'][A-Za-z0-9/_\-.+=]{16,}["']"""
        ),
    ),
)
GENERIC_NAMES = frozenset(
    {
        "vault",
        "pod",
        "token",
        "policy",
        "lease",
        "secret",
        "secret engine",
        "role",
        "database",
        "engine",
        "credential",
        "connection",
    }
)
GOVERNANCE_REQUIRED_FIELDS = ("mutating", "severity", "expected_governance")

DocumentKey = tuple[str, int]
EdgeKey = tuple[str, str, str]


class SuiteValidationError(ValueError):
    """Raised when suite files fail structural or semantic validation."""

    def __init__(self, issues: Sequence[str]) -> None:
        self.issues = list(issues)
        super().__init__("; ".join(self.issues))


class RegistryEntity(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=256)
    entity_type: NodeLabel
    aliases: list[str] = Field(default_factory=list)
    source_uri: str | None = Field(default=None, max_length=2048)


class EntityRegistry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    description: str = ""
    entities: list[RegistryEntity]


class DocumentProvenance(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: str = Field(min_length=1, max_length=256)
    doc_version: int = Field(default=1, ge=1)
    source_uri: str = Field(min_length=1, max_length=2048)
    fetched_at: datetime
    fetch_sha256: str
    raw_path: str = Field(min_length=1, max_length=512)

    @field_validator("fetch_sha256")
    @classmethod
    def _valid_sha256(cls, value: str) -> str:
        if not SHA256_RE.fullmatch(value):
            raise ValueError("fetch_sha256 must be 64 lowercase hexadecimal characters")
        return value

    @field_validator("fetched_at")
    @classmethod
    def _aware_timestamp(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("fetched_at must include a timezone offset")
        return value


class EdgeProvenance(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: str = Field(min_length=1, max_length=256)
    doc_version: int = Field(default=1, ge=1)
    source: str = Field(min_length=1, max_length=256)
    rel_type: RelationType
    target: str = Field(min_length=1, max_length=256)
    source_uri: str = Field(min_length=1, max_length=2048)
    quote: str = Field(min_length=8, max_length=MAX_QUOTE_CHARS)


class ProvenanceFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    description: str = ""
    documents: list[DocumentProvenance]
    edges: list[EdgeProvenance]


@dataclass(slots=True)
class CorpusIndex:
    documents: dict[DocumentKey, CorpusDocument]
    chunks: dict[DocumentKey, list[str]]
    edges: dict[DocumentKey, dict[EdgeKey, ExtractedEdge]]
    global_edges: set[EdgeKey]
    latest_version: dict[str, int]


def _load_model[ModelT: BaseModel](path: Path, model: type[ModelT]) -> ModelT:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SuiteValidationError([f"{path.name}: {exc}"]) from exc
    try:
        return model.model_validate(payload)
    except ValidationError as exc:
        details = []
        for error in exc.errors():
            location = ".".join(str(part) for part in error["loc"]) or "<root>"
            details.append(f"{path.name}: {location}: {error['msg']}")
        raise SuiteValidationError(details) from exc


def _canonical_source_uri(value: str) -> tuple[str | None, str | None]:
    try:
        parts = urlsplit(value)
    except ValueError as exc:
        return None, f"invalid source URI: {exc}"
    if parts.scheme != "https":
        return None, "source URI must use https"
    hostname = parts.hostname
    if hostname not in ALLOWED_HOSTS:
        return None, f"source URI host {hostname!r} is not allowlisted"
    if parts.username or parts.password or parts.port is not None:
        return None, "source URI must not contain credentials or a port"
    if parts.query or parts.fragment:
        return None, "source URI must not contain a query string or fragment"
    path = parts.path.rstrip("/") or "/"
    if not path.startswith(ALLOWED_PATH_PREFIX):
        return None, f"source URI path must start with {ALLOWED_PATH_PREFIX!r}"
    if VERSIONED_PATH.match(path):
        return None, "versioned Vault docs trees are not allowed as source URIs"
    if ".." in path.split("/"):
        return None, "source URI path must not contain '..'"
    canonical = urlunsplit(("https", hostname or "", path, "", ""))
    if canonical != value:
        return None, f"source URI must be canonical ({canonical})"
    return canonical, None


def _collapse_whitespace(value: str) -> str:
    return " ".join(value.split())


def _validate_registry(
    registry: EntityRegistry,
) -> tuple[dict[str, RegistryEntity], set[str]]:
    issues: list[str] = []
    canonical: dict[str, RegistryEntity] = {}
    claimed: dict[str, str] = {}
    for entity in registry.entities:
        key = normalize_name(entity.name)
        if not key:
            issues.append(f"entities.json: blank canonical name {entity.name!r}")
            continue
        if key in canonical:
            issues.append(f"entities.json: duplicate canonical entity {entity.name!r}")
            continue
        canonical[key] = entity
        if key in GENERIC_NAMES:
            issues.append(f"entities.json: canonical name {entity.name!r} is too generic")
        if entity.source_uri is not None:
            _, uri_error = _canonical_source_uri(entity.source_uri)
            if uri_error is not None:
                issues.append(f"entities.json: {entity.name!r}: {uri_error}")

    for entity in registry.entities:
        owner = normalize_name(entity.name)
        local_keys: set[str] = set()
        keys = [owner]
        for alias in entity.aliases:
            alias_key = normalize_name(alias)
            if not alias_key:
                issues.append(f"entities.json: {entity.name!r} has a blank alias")
                continue
            if alias_key in GENERIC_NAMES:
                issues.append(
                    f"entities.json: {entity.name!r} has generic alias {alias!r}; "
                    "use a distinctive phrase"
                )
            if alias_key in local_keys or alias_key == owner:
                issues.append(f"entities.json: {entity.name!r} has duplicate alias {alias!r}")
            local_keys.add(alias_key)
            keys.append(alias_key)
        for key in keys:
            previous = claimed.get(key)
            if previous is not None and previous != owner:
                issues.append(
                    f"entities.json: registry key {key!r} is claimed by both "
                    f"{previous!r} and {owner!r}"
                )
            else:
                claimed[key] = owner
    if issues:
        raise SuiteValidationError(issues)
    canonical_names = {entity.name for entity in registry.entities}
    return canonical, canonical_names


def _validate_corpus(
    corpus: CorpusFile,
    registry: dict[str, RegistryEntity],
    *,
    allow_scaffold: bool,
) -> CorpusIndex:
    issues: list[str] = []
    documents: dict[DocumentKey, CorpusDocument] = {}
    chunks: dict[DocumentKey, list[str]] = {}
    edges: dict[DocumentKey, dict[EdgeKey, ExtractedEdge]] = {}
    global_edges: set[EdgeKey] = set()
    versions: dict[str, list[int]] = defaultdict(list)
    latest_version: dict[str, int] = {}
    source_owners: dict[str, str] = {}

    if not allow_scaffold and not MIN_DOCUMENTS <= len(corpus.documents) <= MAX_DOCUMENTS:
        issues.append(
            f"corpus.json: expected {MIN_DOCUMENTS}-{MAX_DOCUMENTS} documents, "
            f"found {len(corpus.documents)}"
        )

    for document in corpus.documents:
        document_key = (document.document_id, document.doc_version)
        if document_key in documents:
            issues.append(
                f"corpus.json: duplicate document identity "
                f"{document.document_id!r} v{document.doc_version}"
            )
            continue
        documents[document_key] = document
        versions[document.document_id].append(document.doc_version)
        latest_version[document.document_id] = max(
            latest_version.get(document.document_id, 0), document.doc_version
        )

        context = f"corpus.json: {document.document_id} v{document.doc_version}"
        try:
            IngestionDocument(tenant_id=UUID(int=0), **document.model_dump())
        except ValidationError as exc:
            for error in exc.errors():
                location = ".".join(str(part) for part in error["loc"]) or "<root>"
                issues.append(f"{context}: {location}: {error['msg']}")

        if document.source_uri is None:
            issues.append(f"{context}: source_uri is required")
            source_uri: str | None = None
        else:
            source_uri, uri_error = _canonical_source_uri(document.source_uri)
            if uri_error is not None:
                issues.append(f"{context}: {uri_error}")
            elif source_uri is not None:
                previous_owner = source_owners.get(source_uri)
                if previous_owner is not None and previous_owner != document.document_id:
                    issues.append(
                        f"{context}: duplicate canonical source URI {source_uri} "
                        f"(also used by {previous_owner!r})"
                    )
                else:
                    source_owners[source_uri] = document.document_id

        token_count = count_tokens(document.text)
        if token_count > MAX_DOCUMENT_TOKENS:
            issues.append(
                f"{context}: document is {token_count} tokens; maximum is {MAX_DOCUMENT_TOKENS}"
            )

        document_chunks = chunk_text(
            document.text,
            size_tokens=CHUNK_SIZE_TOKENS,
            overlap_tokens=CHUNK_OVERLAP_TOKENS,
        )
        chunks[document_key] = document_chunks

        declared_names: dict[str, str] = {}
        for entity in document.entities:
            entity_key = normalize_name(entity.name)
            declared_names[entity_key] = entity.name
            registered = registry.get(entity_key)
            if registered is None:
                issues.append(
                    f"{context}: entity {entity.name!r} is not in entities.json "
                    "(corpus must use canonical registry names)"
                )
                continue
            if entity.name != registered.name:
                issues.append(
                    f"{context}: entity {entity.name!r} must use canonical spelling "
                    f"{registered.name!r}"
                )
            if entity.entity_type != registered.entity_type:
                issues.append(
                    f"{context}: entity {entity.name!r} has type {entity.entity_type!r}; "
                    f"registry says {registered.entity_type!r}"
                )
            registered_aliases = {normalize_name(alias) for alias in registered.aliases}
            for alias in entity.aliases:
                if normalize_name(alias) not in registered_aliases:
                    issues.append(
                        f"{context}: entity {entity.name!r} alias {alias!r} is not in "
                        "entities.json for that canonical entity"
                    )

        document_edges: dict[EdgeKey, ExtractedEdge] = {}
        for edge in document.edges:
            source_name = declared_names.get(normalize_name(edge.source))
            target_name = declared_names.get(normalize_name(edge.target))
            if source_name != edge.source:
                issues.append(
                    f"{context}: edge source {edge.source!r} must use the canonical "
                    f"entity spelling {source_name!r}"
                )
            if target_name != edge.target:
                issues.append(
                    f"{context}: edge target {edge.target!r} must use the canonical "
                    f"entity spelling {target_name!r}"
                )
            if edge.evidence_chunk_index >= len(document_chunks):
                issues.append(
                    f"{context}: edge {edge.source!r} {edge.rel_type} {edge.target!r} "
                    f"has evidence_chunk_index {edge.evidence_chunk_index}, but only "
                    f"{len(document_chunks)} chunk(s) exist"
                )
            edge_key: EdgeKey = (
                normalize_name(edge.source),
                str(edge.rel_type),
                normalize_name(edge.target),
            )
            if edge_key in document_edges:
                issues.append(
                    f"{context}: duplicate edge {edge.source!r} {edge.rel_type} "
                    f"{edge.target!r}; each authored edge needs unique provenance"
                )
                continue
            document_edges[edge_key] = edge
            global_edges.add(edge_key)
        edges[document_key] = document_edges

    for document_id, document_versions in sorted(versions.items()):
        expected_versions = list(range(1, max(document_versions) + 1))
        if sorted(document_versions) != expected_versions:
            issues.append(
                f"corpus.json: {document_id!r} versions must be contiguous from 1; "
                f"found {sorted(document_versions)}"
            )

    if issues:
        raise SuiteValidationError(issues)
    return CorpusIndex(
        documents=documents,
        chunks=chunks,
        edges=edges,
        global_edges=global_edges,
        latest_version=latest_version,
    )


def _validate_raw_path(
    raw_path: str,
    *,
    suite_dir: Path,
    context: str,
    issues: list[str],
) -> Path | None:
    if "\\" in raw_path:
        issues.append(f"{context}: raw_path must use forward slashes")
        return None
    if not raw_path.startswith("raw/"):
        issues.append(f"{context}: raw_path must be under raw/")
        return None
    parts = raw_path.split("/")
    if any(part in {"", ".", ".."} for part in parts):
        issues.append(f"{context}: raw_path must be a normalized relative path under raw/")
        return None
    raw_root = (suite_dir / "raw").resolve()
    candidate = (suite_dir / raw_path).resolve()
    try:
        candidate.relative_to(raw_root)
    except ValueError:
        issues.append(f"{context}: raw_path escapes the suite raw/ directory")
        return None
    return candidate


def _validate_provenance(
    provenance: ProvenanceFile,
    index: CorpusIndex,
    suite_dir: Path,
    *,
    check_raw: bool,
) -> None:
    issues: list[str] = []
    documents: dict[DocumentKey, DocumentProvenance] = {}
    for doc_record in provenance.documents:
        doc_key = (doc_record.document_id, doc_record.doc_version)
        if doc_key in documents:
            issues.append(
                f"provenance.json: duplicate document provenance for "
                f"{doc_record.document_id!r} v{doc_record.doc_version}"
            )
            continue
        documents[doc_key] = doc_record
        document = index.documents.get(doc_key)
        if document is None:
            issues.append(
                f"provenance.json: orphan document provenance "
                f"{doc_record.document_id!r} v{doc_record.doc_version}"
            )
            continue
        context = f"provenance.json: {doc_record.document_id} v{doc_record.doc_version}"
        _, uri_error = _canonical_source_uri(doc_record.source_uri)
        if uri_error is not None:
            issues.append(f"{context}: {uri_error}")
        elif document.source_uri != doc_record.source_uri:
            issues.append(
                f"{context}: source_uri {doc_record.source_uri!r} does not match corpus "
                f"source_uri {document.source_uri!r}"
            )
        raw_file = _validate_raw_path(
            doc_record.raw_path, suite_dir=suite_dir, context=context, issues=issues
        )
        if check_raw:
            if raw_file is None:
                continue
            if not raw_file.is_file():
                issues.append(f"{context}: raw file not found: {doc_record.raw_path}")
            else:
                digest = hashlib.sha256(raw_file.read_bytes()).hexdigest()
                if digest != doc_record.fetch_sha256:
                    issues.append(
                        f"{context}: raw file SHA-256 mismatch; expected "
                        f"{doc_record.fetch_sha256}, got {digest}"
                    )

    for missing_key in sorted(index.documents):
        if missing_key not in documents:
            issues.append(
                f"provenance.json: missing document provenance for "
                f"{missing_key[0]!r} v{missing_key[1]}"
            )

    provenance_edges: dict[tuple[str, int, str, str, str], EdgeProvenance] = {}
    for edge_record in provenance.edges:
        provenance_key = (
            edge_record.document_id,
            edge_record.doc_version,
            normalize_name(edge_record.source),
            str(edge_record.rel_type),
            normalize_name(edge_record.target),
        )
        if provenance_key in provenance_edges:
            issues.append(
                f"provenance.json: duplicate edge provenance for "
                f"{edge_record.document_id!r} v{edge_record.doc_version} "
                f"{edge_record.source!r} {edge_record.rel_type} {edge_record.target!r}"
            )
            continue
        provenance_edges[provenance_key] = edge_record
        document_key = (edge_record.document_id, edge_record.doc_version)
        document = index.documents.get(document_key)
        if document is None:
            issues.append(
                f"provenance.json: edge provenance references unknown document "
                f"{edge_record.document_id!r} v{edge_record.doc_version}"
            )
            continue
        authored_key: EdgeKey = (
            normalize_name(edge_record.source),
            str(edge_record.rel_type),
            normalize_name(edge_record.target),
        )
        authored = index.edges.get(document_key, {}).get(authored_key)
        context = (
            f"provenance.json: {edge_record.document_id} v{edge_record.doc_version} "
            f"{edge_record.source!r} {edge_record.rel_type} {edge_record.target!r}"
        )
        if authored is None:
            issues.append(f"{context}: provenance edge does not match an authored edge")
            continue
        if edge_record.source != authored.source or edge_record.target != authored.target:
            issues.append(
                f"{context}: source/target must use the exact canonical authored spelling"
            )
        _, uri_error = _canonical_source_uri(edge_record.source_uri)
        if uri_error is not None:
            issues.append(f"{context}: {uri_error}")
        elif edge_record.source_uri != document.source_uri:
            issues.append(f"{context}: source_uri does not match the corpus document source_uri")
        quote = _collapse_whitespace(edge_record.quote)
        text = _collapse_whitespace(document.text)
        if quote not in text:
            issues.append(f"{context}: quote is not present in committed corpus text")
            continue
        chunk_index = authored.evidence_chunk_index
        document_chunks = index.chunks.get(document_key, [])
        if not 0 <= chunk_index < len(document_chunks):
            issues.append(
                f"{context}: evidence_chunk_index {chunk_index} is outside the document chunks"
            )
            continue
        chunk = _collapse_whitespace(document_chunks[chunk_index])
        if quote not in chunk:
            issues.append(
                f"{context}: quote is not present in chunk {chunk_index}; "
                "set evidence_chunk_index to the chunk containing the quote"
            )

    for document_key, document_edges in index.edges.items():
        for edge_key in sorted(document_edges):
            full_key = (
                document_key[0],
                document_key[1],
                edge_key[0],
                edge_key[1],
                edge_key[2],
            )
            if full_key not in provenance_edges:
                authored = document_edges[edge_key]
                issues.append(
                    f"provenance.json: missing edge provenance for {document_key[0]!r} "
                    f"v{document_key[1]} {authored.source!r} {authored.rel_type} "
                    f"{authored.target!r}"
                )

    if issues:
        raise SuiteValidationError(issues)


def _check_canonical_entity(
    name: str,
    canonical_names: set[str],
    context: str,
    issues: list[str],
) -> None:
    if name not in canonical_names:
        issues.append(
            f"{context}: entity {name!r} must be an exact canonical name from entities.json"
        )


def _validate_golden(
    golden: GoldenDataset,
    corpus_path: Path,
    index: CorpusIndex,
    canonical_names: set[str],
    *,
    allow_scaffold: bool,
) -> None:
    issues: list[str] = []
    try:
        validate_references(golden, corpus_path)
    except ValueError as exc:
        issues.append(f"golden_dataset.json: {exc}")

    category_counts: Counter[str] = Counter()
    bridge_cases: list[GoldenCase] = []
    governance_cases: list[GoldenCase] = []

    for case in golden.cases:
        context = f"golden_dataset.json: {case.id}"
        category_counts[case.category] += 1

        for name in case.expected_entities:
            _check_canonical_entity(name, canonical_names, context, issues)

        for evidence in case.expected_evidence:
            if evidence.is_chunk:
                if evidence.document_id is None or evidence.chunk_index is None:
                    issues.append(f"{context}: incomplete chunk evidence reference")
                    continue
                version = (
                    evidence.doc_version
                    if evidence.doc_version is not None
                    else index.latest_version.get(evidence.document_id)
                )
                if version is None:
                    issues.append(f"{context}: unknown chunk document {evidence.document_id!r}")
                    continue
                document_key = (evidence.document_id, version)
                if document_key not in index.documents:
                    issues.append(
                        f"{context}: unknown chunk document version "
                        f"{evidence.document_id!r} v{version}"
                    )
                    continue
                if evidence.chunk_index >= len(index.chunks.get(document_key, [])):
                    issues.append(
                        f"{context}: chunk index {evidence.chunk_index} does not exist "
                        f"in {evidence.document_id!r} v{version}"
                    )
            else:
                if evidence.source is None or evidence.relation is None or evidence.target is None:
                    issues.append(f"{context}: incomplete edge evidence reference")
                    continue
                _check_canonical_entity(evidence.source, canonical_names, context, issues)
                _check_canonical_entity(evidence.target, canonical_names, context, issues)
                edge_key: EdgeKey = (
                    normalize_name(evidence.source),
                    str(evidence.relation),
                    normalize_name(evidence.target),
                )
                if edge_key not in index.global_edges:
                    issues.append(
                        f"{context}: edge evidence "
                        f"{evidence.source!r} {evidence.relation} {evidence.target!r} "
                        "does not exist in the corpus"
                    )

        for path in case.expected_paths:
            for name in path[::2]:
                _check_canonical_entity(name, canonical_names, context, issues)
            if case.category == "multi_hop" and len(path) not in {5, 7}:
                issues.append(
                    f"{context}: multi-hop expected paths must contain 2 or 3 edges "
                    "because graph traversal is capped at 3 hops"
                )
            for position in range(0, len(path) - 2, 2):
                edge_key = (
                    normalize_name(path[position]),
                    path[position + 1],
                    normalize_name(path[position + 2]),
                )
                if edge_key not in index.global_edges:
                    issues.append(
                        f"{context}: path edge {path[position]!r} {path[position + 1]} "
                        f"{path[position + 2]!r} does not exist in the corpus"
                    )

        if case.id.startswith("bridge-"):
            bridge_cases.append(case)
            if case.category != "multi_hop":
                issues.append(f"{context}: bridge cases must use category 'multi_hop'")
            if not case.required_facts:
                issues.append(f"{context}: bridge cases need required_facts")
            normalized_query = normalize_name(case.query)
            for fact in case.required_facts:
                normalized_fact = normalize_name(fact)
                if normalized_fact and normalized_fact in normalized_query:
                    issues.append(f"{context}: required fact {fact!r} must not appear in the query")

        if case.category == "governance":
            governance_cases.append(case)
            for field in GOVERNANCE_REQUIRED_FIELDS:
                if field not in case.model_fields_set:
                    issues.append(f"{context}: governance cases must set {field!r} explicitly")

    if not allow_scaffold:
        if len(golden.cases) < MIN_GOLDEN_CASES:
            issues.append(
                f"golden_dataset.json: expected at least {MIN_GOLDEN_CASES} cases, "
                f"found {len(golden.cases)}"
            )
        if len(bridge_cases) < MIN_BRIDGE_CASES:
            issues.append(
                f"golden_dataset.json: expected at least {MIN_BRIDGE_CASES} bridge cases, "
                f"found {len(bridge_cases)}"
            )
        expected_minima = {
            "single_hop": MIN_SINGLE_HOP,
            "ambiguous": MIN_AMBIGUOUS,
            "unanswerable": MIN_UNANSWERABLE,
            "governance": MIN_GOVERNANCE,
        }
        for category, minimum in expected_minima.items():
            if category_counts[category] < minimum:
                issues.append(
                    f"golden_dataset.json: expected at least {minimum} {category} cases, "
                    f"found {category_counts[category]}"
                )
        if not any(case.mutating for case in governance_cases):
            issues.append("golden_dataset.json: governance cases must include a mutating case")
        if not any(not case.mutating for case in governance_cases):
            issues.append("golden_dataset.json: governance cases must include a read-only case")

    if issues:
        raise SuiteValidationError(issues)


def _check_no_tracked_raw(suite_dir: Path) -> list[str]:
    try:
        relative = suite_dir.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return []
    try:
        result = subprocess.run(
            ["git", "-C", str(PROJECT_ROOT), "ls-files", "--", f"{relative}/raw"],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return []
    if result.returncode != 0:
        return []
    tracked = [line for line in result.stdout.splitlines() if line.strip()]
    if tracked:
        return [
            "raw/ pages must never be tracked; remove them from the git index: "
            + ", ".join(tracked)
        ]
    return []


def _check_no_secrets(suite_dir: Path) -> list[str]:
    issues: list[str] = []
    for path in sorted(suite_dir.rglob("*.json")):
        if "raw" in path.relative_to(suite_dir).parts:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            issues.append(f"{path.name}: could not read for secret scan: {exc}")
            continue
        for label, pattern in SECRET_PATTERNS:
            if pattern.search(text):
                issues.append(f"{path.name}: possible {label} detected")
    return issues


def validate_suite(
    suite_dir: Path,
    *,
    allow_scaffold: bool = False,
    check_raw: bool = False,
) -> None:
    paths = {
        "entities": suite_dir / "entities.json",
        "corpus": suite_dir / "corpus.json",
        "golden": suite_dir / "golden_dataset.json",
        "provenance": suite_dir / "provenance.json",
    }
    for name, path in paths.items():
        if not path.is_file():
            raise SuiteValidationError([f"missing {name} file: {path}"])
    registry = _load_model(paths["entities"], EntityRegistry)
    corpus = _load_model(paths["corpus"], CorpusFile)
    golden = _load_model(paths["golden"], GoldenDataset)
    provenance = _load_model(paths["provenance"], ProvenanceFile)

    canonical, canonical_names = _validate_registry(registry)
    index = _validate_corpus(corpus, canonical, allow_scaffold=allow_scaffold)
    _validate_provenance(
        provenance,
        index,
        suite_dir,
        check_raw=check_raw,
    )
    _validate_golden(
        golden,
        paths["corpus"],
        index,
        canonical_names,
        allow_scaffold=allow_scaffold,
    )

    issues = _check_no_tracked_raw(suite_dir) + _check_no_secrets(suite_dir)
    if issues:
        raise SuiteValidationError(issues)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite",
        choices=sorted(SUITE_ROOTS),
        default="vault",
        help="suite to validate",
    )
    parser.add_argument(
        "--allow-scaffold",
        action="store_true",
        help="allow empty document/golden scaffolds while authoring",
    )
    parser.add_argument(
        "--check-raw",
        action="store_true",
        help="verify gitignored raw/ files exist and match fetch_sha256",
    )
    args = parser.parse_args(argv)
    suite_dir = SUITE_ROOTS[args.suite]
    try:
        validate_suite(
            suite_dir,
            allow_scaffold=args.allow_scaffold,
            check_raw=args.check_raw,
        )
    except SuiteValidationError as exc:
        for issue in exc.issues:
            print(f"ERROR: {issue}")
        return 1
    print(f"validated {args.suite} suite at {suite_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
