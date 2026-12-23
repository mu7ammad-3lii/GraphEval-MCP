"""Corpus and golden-set loading plus static reference validation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from uuid import UUID

from src.ingestion.normalization import normalize_name
from src.ingestion.schemas import IngestionDocument

from evals.config import EVAL_TENANT, suite_paths
from evals.models import CorpusDocument, CorpusFile, GoldenDataset


def load_corpus(
    path: Path | None = None, *, tenant_id: UUID = EVAL_TENANT
) -> list[IngestionDocument]:
    corpus_path = path if path is not None else suite_paths().corpus_path
    payload = CorpusFile.model_validate_json(corpus_path.read_text(encoding="utf-8"))
    return [
        IngestionDocument(tenant_id=tenant_id, **document.model_dump())
        for document in payload.documents
    ]


def load_golden(path: Path | None = None) -> GoldenDataset:
    golden_path = path if path is not None else suite_paths().golden_path
    return GoldenDataset.model_validate_json(golden_path.read_text(encoding="utf-8"))


def corpus_documents(path: Path | None = None) -> list[CorpusDocument]:
    corpus_path = path if path is not None else suite_paths().corpus_path
    return CorpusFile.model_validate_json(corpus_path.read_text(encoding="utf-8")).documents


def corpus_hash(path: Path | None = None) -> str:
    corpus_path = path if path is not None else suite_paths().corpus_path
    payload = CorpusFile.model_validate_json(corpus_path.read_text(encoding="utf-8"))
    canonical = json.dumps(
        [document.model_dump(mode="json") for document in payload.documents],
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def validate_references(golden: GoldenDataset, corpus_path: Path | None = None) -> None:
    """Fail early if golden references do not exist in the authored corpus."""
    documents = corpus_documents(corpus_path)
    document_ids = {document.document_id for document in documents}
    entity_names: set[str] = set()
    for document in documents:
        for entity in document.entities:
            entity_names.add(normalize_name(entity.name))
            entity_names.update(normalize_name(alias) for alias in entity.aliases)

    seen_ids: set[str] = set()
    for case in golden.cases:
        if case.id in seen_ids:
            raise ValueError(f"duplicate golden case id: {case.id!r}")
        seen_ids.add(case.id)

        for name in case.expected_entities:
            if normalize_name(name) not in entity_names:
                raise ValueError(f"{case.id}: unknown entity {name!r}")

        for evidence in case.expected_evidence:
            if evidence.is_chunk:
                assert evidence.document_id is not None
                if evidence.document_id not in document_ids:
                    raise ValueError(f"{case.id}: unknown chunk document {evidence.document_id!r}")
            else:
                assert evidence.source is not None
                assert evidence.target is not None
                if normalize_name(evidence.source) not in entity_names:
                    raise ValueError(f"{case.id}: unknown edge source {evidence.source!r}")
                if normalize_name(evidence.target) not in entity_names:
                    raise ValueError(f"{case.id}: unknown edge target {evidence.target!r}")

        for path in case.expected_paths:
            for index, value in enumerate(path):
                if index % 2 == 0 and normalize_name(value) not in entity_names:
                    raise ValueError(f"{case.id}: unknown path entity {value!r}")
