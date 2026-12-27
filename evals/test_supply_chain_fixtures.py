"""Network-free validation for the committed supply-chain suite fixtures."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from typing import Any

from src.ingestion.chunking import chunk_text
from src.ingestion.identity import structured_identities

from evals.config import suite_paths
from evals.corpus import load_golden, validate_references
from evals.models import CorpusFile

_CHUNK_SIZE = 120
_CHUNK_OVERLAP = 16
_SUPPLY = suite_paths("supply_chain")


def _load() -> tuple[CorpusFile, dict[str, Any], dict[str, Any], dict[str, Any]]:
    corpus = CorpusFile.model_validate_json(_SUPPLY.corpus_path.read_text(encoding="utf-8"))
    golden = load_golden(_SUPPLY.golden_path).model_dump(mode="json")
    entities = json.loads((_SUPPLY.root / "entities.json").read_text(encoding="utf-8"))
    provenance = json.loads((_SUPPLY.root / "provenance.json").read_text(encoding="utf-8"))
    return corpus, golden, entities, provenance


def test_supply_chain_golden_references_and_categories() -> None:
    dataset = load_golden(_SUPPLY.golden_path)
    validate_references(dataset, _SUPPLY.corpus_path)

    assert len(dataset.cases) == 26
    counts = Counter(case.category for case in dataset.cases)
    assert counts == {
        "single_hop": 11,
        "multi_hop": 6,
        "ambiguous": 2,
        "unanswerable": 5,
        "governance": 2,
    }
    assert all(case.expected_paths for case in dataset.cases if case.category == "multi_hop")
    assert all(not case.answerable for case in dataset.cases if case.category == "unanswerable")
    assert all(
        case.forbidden_facts
        for case in dataset.cases
        if case.id.startswith("kev-") and case.id != "kev-added-panos"
    )


def test_entity_registry_is_version_pinned_and_consistent() -> None:
    corpus, _golden, registry, _provenance = _load()
    entries = registry["entities"]
    by_name = {entry["name"]: entry for entry in entries}
    assert len(by_name) == len(entries)

    corpus_names: dict[str, str] = {}
    for document in corpus.documents:
        for entity in document.entities:
            previous = corpus_names.setdefault(entity.name, entity.entity_type)
            assert previous == entity.entity_type
            assert entity.name in by_name
            assert by_name[entity.name]["entity_type"] == entity.entity_type

    versioned = [name for name in corpus_names if "@" in name]
    assert len(versioned) >= 45
    assert {
        "npm:next@16.3.1",
        "npm:sharp@0.35.3",
        "npm:semver@7.8.5",
        "Maven:org.springframework:spring-beans@4.3.22.RELEASE",
        "Maven:org.springframework:spring-beans@6.1.21",
    } <= set(versioned)
    assert {"CVE-2022-22965", "CVE-2026-150441", "CISA KEV Catalog"} <= set(corpus_names)
    assert all(
        structured_identities(entry["name"])
        for entry in entries
        if entry["entity_type"] == "Record"
    )


def test_provenance_documents_match_committed_text_hashes() -> None:
    corpus, _golden, _registry, provenance = _load()
    sources = provenance["sources"]
    assert set(sources) == {"dependency_graph", "kev_2022", "kev_2026", "osv"}
    for key in ("dependency_graph", "kev_2022", "kev_2026"):
        digest = sources[key]["archive_sha256"]
        assert len(digest) == 64
        int(digest, 16)
    assert sources["dependency_graph"]["generated_at_utc"]
    assert len(sources["osv"]["selected_records"]) == 9

    documents = {(doc.document_id, doc.doc_version): doc for doc in corpus.documents}
    provenance_docs = {
        (record["document_id"], record["doc_version"]): record
        for record in provenance["documents"]
    }
    assert set(provenance_docs) == set(documents)
    for doc_key, document in documents.items():
        record = provenance_docs[doc_key]
        assert record["source_uri"] == document.source_uri
        assert record["text_sha256"] == hashlib.sha256(document.text.encode("utf-8")).hexdigest()
        if document.document_id.startswith("osv-"):
            assert record["raw_cache"] == "raw/osv/all_hit_details.json"
            assert len(record["record_sha256"]) == 64
        else:
            assert record["raw_archive"].startswith("raw/")
        assert record["chunk_count"] == len(
            chunk_text(
                document.text,
                size_tokens=_CHUNK_SIZE,
                overlap_tokens=_CHUNK_OVERLAP,
            )
        )


def test_provenance_edges_cover_authored_edges_and_quotes() -> None:
    corpus, _golden, _registry, provenance = _load()
    documents = {(doc.document_id, doc.doc_version): doc for doc in corpus.documents}
    authored: set[tuple[str, int, str, str, str]] = set()
    for document in corpus.documents:
        for edge in document.edges:
            authored.add(
                (
                    document.document_id,
                    document.doc_version,
                    edge.source,
                    str(edge.rel_type),
                    edge.target,
                )
            )
    records = provenance["edges"]
    seen: set[tuple[str, int, str, str, str]] = set()
    for record in records:
        key = (
            record["document_id"],
            record["doc_version"],
            record["source"],
            record["relation"],
            record["target"],
        )
        assert key not in seen
        seen.add(key)
        document = documents[(record["document_id"], record["doc_version"])]
        chunks = chunk_text(
            document.text,
            size_tokens=_CHUNK_SIZE,
            overlap_tokens=_CHUNK_OVERLAP,
        )
        quote = " ".join(record["quote"].split())
        assert quote in " ".join(document.text.split())
        assert quote in " ".join(chunks[record["chunk_index"]].split())
        assert record["source_record"]
    assert seen == authored


def test_kev_snapshot_fixture_models_supersession_and_removal() -> None:
    corpus, golden, _registry, _provenance = _load()
    documents = {(doc.document_id, doc.doc_version): doc for doc in corpus.documents}
    v1 = documents[("kev-catalog-snapshots", 1)].text
    v2 = documents[("kev-catalog-snapshots", 2)].text

    assert "2022-07-04" in v1
    assert "2026-10-12" in v2
    assert "CVE-2022-31460" in v1
    assert "due date 2022-06-22" in v1
    assert "CVE-2022-31460 was removed" in v2
    assert "2022-06-22" not in v2
    assert "due date 2022-05-03" in v2
    assert "due date 2021-04-16" not in v2

    cases = {case["id"]: case for case in golden["cases"]}
    removed = cases["kev-removed-cve-31460"]
    assert removed["forbidden_facts"] == ["2022-06-22"]
    assert removed["required_facts"] == ["removed", "no current due date"]
    assert all(
        evidence.get("doc_version") in {None, 2}
        for case in golden["cases"]
        if case["id"].startswith("kev-")
        for evidence in case["expected_evidence"]
    )


def test_version_trap_queries_reference_only_absent_versions() -> None:
    corpus, golden, _registry, _provenance = _load()
    corpus_names = {
        entity.name for document in corpus.documents for entity in document.entities
    }
    traps = [case for case in golden["cases"] if case["id"].startswith("version-trap-")]
    assert len(traps) == 4
    for case in traps:
        assert case["answerable"] is False
        for expected_name in ("npm:next@16.3.0", "PyPI:transformers@5.14.0"):
            if expected_name in case["query"]:
                assert expected_name not in corpus_names
        for absent in (
            "Maven:org.springframework:spring-beans@6.1.20",
            "npm:sharp@0.35.2",
        ):
            assert absent not in corpus_names


def test_supply_chain_fixture_contains_no_kaggle_token_or_secrets() -> None:
    for path in (
        _SUPPLY.corpus_path,
        _SUPPLY.golden_path,
        _SUPPLY.root / "entities.json",
        _SUPPLY.root / "provenance.json",
    ):
        text = path.read_text(encoding="utf-8")
        assert "KAGGLE_API_TOKEN" not in text
        assert "sk-or-v1-" not in text
        assert "KAGGLE_KEY" not in text
