"""Unit tests for the strict documentation-suite validator."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest
from scripts.validate_eval_suite import (
    SuiteValidationError,
    validate_suite,
    validate_supply_chain_suite,
)

SOURCE_URI = "https://developer.hashicorp.com/vault/docs/auth/kubernetes"
QUOTE = "Kubernetes ServiceAccount authenticates through the Kubernetes Auth Method."
TEXT = f"{QUOTE} It then receives a Vault Token."


def _registry() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "description": "test registry",
        "entities": [
            {
                "name": "Kubernetes ServiceAccount",
                "entity_type": "Component",
                "aliases": [],
            },
            {
                "name": "Kubernetes Auth Method",
                "entity_type": "Component",
                "aliases": [],
            },
            {"name": "Vault Token", "entity_type": "Record", "aliases": []},
        ],
    }


def _document() -> dict[str, Any]:
    return {
        "document_id": "vault-test",
        "doc_version": 1,
        "title": "Kubernetes auth test document",
        "source_uri": SOURCE_URI,
        "text": TEXT,
        "entities": [
            {
                "name": "Kubernetes ServiceAccount",
                "entity_type": "Component",
                "aliases": [],
                "properties": {},
            },
            {
                "name": "Kubernetes Auth Method",
                "entity_type": "Component",
                "aliases": [],
                "properties": {},
            },
            {
                "name": "Vault Token",
                "entity_type": "Record",
                "aliases": [],
                "properties": {},
            },
        ],
        "edges": [
            {
                "source": "Kubernetes ServiceAccount",
                "target": "Kubernetes Auth Method",
                "rel_type": "DEPENDS_ON",
                "source_type": "Component",
                "target_type": "Component",
                "evidence_chunk_index": 0,
                "weight": 1.0,
                "properties": {},
            }
        ],
    }


def _payloads() -> dict[str, dict[str, Any]]:
    return {
        "entities": _registry(),
        "corpus": {
            "schema_version": 1,
            "description": "test corpus",
            "documents": [_document()],
        },
        "golden": {"schema_version": 1, "description": "test golden", "cases": []},
        "provenance": {
            "schema_version": 1,
            "description": "test provenance",
            "documents": [
                {
                    "document_id": "vault-test",
                    "doc_version": 1,
                    "source_uri": SOURCE_URI,
                    "fetched_at": "2026-12-23T00:00:00+00:00",
                    "fetch_sha256": "0" * 64,
                    "raw_path": "raw/vault-test.md",
                }
            ],
            "edges": [
                {
                    "document_id": "vault-test",
                    "doc_version": 1,
                    "source": "Kubernetes ServiceAccount",
                    "rel_type": "DEPENDS_ON",
                    "target": "Kubernetes Auth Method",
                    "source_uri": SOURCE_URI,
                    "quote": QUOTE,
                }
            ],
        },
    }


def _write_suite(root: Path, payloads: dict[str, dict[str, Any]]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    filenames = {
        "entities": "entities.json",
        "corpus": "corpus.json",
        "golden": "golden_dataset.json",
        "provenance": "provenance.json",
    }
    for key, filename in filenames.items():
        (root / filename).write_text(json.dumps(payloads[key]), encoding="utf-8")


def test_valid_single_document_scaffold(tmp_path: Path) -> None:
    _write_suite(tmp_path, _payloads())

    validate_suite(tmp_path, allow_scaffold=True)


def test_quote_must_match_committed_text(tmp_path: Path) -> None:
    payloads = _payloads()
    payloads["provenance"]["edges"][0]["quote"] = "This sentence is not in the corpus."
    _write_suite(tmp_path, payloads)

    with pytest.raises(SuiteValidationError, match="quote is not present"):
        validate_suite(tmp_path, allow_scaffold=True)


def test_quote_must_match_declared_chunk(tmp_path: Path) -> None:
    payloads = _payloads()
    text = f"{QUOTE} {'filler words ' * 220}"
    payloads["corpus"]["documents"][0]["text"] = text
    payloads["corpus"]["documents"][0]["edges"][0]["evidence_chunk_index"] = 1
    _write_suite(tmp_path, payloads)

    with pytest.raises(SuiteValidationError, match="chunk 1"):
        validate_suite(tmp_path, allow_scaffold=True)


def test_missing_edge_provenance_fails(tmp_path: Path) -> None:
    payloads = _payloads()
    payloads["provenance"]["edges"] = []
    _write_suite(tmp_path, payloads)

    with pytest.raises(SuiteValidationError, match="missing edge provenance"):
        validate_suite(tmp_path, allow_scaffold=True)


def test_duplicate_canonical_source_uri_fails(tmp_path: Path) -> None:
    payloads = _payloads()
    second = copy.deepcopy(payloads["corpus"]["documents"][0])
    second["document_id"] = "vault-test-2"
    payloads["corpus"]["documents"].append(second)
    provenance = copy.deepcopy(payloads["provenance"]["documents"][0])
    provenance["document_id"] = "vault-test-2"
    payloads["provenance"]["documents"].append(provenance)
    _write_suite(tmp_path, payloads)

    with pytest.raises(SuiteValidationError, match="duplicate canonical source URI"):
        validate_suite(tmp_path, allow_scaffold=True)


def test_final_gate_rejects_incomplete_suite(tmp_path: Path) -> None:
    _write_suite(tmp_path, _payloads())

    with pytest.raises(SuiteValidationError, match="expected 30-40 documents"):
        validate_suite(tmp_path, allow_scaffold=False)


def test_committed_supply_chain_suite_validates() -> None:
    suite_dir = Path(__file__).resolve().parents[2] / "evals" / "suites" / "supply_chain"
    validate_supply_chain_suite(suite_dir)


def test_supply_chain_validator_rejects_quote_mismatch(tmp_path: Path) -> None:
    source = Path(__file__).resolve().parents[2] / "evals" / "suites" / "supply_chain"
    for name in ("entities.json", "corpus.json", "golden_dataset.json", "provenance.json"):
        (tmp_path / name).write_text((source / name).read_text(encoding="utf-8"), encoding="utf-8")
    provenance_path = tmp_path / "provenance.json"
    payload = json.loads(provenance_path.read_text(encoding="utf-8"))
    payload["edges"][0]["quote"] = "This quote is not present in the supply-chain corpus."
    provenance_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(SuiteValidationError, match="quote is not present"):
        validate_supply_chain_suite(tmp_path)
