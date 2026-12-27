"""Unit tests for explicit package-version identity guards."""

from __future__ import annotations

from src.ingestion.identity import (
    hard_identity_conflict,
    parse_version_identity,
    query_version_identities,
    structured_identities_conflict,
    unresolved_query_version_identities,
    version_identities_conflict,
    version_identity_allowed,
)


def test_parse_version_identity_normalizes_base_and_version() -> None:
    assert parse_version_identity("npm:Axios@1.19.0") == ("npm axios", "1.19.0")
    assert parse_version_identity("@scope/pkg@2.0.0") == ("scope pkg", "2.0.0")
    assert parse_version_identity("Maven:org.example:lib@4.3.22.RELEASE") == (
        "maven org example lib",
        "4.3.22.release",
    )


def test_parse_version_identity_requires_version_digit_and_rejects_punctuation() -> None:
    assert parse_version_identity("plain-package") is None
    assert parse_version_identity("service@latest") is None
    assert parse_version_identity("npm:next@16.3.1.") is None


def test_query_version_identities_extracts_explicit_tokens_only() -> None:
    query = (
        "Compare npm:next@16.3.1 with @scope/pkg@2.0.0, "
        "not plain mentions or email@example.com."
    )

    assert query_version_identities(query) == {
        ("npm next", "16.3.1"),
        ("scope pkg", "2.0.0"),
    }


def test_version_identities_conflict_blocks_siblings_and_one_sided_versions() -> None:
    assert version_identities_conflict("npm:axios@1.18.0", "npm:axios@1.19.0")
    assert version_identities_conflict("npm:axios@1.18.0", "npm:axios")
    assert version_identities_conflict("npm:axios", "npm:axios@1.19.0")
    assert not version_identities_conflict("npm:axios@1.18.0", "npm:Axios@1.18.0")
    assert not version_identities_conflict("Acme Corp", "ACME")


def test_structured_vulnerability_identifiers_do_not_merge() -> None:
    assert structured_identities_conflict("CVE-2022-22965", "CVE-2022-22970")
    assert structured_identities_conflict("GHSA-36p3-wjmg-h94x", "GHSA-hh26-6xwr-ggv7")
    assert structured_identities_conflict("CVE-2022-22965", "Spring Framework")
    assert not structured_identities_conflict("CVE-2022-22965", "cve-2022-22965")
    assert not structured_identities_conflict("Acme Corp", "ACME")
    assert hard_identity_conflict("CVE-2022-22965", "CVE-2022-22970")
    assert not hard_identity_conflict("CVE-2022-22965", "CVE-2022-22965")


def test_version_identity_allowed_requires_exact_query_version() -> None:
    requested = {("npm next", "16.3.1")}

    assert version_identity_allowed(requested, "npm:next@16.3.1")
    assert not version_identity_allowed(requested, "npm:next@16.3.0")
    assert version_identity_allowed(requested, "Unversioned Service")
    assert version_identity_allowed(set(), "npm:next@16.3.0")


def test_unresolved_query_version_identities_reports_missing_versions() -> None:
    query = "Does npm:next@16.3.0 share a path with npm:next@16.3.1?"

    assert unresolved_query_version_identities(query, ["npm:next@16.3.1"]) == [
        ("npm next", "16.3.0")
    ]
    assert unresolved_query_version_identities(
        query, ["npm:next@16.3.1", "npm:next@16.3.0"]
    ) == []
    assert unresolved_query_version_identities("unversioned question", []) == []
