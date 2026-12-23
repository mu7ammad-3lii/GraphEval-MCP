"""Unit tests for deterministic claim grounding checks."""

from __future__ import annotations

from src.agent.grounding import grounding_gaps, is_grounded


def test_supported_claim_passes_grounding() -> None:
    evidence = ["Alpha Service is governed by the Data Policy. The policy expires after 24 hours."]

    assert is_grounded("Alpha Service is governed by the Data Policy.", evidence)
    assert is_grounded("The policy expires after 24h.", evidence)
    assert grounding_gaps("Alpha Service is governed by the Data Policy.", evidence) == []


def test_numbers_durations_and_versions_must_appear_in_evidence() -> None:
    evidence = ["Vault version 1.2.3 issues leases for 24 hours with a 5m grace period."]

    assert is_grounded("Vault version 1.2.3 issues leases for 24h.", evidence)
    assert "number:72" in grounding_gaps("Leases last 72 hours.", evidence)
    assert "version:1.2.4" in grounding_gaps("Vault version 1.2.4 issues leases.", evidence)
    assert "number:90m" in grounding_gaps("There is a 90m grace period.", evidence)


def test_identifiers_quotes_and_named_entities_must_appear_in_evidence() -> None:
    evidence = ["Set `path=secret/data/payroll` for the Payroll Database policy."]

    assert is_grounded("Use `path=secret/data/payroll` for Payroll Database.", evidence)
    assert "quote:path=secret/data/ledger" in grounding_gaps(
        "Use `path=secret/data/ledger`.", evidence
    )
    assert "name:omega" in grounding_gaps("Omega governs the Payroll Database.", evidence)
    assert "identifier:lease_duration" in grounding_gaps("Set lease_duration before use.", evidence)


def test_empty_or_lexically_unrelated_claims_are_rejected() -> None:
    evidence = ["Alpha Service is governed by the Data Policy."]

    assert grounding_gaps("   ", evidence) == ["empty claim"]
    assert grounding_gaps("Anything at all.", []) == ["no cited evidence"]
    assert not is_grounded("Completely unrelated claim about bicycles.", evidence)


def test_short_supported_claim_with_minimal_title_overlap_passes() -> None:
    evidence = ["Vault Agent Process automatically renews cached tokens and leases."]

    assert is_grounded("Vault Agent renews cached tokens and leases.", evidence)


def test_named_entity_from_query_is_allowed_but_numbers_are_not() -> None:
    evidence = ["A ServiceAccount token authenticates workloads against Vault."]
    query = "How does a Pod get a Vault Token?"

    assert is_grounded("A Pod uses a ServiceAccount token.", evidence, query)
    assert not is_grounded("A Pod uses 42 ServiceAccount tokens.", evidence, query)
    assert not is_grounded("An Omega Pod uses a ServiceAccount token.", evidence, query)
