"""Explicit version-token identity helpers.

Package managers commonly pin dependencies as ``name@version`` (for example
``npm:axios@1.19.0``). Embedding similarity treats sibling versions as nearly
identical, so ingestion, query linking and routing use the explicit version
token as a hard identity boundary instead of relaxing similarity thresholds.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from src.ingestion.normalization import normalize_name

_VERSION_PART = r"[A-Za-z0-9](?:[A-Za-z0-9._+-]*[A-Za-z0-9])?"
_VERSIONED_NAME = re.compile(rf"^(?P<base>.+?)@(?P<version>{_VERSION_PART})$")
_QUERY_VERSIONED_TOKEN = re.compile(
    rf"(?<![A-Za-z0-9_./@-])"
    rf"(?P<name>@?[A-Za-z0-9][A-Za-z0-9._:/-]*@{_VERSION_PART})"
)
_STRUCTURED_ID = re.compile(
    r"\b(?:CVE-\d{4}-\d{4,}|GHSA-[0-9a-z]{4}-[0-9a-z]{4}-[0-9a-z]{4}|"
    r"(?:PYSEC|RUSTSEC|OSV)-\d{4}-\d+)\b",
    re.IGNORECASE,
)


def parse_version_identity(name: str) -> tuple[str, str] | None:
    """Return ``(normalized_base, version)`` for an explicit ``base@version`` name."""
    match = _VERSIONED_NAME.match(name.strip())
    if match is None:
        return None
    base = normalize_name(match.group("base"))
    version = match.group("version").strip().casefold()
    if not base or not any(character.isdigit() for character in version):
        return None
    return base, version


def query_version_identities(query: str) -> set[tuple[str, str]]:
    """Extract explicit ``package@version`` identities mentioned in a query."""
    identities: set[tuple[str, str]] = set()
    for match in _QUERY_VERSIONED_TOKEN.finditer(query):
        identity = parse_version_identity(match.group("name"))
        if identity is not None:
            identities.add(identity)
    return identities


def version_identities_conflict(candidate: str, existing: str) -> bool:
    """True when two names disagree on any explicit ``@version`` identity."""
    candidate_identity = parse_version_identity(candidate)
    existing_identity = parse_version_identity(existing)
    if candidate_identity is None and existing_identity is None:
        return False
    return candidate_identity != existing_identity


def structured_identities(name: str) -> frozenset[str]:
    """Return CVE/GHSA/OSV identifiers embedded in an entity name."""
    return frozenset(match.upper() for match in _STRUCTURED_ID.findall(name))


def structured_identities_conflict(candidate: str, existing: str) -> bool:
    """True when two names carry different structured vulnerability identifiers."""
    candidate_ids = structured_identities(candidate)
    existing_ids = structured_identities(existing)
    if not candidate_ids and not existing_ids:
        return False
    return candidate_ids != existing_ids


def hard_identity_conflict(candidate: str, existing: str) -> bool:
    """True when explicit package versions or vulnerability IDs disagree."""
    return version_identities_conflict(candidate, existing) or structured_identities_conflict(
        candidate, existing
    )


def version_identity_allowed(
    query_identities: set[tuple[str, str]], candidate_name: str
) -> bool:
    """Reject versioned candidates whose version is not explicitly requested."""
    if not query_identities:
        return True
    candidate_identity = parse_version_identity(candidate_name)
    return candidate_identity is None or candidate_identity in query_identities


def unresolved_query_version_identities(
    query: str, resolved_names: Iterable[str]
) -> list[tuple[str, str]]:
    """Return explicit query versions that no linked canonical entity covers."""
    requested = query_version_identities(query)
    if not requested:
        return []
    resolved = {
        identity
        for name in resolved_names
        if (identity := parse_version_identity(name)) is not None
    }
    return sorted(requested - resolved)
