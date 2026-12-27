"""Build compact, provenance-backed fixtures for the supply-chain suite.

The builder reads local raw archives under ``evals/suites/supply_chain/raw/``
(which is gitignored) and cached OSV advisory responses. If a raw input is
missing it can download the Kaggle archive using ``KAGGLE_API_TOKEN`` from
``.env`` and query OSV, but the token is never logged or written into fixtures.

Outputs:
* ``corpus.json`` — version-pinned dependency graphs, OSV advisories, and
  versioned CISA KEV catalog snapshots (doc_version 1 = 2022, 2 = 2026).
* ``golden_dataset.json`` — exact-version, bridge, refusal and governance cases.
* ``entities.json`` — canonical entity registry.
* ``provenance.json`` — source hashes, row selectors, document hashes, edge quotes.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import urllib.request
import zipfile
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from evals.config import PROJECT_ROOT, suite_paths
from evals.models import (
    CorpusDocument,
    CorpusFile,
    EvidenceRef,
    GoldenCase,
    GoldenDataset,
)
from src.ingestion.chunking import chunk_text, count_tokens
from src.ingestion.models import NodeLabel, RelationType
from src.ingestion.schemas import ExtractedEdge, ExtractedEntity

CHUNK_SIZE_TOKENS = 120
CHUNK_OVERLAP_TOKENS = 16

SUITE = suite_paths("supply_chain")
RAW = SUITE.root / "raw"
GRAPH_ZIP = RAW / "graph.zip"
KEV_2022_ZIP = RAW / "kev2022.zip"
KEV_2026_ZIP = RAW / "kev2026.zip"
OSV_CACHE = RAW / "osv" / "all_hit_details.json"

GRAPH_DATASET = "darkmatternet/open-source-supply-chain-risk-graph"
GRAPH_DOWNLOAD = f"https://www.kaggle.com/api/v1/datasets/download/{GRAPH_DATASET}"
GRAPH_URI = f"https://www.kaggle.com/datasets/{GRAPH_DATASET}"
KEV_2022_DATASET = "thedevastator/cisa-known-vulnerabilities-and-exploits-catalogu"
KEV_2022_DOWNLOAD = f"https://www.kaggle.com/api/v1/datasets/download/{KEV_2022_DATASET}"
KEV_2022_URI = f"https://www.kaggle.com/datasets/{KEV_2022_DATASET}"
KEV_2026_DATASET = "kaitoland/cisa-known-exploited-vulnerabilities-kev"
KEV_2026_DOWNLOAD = f"https://www.kaggle.com/api/v1/datasets/download/{KEV_2026_DATASET}"
KEV_2026_URI = f"https://www.kaggle.com/datasets/{KEV_2026_DATASET}"
OSV_URI = "https://api.osv.dev/v1/vulns/"
OSV_PAGE = "https://osv.dev/vulnerability/"

# Canonical versioned package entities (ecosystem prefix matches OSV ecosystem).
CF_SERVER = "Maven:org.cloudfoundry.identity:cloudfoundry-identity-server@4.30.0"
CF_MODEL = "Maven:org.cloudfoundry.identity:cloudfoundry-identity-model@4.30.0"
SPRING_BEANS_4 = "Maven:org.springframework:spring-beans@4.3.22.RELEASE"
SPRING_WEBMVC_4 = "Maven:org.springframework:spring-webmvc@4.3.22.RELEASE"
COMMONS_IO_2 = "Maven:commons-io:commons-io@2.6"
GEODE_CORE_2 = "Maven:org.apache.geode:geode-core@2.0.2"
SPRING_AOP_6 = "Maven:org.springframework:spring-aop@6.1.21"
SPRING_BEANS_6 = "Maven:org.springframework:spring-beans@6.1.21"
NEXT_16 = "npm:next@16.3.1"
SHARP_035 = "npm:sharp@0.35.3"
SEMVER_78 = "npm:semver@7.8.5"
TRANSFORMERS_5 = "PyPI:transformers@5.15.0"
MLFLOW_3 = "PyPI:mlflow@3.15.1"
MLFLOW_SKINNY_3 = "PyPI:mlflow-skinny@3.15.1"

CVE_22965 = "CVE-2022-22965"
CVE_22970 = "CVE-2022-22970"
CVE_29425 = "CVE-2021-29425"
CVE_114112 = "CVE-2026-114112"
CVE_114111 = "CVE-2026-114111"
CVE_137201 = "CVE-2026-137201"
CVE_145808 = "CVE-2026-145808"
CVE_150441 = "CVE-2026-150441"
CVE_116692 = "CVE-2026-116692"
CVE_26855 = "CVE-2021-26855"
CVE_44228 = "CVE-2021-44228"
CVE_31460 = "CVE-2022-31460"
CVE_24813 = "CVE-2025-24813"
CVE_3400 = "CVE-2024-3400"
CVE_34362 = "CVE-2023-34362"
KEV_POLICY = "CISA KEV Catalog"

# canonical -> (graph ecosystem, graph package name, version, OSV ecosystem, OSV package name)
PKG_META: dict[str, tuple[str, str, str, str, str]] = {
    CF_SERVER: (
        "MAVEN",
        "org.cloudfoundry.identity:cloudfoundry-identity-server",
        "4.30.0",
        "Maven",
        "org.cloudfoundry.identity:cloudfoundry-identity-server",
    ),
    CF_MODEL: (
        "MAVEN",
        "org.cloudfoundry.identity:cloudfoundry-identity-model",
        "4.30.0",
        "Maven",
        "org.cloudfoundry.identity:cloudfoundry-identity-model",
    ),
    SPRING_BEANS_4: (
        "MAVEN",
        "org.springframework:spring-beans",
        "4.3.22.RELEASE",
        "Maven",
        "org.springframework:spring-beans",
    ),
    SPRING_WEBMVC_4: (
        "MAVEN",
        "org.springframework:spring-webmvc",
        "4.3.22.RELEASE",
        "Maven",
        "org.springframework:spring-webmvc",
    ),
    COMMONS_IO_2: (
        "MAVEN",
        "commons-io:commons-io",
        "2.6",
        "Maven",
        "commons-io:commons-io",
    ),
    GEODE_CORE_2: (
        "MAVEN",
        "org.apache.geode:geode-core",
        "2.0.2",
        "Maven",
        "org.apache.geode:geode-core",
    ),
    SPRING_AOP_6: (
        "MAVEN",
        "org.springframework:spring-aop",
        "6.1.21",
        "Maven",
        "org.springframework:spring-aop",
    ),
    SPRING_BEANS_6: (
        "MAVEN",
        "org.springframework:spring-beans",
        "6.1.21",
        "Maven",
        "org.springframework:spring-beans",
    ),
    NEXT_16: ("NPM", "next", "16.3.1", "npm", "next"),
    SHARP_035: ("NPM", "sharp", "0.35.3", "npm", "sharp"),
    SEMVER_78: ("NPM", "semver", "7.8.5", "npm", "semver"),
    TRANSFORMERS_5: ("PYPI", "transformers", "5.15.0", "PyPI", "transformers"),
    MLFLOW_3: ("PYPI", "mlflow", "3.15.1", "PyPI", "mlflow"),
    MLFLOW_SKINNY_3: ("PYPI", "mlflow-skinny", "3.15.1", "PyPI", "mlflow-skinny"),
}

CVE_META: dict[str, dict[str, str]] = {
    CVE_22965: {"ghsa": "GHSA-36p3-wjmg-h94x"},
    CVE_22970: {"ghsa": "GHSA-hh26-6xwr-ggv7"},
    CVE_29425: {"ghsa": "GHSA-gwrp-pvrq-jmwv"},
    CVE_114112: {"ghsa": "GHSA-rgj7-g3m4-5g8c"},
    CVE_114111: {"ghsa": "GHSA-wq5f-xc86-pv6w"},
    CVE_137201: {"ghsa": "GHSA-rfgr-cjwv-66j6"},
    CVE_145808: {"ghsa": "GHSA-p9cj-vqc4-6qf6"},
    CVE_150441: {"ghsa": "GHSA-28fh-3wp4-rx6v"},
    CVE_116692: {"ghsa": "GHSA-26p8-2jq9-3vq9"},
}

ENTITY_DEFS: dict[str, dict[str, Any]] = {}
for _canonical in PKG_META:
    ENTITY_DEFS[_canonical] = {"entity_type": "Component", "aliases": []}
for _cve, _meta in CVE_META.items():
    ENTITY_DEFS[_cve] = {"entity_type": "Record", "aliases": [_meta["ghsa"]]}
ENTITY_DEFS[KEV_POLICY] = {
    "entity_type": "Policy",
    "aliases": ["CISA KEV", "Known Exploited Vulnerabilities Catalog"],
}
for _cve in (CVE_26855, CVE_44228, CVE_31460, CVE_24813, CVE_3400, CVE_34362):
    ENTITY_DEFS[_cve] = {"entity_type": "Record", "aliases": []}


@dataclass(frozen=True, slots=True)
class EdgeSpec:
    document_id: str
    doc_version: int
    source: str
    relation: RelationType
    target: str
    quote: str
    chunk_index: int
    source_uri: str
    source_record: dict[str, Any]


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _collapse(value: str) -> str:
    return " ".join(value.split())


def _load_env_value(key: str) -> str:
    path = PROJECT_ROOT / ".env"
    if not path.is_file():
        return ""
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        name, raw = stripped.split("=", 1)
        if name.strip() != key:
            continue
        value = raw.strip()
        if value[:1] in {'"', "'"} and value[-1:] == value[:1]:
            value = value[1:-1]
        return value
    return ""


def _download(url: str, target: Path, *, token_key: str | None = None) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    headers = {"Accept": "*/*"}
    if token_key is not None:
        token = os.environ.get(token_key) or _load_env_value(token_key)
        if not token:
            raise RuntimeError(f"{token_key} is required to download {url}")
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(request, timeout=180) as response:
        payload = response.read()
    target.write_bytes(payload)


def _ensure_raw() -> None:
    if not GRAPH_ZIP.is_file():
        _download(GRAPH_DOWNLOAD, GRAPH_ZIP, token_key="KAGGLE_API_TOKEN")
    if not KEV_2022_ZIP.is_file():
        _download(KEV_2022_DOWNLOAD, KEV_2022_ZIP, token_key="KAGGLE_API_TOKEN")
    if not KEV_2026_ZIP.is_file():
        _download(KEV_2026_DOWNLOAD, KEV_2026_ZIP, token_key="KAGGLE_API_TOKEN")


def _zip_rows(archive: Path, member: str) -> list[dict[str, str]]:
    with zipfile.ZipFile(archive) as handle, handle.open(member) as raw:
        stream = io.TextIOWrapper(raw, encoding="utf-8-sig", newline="")
        return [dict(row) for row in csv.DictReader(stream)]


def _zip_member_bytes(archive: Path, member: str) -> bytes:
    with zipfile.ZipFile(archive) as handle:
        return handle.read(member)


def _chunks(text: str) -> list[str]:
    return chunk_text(
        text,
        size_tokens=CHUNK_SIZE_TOKENS,
        overlap_tokens=CHUNK_OVERLAP_TOKENS,
    )


def _find_chunk(text: str, phrase: str) -> int:
    collapsed_phrase = _collapse(phrase)
    matches = [
        index
        for index, chunk in enumerate(_chunks(text))
        if collapsed_phrase in _collapse(chunk)
    ]
    if not matches:
        raise ValueError(f"provenance phrase was split across chunks: {phrase!r}")
    return matches[0]


_PACK_FILLER = ("source", "record", "context", "metadata", "graph", "entry", "note")


def _pack_blocks(blocks: Sequence[str]) -> str:
    """Join short blocks so each evidence line stays inside a single chunk.

    Chunk windows are 120 tokens and advance by 104 tokens, so a block that
    starts before offset 16 also appears partially at the tail of the previous
    chunk. Keep short blocks in the non-overlap region ``[18, 120 - length]``
    (or at a chunk boundary when the block itself exceeds 104 tokens) with
    neutral filler words so a quote lookup resolves to the chunk that holds the
    complete evidence line rather than an overlap fragment.
    """
    text = ""
    filler_cursor = 0
    for block in blocks:
        length = count_tokens(block)
        if length > 118:
            raise ValueError(f"document block too long ({length} tokens): {block[:80]!r}")
        if not text:
            filler_needed = length > 104 and length > 0
            if filler_needed:
                raise ValueError("first document block must fit inside one chunk without overlap")
            text = block
            continue
        base = f"{text}\n"
        filler_tokens: list[str] = []
        start = count_tokens(base)
        offset = start % 104
        while True:
            if length <= 104:
                aligned = offset >= 16 and offset + length <= 120
            else:
                aligned = offset == 0 and offset + length <= 120
            if aligned:
                break
            filler_tokens.append(_PACK_FILLER[filler_cursor % len(_PACK_FILLER)])
            filler_cursor += 1
            filler = " ".join(filler_tokens)
            start = count_tokens(f"{base}{filler}\n")
            offset = start % 104
            if len(filler_tokens) > 110:
                raise RuntimeError(
                    f"could not align document block inside a chunk "
                    f"(length={length}, offset={offset}, block={block[:100]!r})"
                )
        filler = (" ".join(filler_tokens) + "\n") if filler_tokens else ""
        text = f"{base}{filler}{block}"
    chunks = _chunks(text)
    for block in blocks:
        collapsed = _collapse(block)
        if not any(collapsed in _collapse(chunk) for chunk in chunks):
            raise ValueError(f"block split across chunks after packing: {block[:80]!r}")
    return text


def _package_entity(name: str) -> ExtractedEntity:
    definition = ENTITY_DEFS[name]
    return ExtractedEntity(
        name=name,
        entity_type=definition["entity_type"],
        aliases=list(definition["aliases"]),
    )


def _record_entity(name: str) -> ExtractedEntity:
    definition = ENTITY_DEFS[name]
    return ExtractedEntity(
        name=name,
        entity_type=definition["entity_type"],
        aliases=list(definition["aliases"]),
    )


def _edge(
    *,
    document_id: str,
    doc_version: int,
    source: str,
    relation: RelationType,
    target: str,
    quote: str,
    chunk_index: int,
    source_uri: str,
    source_record: dict[str, Any],
    source_type: NodeLabel,
    target_type: NodeLabel,
) -> tuple[ExtractedEdge, EdgeSpec]:
    extracted = ExtractedEdge(
        source=source,
        target=target,
        rel_type=relation,
        source_type=source_type,
        target_type=target_type,
        evidence_chunk_index=chunk_index,
    )
    spec = EdgeSpec(
        document_id=document_id,
        doc_version=doc_version,
        source=source,
        relation=relation,
        target=target,
        quote=quote,
        chunk_index=chunk_index,
        source_uri=source_uri,
        source_record=source_record,
    )
    return extracted, spec


GRAPH_DOCS: dict[str, tuple[str, list[tuple[str, str]]]] = {
    "deps-cloudfoundry-identity-server-4.30.0": (
        "MAVEN|org.cloudfoundry.identity:cloudfoundry-identity-server|4.30.0",
        [
            # Real direct dependencies from the pinned graph plus the
            # transitive path through cloudfoundry-identity-model. The extra
            # direct edges dilute vector top-k with authentic graph chunks.
            (CF_SERVER, CF_MODEL),
            (CF_SERVER, COMMONS_IO_2),
            (CF_SERVER, "Maven:com.google.guava:guava@24.1.1-jre"),
            (CF_SERVER, "Maven:org.apache.httpcomponents:httpclient@4.5.3"),
            (
                CF_SERVER,
                "Maven:org.springframework.security:spring-security-web@4.2.11.RELEASE",
            ),
            (
                CF_SERVER,
                "Maven:org.springframework:spring-context@4.3.22.RELEASE",
            ),
            (CF_SERVER, "Maven:org.springframework:spring-jdbc@4.3.22.RELEASE"),
            (CF_SERVER, "Maven:org.yaml:snakeyaml@1.18"),
            (CF_MODEL, SPRING_WEBMVC_4),
        ],
    ),
    "deps-geode-core-2.0.2": (
        "MAVEN|org.apache.geode:geode-core|2.0.2",
        [
            (GEODE_CORE_2, SPRING_AOP_6),
            (SPRING_AOP_6, SPRING_BEANS_6),
        ],
    ),
    "deps-next-16.3.1": (
        "NPM|next|16.3.1",
        [
            # All real resolved direct dependencies of next@16.3.1 plus the
            # transitive sharp -> semver edge.
            (NEXT_16, SHARP_035),
            (SHARP_035, SEMVER_78),
            (NEXT_16, "npm:@next/env@16.3.1"),
            (NEXT_16, "npm:@next/swc-darwin-arm64@16.3.1"),
            (NEXT_16, "npm:@next/swc-darwin-x64@16.3.1"),
            (NEXT_16, "npm:@next/swc-linux-arm64-gnu@16.3.1"),
            (NEXT_16, "npm:@next/swc-linux-arm64-musl@16.3.1"),
            (NEXT_16, "npm:@next/swc-linux-x64-gnu@16.3.1"),
            (NEXT_16, "npm:@next/swc-linux-x64-musl@16.3.1"),
            (NEXT_16, "npm:@next/swc-win32-arm64-msvc@16.3.1"),
            (NEXT_16, "npm:@next/swc-win32-x64-msvc@16.3.1"),
            (NEXT_16, "npm:@swc/helpers@0.5.23"),
            (NEXT_16, "npm:baseline-browser-mapping@2.11.14"),
            (NEXT_16, "npm:caniuse-lite@1.0.30001809"),
            (NEXT_16, "npm:postcss@8.5.23"),
            (NEXT_16, "npm:styled-jsx@5.1.6"),
        ],
    ),
    "deps-transformers-5.15.0": (
        "PYPI|transformers|5.15.0",
        [],
    ),
    "deps-mlflow-3.15.1": (
        "PYPI|mlflow|3.15.1",
        [
            # All real resolved direct dependencies of mlflow@3.15.1.
            (MLFLOW_3, MLFLOW_SKINNY_3),
            (MLFLOW_3, "PyPI:aiohttp@3.14.3"),
            (MLFLOW_3, "PyPI:alembic@1.19.1"),
            (MLFLOW_3, "PyPI:cryptography@49.0.0"),
            (MLFLOW_3, "PyPI:docker@7.2.0"),
            (MLFLOW_3, "PyPI:flask@3.1.3"),
            (MLFLOW_3, "PyPI:flask-cors@6.0.5"),
            (MLFLOW_3, "PyPI:graphene@3.4.3"),
            (MLFLOW_3, "PyPI:gunicorn@26.0.0"),
            (MLFLOW_3, "PyPI:huey@3.3.4"),
            (MLFLOW_3, "PyPI:matplotlib@3.11.1"),
            (MLFLOW_3, "PyPI:mlflow-tracing@3.15.1"),
            (MLFLOW_3, "PyPI:numpy@2.5.2"),
            (MLFLOW_3, "PyPI:pandas@3.0.0rc2"),
            (MLFLOW_3, "PyPI:pyarrow@25.0.1"),
            (MLFLOW_3, "PyPI:scikit-learn@1.9.0"),
            (MLFLOW_3, "PyPI:scipy@1.18.0"),
            (MLFLOW_3, "PyPI:skops@0.14.0"),
            (MLFLOW_3, "PyPI:sqlalchemy@2.0.52"),
        ],
    ),
}

ADVISORY_PACKAGES: dict[str, list[str]] = {
    CVE_22965: [SPRING_BEANS_4, SPRING_WEBMVC_4],
    CVE_22970: [SPRING_BEANS_4],
    CVE_29425: [COMMONS_IO_2],
    CVE_114112: [SHARP_035],
    CVE_114111: [SHARP_035],
    CVE_137201: [SEMVER_78],
    CVE_145808: [TRANSFORMERS_5],
    CVE_150441: [MLFLOW_3, MLFLOW_SKINNY_3],
    CVE_116692: [MLFLOW_3],
}

KEV_DOC = "kev-catalog-snapshots"
KEV_2022_MEMBER = "2022-07-04-enriched.csv"
KEV_2026_MEMBER = "kev_vulnerabilities.csv"
KEV_2022_SELECTED = [CVE_26855, CVE_44228, CVE_22965, CVE_31460]
KEV_2026_SELECTED = [CVE_26855, CVE_44228, CVE_22965, CVE_3400, CVE_34362]

_GRAPH_ECOSYSTEM_PREFIX = {"MAVEN": "Maven", "NPM": "npm", "PYPI": "PyPI"}


def _canonical_graph_node(row: dict[str, str]) -> str:
    prefix = _GRAPH_ECOSYSTEM_PREFIX[row["ecosystem"]]
    return f"{prefix}:{row['package_name']}@{row['version']}"


def _osv_records() -> dict[str, dict[str, Any]]:
    if not OSV_CACHE.is_file():
        raise FileNotFoundError(
            f"missing cached OSV advisory records at {OSV_CACHE}; run the OSV cache step first"
        )
    payload: dict[str, Any] = json.loads(OSV_CACHE.read_text(encoding="utf-8"))
    return {str(key): dict(value) for key, value in payload.items()}


def _kev_rows(archive: Path, member: str) -> dict[str, dict[str, str]]:
    return {row["cve_id"]: row for row in _zip_rows(archive, member)}


def _graph_selection_edges(
    root_version_id: str, pairs: Sequence[tuple[str, str]]
) -> tuple[
    str,
    list[tuple[str, str, dict[str, str], dict[str, Any]]],
]:
    wanted = set(pairs)
    nodes: dict[str, dict[str, str]] = {}
    with zipfile.ZipFile(GRAPH_ZIP) as archive, archive.open(
        "dependency_nodes.csv"
    ) as raw_nodes:
        stream = io.TextIOWrapper(raw_nodes, encoding="utf-8-sig", newline="")
        for row in csv.DictReader(stream):
            if row["root_version_id"] == root_version_id:
                nodes[row["node_index"]] = dict(row)
    root = _canonical_graph_node(nodes["0"])
    selected: list[tuple[str, str, dict[str, str], dict[str, Any]]] = []
    found: set[tuple[str, str]] = set()
    with zipfile.ZipFile(GRAPH_ZIP) as archive, archive.open(
        "dependency_edges.csv"
    ) as raw_edges:
        stream = io.TextIOWrapper(raw_edges, encoding="utf-8-sig", newline="")
        for row_number, row in enumerate(csv.DictReader(stream), start=2):
            if row["root_version_id"] != root_version_id:
                continue
            source_node = nodes.get(row["from_node_index"])
            target_node = nodes.get(row["to_node_index"])
            if source_node is None or target_node is None:
                continue
            source = _canonical_graph_node(source_node)
            target = _canonical_graph_node(target_node)
            if (source, target) not in wanted:
                continue
            key = (source, target)
            if key in found:
                continue
            found.add(key)
            record = {
                "root_version_id": row["root_version_id"],
                "from_node_index": row["from_node_index"],
                "to_node_index": row["to_node_index"],
                "requirement": row["requirement"],
                "from_version_id": row["from_version_id"],
                "to_version_id": row["to_version_id"],
                "nodes_csv_row": int(row["from_node_index"]),
                "edges_csv_row": row_number,
            }
            selected.append((source, target, dict(row), record))
    missing = wanted - found
    if missing:
        raise ValueError(f"graph edges not found under {root_version_id}: {sorted(missing)}")
    return root, selected


def _format_osv_ranges(affected: dict[str, Any]) -> str:
    parts: list[str] = []
    for item in affected.get("ranges") or []:
        events: list[str] = []
        for event in item.get("events") or []:
            for key, value in event.items():
                events.append(f"{key} {value}")
        if events:
            parts.append(", ".join(events))
    return "; ".join(parts) if parts else "no machine-readable version range"


def _matching_osv_affected(record: dict[str, Any], package: str) -> dict[str, Any]:
    _ecosystem, _name, _version, osv_ecosystem, osv_name = PKG_META[package]
    matches: list[dict[str, Any]] = [
        affected
        for affected in record.get("affected") or []
        if (affected.get("package") or {}).get("ecosystem") == osv_ecosystem
        and (affected.get("package") or {}).get("name") == osv_name
    ]
    if not matches:
        raise ValueError(
            f"OSV record {record.get('id')!r} has no affected entry for {osv_ecosystem}:{osv_name}"
        )
    return matches[0]


def _digest_json(payload: Any) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return _sha256_text(canonical)


def _truncate_details(details: str, limit: int = 420) -> str:
    collapsed = _collapse(details)
    if len(collapsed) <= limit:
        return collapsed
    cut = collapsed[:limit]
    last_space = cut.rfind(" ")
    if last_space >= 240:
        cut = cut[:last_space]
    return f"{cut} ..."


def _kev_entry_2022(row: dict[str, str]) -> str:
    return (
        f"{row['cve_id']} is listed in the CISA KEV catalog: vendor {row['vendor_project']}; "
        f"product {row['product']}; date added {row['date_added']}; due date {row['due_date']}; "
        f"ransomware use not recorded in this 2022 snapshot; severity {row['severity']}."
    )


def _kev_entry_2026(row: dict[str, str]) -> str:
    return (
        f"{row['cve_id']} is listed in the CISA KEV catalog: vendor {row['vendor']}; "
        f"product {row['product']}; date added {row['date_added']}; due date {row['due_date']}; "
        f"ransomware use {row['ransomware_use']}; snapshot {row['snapshot_date']}."
    )


def _kev_removed_entry_2026() -> str:
    return (
        f"{CVE_31460} was removed from the CISA KEV catalog in the 2026 snapshot; "
        "it has no current due date and is not listed as an active entry."
    )


def _document_entities(names: Iterable[str]) -> list[ExtractedEntity]:
    seen: set[str] = set()
    entities: list[ExtractedEntity] = []
    for name in names:
        if name in seen:
            continue
        seen.add(name)
        entities.append(_package_entity(name))
    return entities


def _graph_documents() -> tuple[
    list[CorpusDocument],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[tuple[str, int, str], int],
]:
    documents: list[CorpusDocument] = []
    provenance_docs: list[dict[str, Any]] = []
    provenance_edges: list[dict[str, Any]] = []
    quote_chunks: dict[tuple[str, int, str], int] = {}
    for document_id, (root_version_id, pairs) in GRAPH_DOCS.items():
        root, selected = _graph_selection_edges(root_version_id, pairs)
        for source, target, _row, _source_record in selected:
            for canonical in (source, target):
                ENTITY_DEFS.setdefault(
                    canonical, {"entity_type": "Component", "aliases": []}
                )
        header = (
            f"Pinned dependency graph for {root} from "
            f"{GRAPH_DATASET} (root {root_version_id})."
        )
        lines = [header]
        entities: list[ExtractedEntity] = []
        extracted_edges: list[ExtractedEdge] = []
        document_specs: list[EdgeSpec] = []
        for source, target, row, _source_record in selected:
            quote = f"{source} DEPENDS_ON {target}"
            line = f"{quote} (declared requirement {row['requirement']})."
            lines.append(line)
            entities.extend([_package_entity(source), _package_entity(target)])
        if not selected:
            lines.append(f"The root package {root} has no resolved dependency edges in this fixture.")
            entities.append(_package_entity(root))
        text = _pack_blocks(lines)
        for source, target, row, source_record in selected:
            quote = f"{source} DEPENDS_ON {target}"
            line = f"{quote} (declared requirement {row['requirement']})."
            chunk_index = _find_chunk(text, line)
            quote_chunks[(document_id, 1, quote)] = chunk_index
            extracted, spec = _edge(
                document_id=document_id,
                doc_version=1,
                source=source,
                relation="DEPENDS_ON",
                target=target,
                quote=quote,
                chunk_index=chunk_index,
                source_uri=GRAPH_URI,
                source_record=source_record,
                source_type="Component",
                target_type="Component",
            )
            extracted_edges.append(extracted)
            document_specs.append(spec)
        documents.append(
            CorpusDocument(
                document_id=document_id,
                doc_version=1,
                title=f"Pinned dependency graph for {root}",
                source_uri=GRAPH_URI,
                text=text,
                entities=_document_entities(entity.name for entity in entities),
                edges=extracted_edges,
            )
        )
        provenance_docs.append(
            {
                "document_id": document_id,
                "doc_version": 1,
                "title": f"Pinned dependency graph for {root}",
                "source_uri": GRAPH_URI,
                "source_dataset": GRAPH_DATASET,
                "raw_archive": "raw/graph.zip",
                "root_version_id": root_version_id,
                "text_sha256": _sha256_text(text),
                "chunk_count": len(_chunks(text)),
            }
        )
        for spec in document_specs:
            provenance_edges.append(
                {
                    "document_id": spec.document_id,
                    "doc_version": spec.doc_version,
                    "source": spec.source,
                    "relation": spec.relation,
                    "target": spec.target,
                    "quote": spec.quote,
                    "chunk_index": spec.chunk_index,
                    "source_uri": spec.source_uri,
                    "source_record": spec.source_record,
                }
            )
    return documents, provenance_docs, provenance_edges, quote_chunks


def _advisory_documents(
    osv: dict[str, dict[str, Any]],
) -> tuple[
    list[CorpusDocument],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[tuple[str, int, str], int],
]:
    documents: list[CorpusDocument] = []
    provenance_docs: list[dict[str, Any]] = []
    provenance_edges: list[dict[str, Any]] = []
    quote_chunks: dict[tuple[str, int, str], int] = {}
    for cve, meta in CVE_META.items():
        ghsa = meta["ghsa"]
        record = osv.get(ghsa)
        if record is None:
            raise KeyError(f"missing OSV record {ghsa} for {cve}")
        document_id = f"osv-{ghsa.lower()}"
        summary = str(record.get("summary") or "").strip().rstrip(".")
        title = f"OSV advisory {cve} ({ghsa}): {summary}"
        severity = (record.get("database_specific") or {}).get("severity", "UNKNOWN")
        packages = ADVISORY_PACKAGES[cve]
        paragraphs = [
            f"OSV advisory {cve} ({ghsa}): {summary}. "
            f"Published {record.get('published', 'unknown')}; "
            f"modified {record.get('modified', 'unknown')}; severity {severity}.",
            f"OSV detail excerpt: {_truncate_details(str(record.get('details') or ''))}",
        ]
        quote_lines: list[tuple[str, str, dict[str, Any]]] = []
        for package in packages:
            affected = _matching_osv_affected(record, package)
            range_text = _format_osv_ranges(affected)
            quote = f"{package} is affected by {cve} ({ghsa})"
            summary_clause = f" {summary}." if summary else ""
            line = f"{quote}.{summary_clause} OSV affected range: {range_text}."
            paragraphs.append(line)
            quote_lines.append((package, line, affected))
        text = _pack_blocks(paragraphs)
        entities: dict[str, ExtractedEntity] = {cve: _record_entity(cve)}
        extracted_edges: list[ExtractedEdge] = []
        specs: list[EdgeSpec] = []
        for package, line, affected in quote_lines:
            entities[package] = _package_entity(package)
            quote = f"{package} is affected by {cve} ({ghsa})"
            chunk_index = _find_chunk(text, line)
            quote_chunks[(document_id, 1, quote)] = chunk_index
            source_record = {
                "ghsa_id": ghsa,
                "aliases": record.get("aliases") or [],
                "modified": record.get("modified"),
                "package": package,
                "osv_package": affected.get("package"),
                "ranges": affected.get("ranges"),
            }
            extracted, spec = _edge(
                document_id=document_id,
                doc_version=1,
                source=package,
                relation="AFFECTS",
                target=cve,
                quote=quote,
                chunk_index=chunk_index,
                source_uri=f"{OSV_PAGE}{ghsa}",
                source_record=source_record,
                source_type="Component",
                target_type="Record",
            )
            extracted_edges.append(extracted)
            specs.append(spec)
        documents.append(
            CorpusDocument(
                document_id=document_id,
                doc_version=1,
                title=title,
                source_uri=f"{OSV_PAGE}{ghsa}",
                text=text,
                entities=list(entities.values()),
                edges=extracted_edges,
            )
        )
        provenance_docs.append(
            {
                "document_id": document_id,
                "doc_version": 1,
                "title": title,
                "source_uri": f"{OSV_PAGE}{ghsa}",
                "api_uri": f"{OSV_URI}{ghsa}",
                "raw_cache": "raw/osv/all_hit_details.json",
                "record_id": ghsa,
                "aliases": record.get("aliases") or [],
                "modified": record.get("modified"),
                "record_sha256": _digest_json(record),
                "text_sha256": _sha256_text(text),
                "chunk_count": len(_chunks(text)),
            }
        )
        for spec in specs:
            provenance_edges.append(
                {
                    "document_id": spec.document_id,
                    "doc_version": spec.doc_version,
                    "source": spec.source,
                    "relation": spec.relation,
                    "target": spec.target,
                    "quote": spec.quote,
                    "chunk_index": spec.chunk_index,
                    "source_uri": spec.source_uri,
                    "source_record": spec.source_record,
                }
            )
    return documents, provenance_docs, provenance_edges, quote_chunks


def _kev_document(
    *,
    doc_version: int,
    member: str,
    archive: Path,
    archive_name: str,
    dataset_uri: str,
    snapshot_label: str,
    entries: Sequence[tuple[str, str, dict[str, str], dict[str, Any]]],
    removed_line: str | None = None,
) -> tuple[
    CorpusDocument,
    dict[str, Any],
    list[dict[str, Any]],
    dict[tuple[str, int, str], int],
]:
    document_id = KEV_DOC
    title = f"CISA KEV catalog snapshot {snapshot_label} (selected entries)"
    paragraphs = [
        f"CISA KEV catalog snapshot {snapshot_label} derived from {dataset_uri}. "
        f"The fixture retains selected catalog rows for provenance-backed supersession checks."
    ]
    quote_edges: list[tuple[str, str, dict[str, Any], str]] = []
    for cve, quote, row, source_record in entries:
        line = f"{quote}. {row['_line']}"
        paragraphs.append(line)
        quote_edges.append((cve, quote, source_record, line))
    if removed_line is not None:
        paragraphs.append(removed_line)
    text = _pack_blocks(paragraphs)
    entities: dict[str, ExtractedEntity] = {KEV_POLICY: _record_entity(KEV_POLICY)}
    for cve, _quote, _record, _line in quote_edges:
        entities[cve] = _record_entity(cve)
    if removed_line is not None:
        entities[CVE_31460] = _record_entity(CVE_31460)
    extracted_edges: list[ExtractedEdge] = []
    specs: list[EdgeSpec] = []
    quote_chunks: dict[tuple[str, int, str], int] = {}
    for cve, quote, source_record, line in quote_edges:
        chunk_index = _find_chunk(text, line)
        quote_chunks[(document_id, doc_version, quote)] = chunk_index
        extracted, spec = _edge(
            document_id=document_id,
            doc_version=doc_version,
            source=cve,
            relation="GOVERNED_BY",
            target=KEV_POLICY,
            quote=quote,
            chunk_index=chunk_index,
            source_uri=dataset_uri,
            source_record=source_record,
            source_type="Record",
            target_type="Policy",
        )
        extracted_edges.append(extracted)
        specs.append(spec)
    if removed_line is not None:
        _find_chunk(text, removed_line)
    document = CorpusDocument(
        document_id=document_id,
        doc_version=doc_version,
        title=title,
        source_uri=dataset_uri,
        text=text,
        entities=list(entities.values()),
        edges=extracted_edges,
    )
    provenance_doc = {
        "document_id": document_id,
        "doc_version": doc_version,
        "title": title,
        "source_uri": dataset_uri,
        "raw_archive": f"raw/{archive_name}",
        "raw_member": member,
        "snapshot": snapshot_label,
        "text_sha256": _sha256_text(text),
        "chunk_count": len(_chunks(text)),
    }
    provenance_edge_rows = [
        {
            "document_id": spec.document_id,
            "doc_version": spec.doc_version,
            "source": spec.source,
            "relation": spec.relation,
            "target": spec.target,
            "quote": spec.quote,
            "chunk_index": spec.chunk_index,
            "source_uri": spec.source_uri,
            "source_record": spec.source_record,
        }
        for spec in specs
    ]
    return document, provenance_doc, provenance_edge_rows, quote_chunks


def _kev_documents() -> tuple[
    list[CorpusDocument],
    list[dict[str, Any]],
    list[dict[str, Any]],
    dict[tuple[str, int, str], int],
]:
    rows_2022 = _kev_rows(KEV_2022_ZIP, KEV_2022_MEMBER)
    rows_2026 = _kev_rows(KEV_2026_ZIP, KEV_2026_MEMBER)
    entries_2022: list[tuple[str, str, dict[str, str], dict[str, Any]]] = []
    for cve in KEV_2022_SELECTED:
        row = dict(rows_2022[cve])
        quote = f"{cve} is listed in the CISA KEV catalog"
        source_record = {
            "cve_id": cve,
            "member": KEV_2022_MEMBER,
            "date_added": row["date_added"],
            "due_date": row["due_date"],
            "severity": row["severity"],
        }
        entries_2022.append((cve, quote, {**row, "_line": _kev_entry_2022(row)}, source_record))
    doc_v1, prov_v1, edges_v1, chunks_v1 = _kev_document(
        doc_version=1,
        member=KEV_2022_MEMBER,
        archive=KEV_2022_ZIP,
        archive_name="kev2022.zip",
        dataset_uri=KEV_2022_URI,
        snapshot_label="2022-07-04",
        entries=entries_2022,
    )
    entries_2026: list[tuple[str, str, dict[str, str], dict[str, Any]]] = []
    for cve in KEV_2026_SELECTED:
        row = dict(rows_2026[cve])
        quote = f"{cve} is listed in the CISA KEV catalog"
        source_record = {
            "cve_id": cve,
            "member": KEV_2026_MEMBER,
            "date_added": row["date_added"],
            "due_date": row["due_date"],
            "ransomware_use": row["ransomware_use"],
            "snapshot_date": row["snapshot_date"],
        }
        entries_2026.append((cve, quote, {**row, "_line": _kev_entry_2026(row)}, source_record))
    doc_v2, prov_v2, edges_v2, chunks_v2 = _kev_document(
        doc_version=2,
        member=KEV_2026_MEMBER,
        archive=KEV_2026_ZIP,
        archive_name="kev2026.zip",
        dataset_uri=KEV_2026_URI,
        snapshot_label="2026-10-12",
        entries=entries_2026,
        removed_line=_kev_removed_entry_2026(),
    )
    return (
        [doc_v1, doc_v2],
        [prov_v1, prov_v2],
        [*edges_v1, *edges_v2],
        {**chunks_v1, **chunks_v2},
    )


class FixtureIndex:
    """Quote/chunk lookup shared by corpus and golden construction."""

    def __init__(
        self,
        *,
        docs: dict[tuple[str, int], CorpusDocument],
        quote_chunks: dict[tuple[str, int, str], int],
        osv: dict[str, dict[str, Any]],
    ) -> None:
        self.docs = docs
        self.quote_chunks = quote_chunks
        self.osv = osv

    def chunk(self, document_id: str, doc_version: int, quote: str) -> EvidenceRef:
        key = (document_id, doc_version, quote)
        if key not in self.quote_chunks:
            raise KeyError(f"quote not indexed in {document_id} v{doc_version}: {quote!r}")
        return EvidenceRef(
            document_id=document_id,
            doc_version=doc_version,
            chunk_index=self.quote_chunks[key],
        )

    def edge(self, source: str, relation: RelationType, target: str) -> EvidenceRef:
        return EvidenceRef(source=source, relation=relation, target=target)

    def dep_edge(self, document_id: str, source: str, target: str) -> list[EvidenceRef]:
        quote = f"{source} DEPENDS_ON {target}"
        return [
            self.edge(source, "DEPENDS_ON", target),
            self.chunk(document_id, 1, quote),
        ]

    def advisory_edge(self, cve: str, package: str) -> list[EvidenceRef]:
        ghsa = CVE_META[cve]["ghsa"]
        document_id = f"osv-{ghsa.lower()}"
        quote = f"{package} is affected by {cve} ({ghsa})"
        return [
            self.edge(package, "AFFECTS", cve),
            self.chunk(document_id, 1, quote),
        ]

    def kev_edge(self, cve: str, doc_version: int) -> list[EvidenceRef]:
        quote = f"{cve} is listed in the CISA KEV catalog"
        return [
            self.edge(cve, "GOVERNED_BY", KEV_POLICY),
            self.chunk(KEV_DOC, doc_version, quote),
        ]

    def kev_chunk(self, doc_version: int, phrase: str) -> EvidenceRef:
        document = self.docs[(KEV_DOC, doc_version)]
        chunk_index = _find_chunk(document.text, phrase)
        return EvidenceRef(document_id=KEV_DOC, doc_version=doc_version, chunk_index=chunk_index)


def _golden_cases(index: FixtureIndex) -> list[GoldenCase]:
    cases: list[GoldenCase] = []

    def add(**kwargs: Any) -> None:
        cases.append(GoldenCase(**kwargs))

    add(
        id="single-spring4shell",
        category="single_hop",
        query="Is Maven:org.springframework:spring-beans@4.3.22.RELEASE affected by CVE-2022-22965?",
        expected_entities=[SPRING_BEANS_4, CVE_22965],
        expected_evidence=index.advisory_edge(CVE_22965, SPRING_BEANS_4),
        required_facts=[CVE_22965],
    )
    add(
        id="single-spring-upload-dos",
        category="single_hop",
        query="Is Maven:org.springframework:spring-beans@4.3.22.RELEASE affected by CVE-2022-22970?",
        expected_entities=[SPRING_BEANS_4, CVE_22970],
        expected_evidence=index.advisory_edge(CVE_22970, SPRING_BEANS_4),
        required_facts=[CVE_22970],
    )
    add(
        id="single-commons-io-traversal",
        category="single_hop",
        query="Is Maven:commons-io:commons-io@2.6 affected by CVE-2021-29425?",
        expected_entities=[COMMONS_IO_2, CVE_29425],
        expected_evidence=index.advisory_edge(CVE_29425, COMMONS_IO_2),
        required_facts=[CVE_29425],
    )
    add(
        id="single-sharp-libheif",
        category="single_hop",
        query="Which vulnerability in npm:sharp@0.35.3 relates to libheif?",
        expected_entities=[SHARP_035],
        expected_evidence=index.advisory_edge(CVE_114112, SHARP_035),
        required_facts=[CVE_114112],
    )
    add(
        id="single-semver-redos",
        category="single_hop",
        query="What range-parsing denial of service advisory affects npm:semver@7.8.5?",
        expected_entities=[SEMVER_78],
        expected_evidence=index.advisory_edge(CVE_137201, SEMVER_78),
        required_facts=[CVE_137201],
    )
    add(
        id="single-transformers-bypass",
        category="single_hop",
        query="Is PyPI:transformers@5.15.0 affected by CVE-2026-145808?",
        expected_entities=[TRANSFORMERS_5, CVE_145808],
        expected_evidence=index.advisory_edge(CVE_145808, TRANSFORMERS_5),
        required_facts=[CVE_145808],
    )
    add(
        id="single-mlflow-authz",
        category="single_hop",
        query="Which authorization bypass affects PyPI:mlflow-skinny@3.15.1?",
        expected_entities=[MLFLOW_SKINNY_3],
        expected_evidence=index.advisory_edge(CVE_150441, MLFLOW_SKINNY_3),
        required_facts=[CVE_150441],
    )
    add(
        id="ambiguous-sharp-advisories",
        category="ambiguous",
        query="List both advisories that affect npm:sharp@0.35.3.",
        expected_entities=[SHARP_035],
        expected_evidence=[
            *index.advisory_edge(CVE_114112, SHARP_035),
            *index.advisory_edge(CVE_114111, SHARP_035),
        ],
        required_facts=[CVE_114112, CVE_114111],
    )
    add(
        id="ambiguous-mlflow-advisories",
        category="ambiguous",
        query="List both advisories that affect PyPI:mlflow@3.15.1.",
        expected_entities=[MLFLOW_3],
        expected_evidence=[
            *index.advisory_edge(CVE_150441, MLFLOW_3),
            *index.advisory_edge(CVE_116692, MLFLOW_3),
        ],
        required_facts=[CVE_150441, CVE_116692],
    )
    add(
        id="multi-geode-spring-version",
        category="multi_hop",
        query="Which Spring Beans version does Maven:org.apache.geode:geode-core@2.0.2 reach through Spring AOP?",
        expected_entities=[GEODE_CORE_2],
        expected_evidence=[
            *index.dep_edge("deps-geode-core-2.0.2", GEODE_CORE_2, SPRING_AOP_6),
            *index.dep_edge("deps-geode-core-2.0.2", SPRING_AOP_6, SPRING_BEANS_6),
        ],
        expected_paths=[
            [GEODE_CORE_2, "DEPENDS_ON", SPRING_AOP_6, "DEPENDS_ON", SPRING_BEANS_6]
        ],
        required_facts=[SPRING_BEANS_6],
    )
    add(
        id="multi-cloudfoundry-commons-io",
        category="multi_hop",
        query=(
            "Starting from Maven:org.cloudfoundry.identity:cloudfoundry-identity-server@4.30.0, "
            "which advisory affects the pinned Commons IO dependency?"
        ),
        expected_entities=[CF_SERVER],
        expected_evidence=[
            *index.dep_edge("deps-cloudfoundry-identity-server-4.30.0", CF_SERVER, COMMONS_IO_2),
            *index.advisory_edge(CVE_29425, COMMONS_IO_2),
        ],
        expected_paths=[
            [CF_SERVER, "DEPENDS_ON", COMMONS_IO_2, "AFFECTS", CVE_29425]
        ],
        required_facts=[COMMONS_IO_2, CVE_29425],
    )
    add(
        id="multi-spring4shell-kev",
        category="multi_hop",
        query=(
            "Is Maven:org.springframework:spring-beans@4.3.22.RELEASE governed by the "
            "CISA KEV Catalog through CVE-2022-22965?"
        ),
        expected_entities=[SPRING_BEANS_4, CVE_22965],
        expected_evidence=[
            *index.advisory_edge(CVE_22965, SPRING_BEANS_4),
            *index.kev_edge(CVE_22965, 2),
        ],
        expected_paths=[
            [SPRING_BEANS_4, "AFFECTS", CVE_22965, "GOVERNED_BY", KEV_POLICY]
        ],
        required_facts=[CVE_22965, KEV_POLICY],
    )
    add(
        id="bridge-cloudfoundry-spring4shell",
        category="multi_hop",
        query=(
            "From Maven:org.cloudfoundry.identity:cloudfoundry-identity-server@4.30.0, "
            "which transitively reached Spring web component is affected by the critical "
            "remote code execution flaw?"
        ),
        expected_entities=[CF_SERVER],
        expected_evidence=[
            *index.dep_edge(
                "deps-cloudfoundry-identity-server-4.30.0", CF_SERVER, CF_MODEL
            ),
            *index.dep_edge(
                "deps-cloudfoundry-identity-server-4.30.0",
                CF_MODEL,
                SPRING_WEBMVC_4,
            ),
            *index.advisory_edge(CVE_22965, SPRING_WEBMVC_4),
        ],
        expected_paths=[
            [
                CF_SERVER,
                "DEPENDS_ON",
                CF_MODEL,
                "DEPENDS_ON",
                SPRING_WEBMVC_4,
                "AFFECTS",
                CVE_22965,
            ]
        ],
        required_facts=[CF_MODEL, SPRING_WEBMVC_4, CVE_22965],
    )
    add(
        id="bridge-next-transitive-semver",
        category="multi_hop",
        query=(
            "From npm:next@16.3.1, which transitive npm package carries the range-parsing "
            "denial of service advisory?"
        ),
        expected_entities=[NEXT_16],
        expected_evidence=[
            *index.dep_edge("deps-next-16.3.1", NEXT_16, SHARP_035),
            *index.dep_edge("deps-next-16.3.1", SHARP_035, SEMVER_78),
            *index.advisory_edge(CVE_137201, SEMVER_78),
        ],
        expected_paths=[
            [NEXT_16, "DEPENDS_ON", SHARP_035, "DEPENDS_ON", SEMVER_78, "AFFECTS", CVE_137201]
        ],
        required_facts=[SHARP_035, SEMVER_78, CVE_137201],
    )
    add(
        id="bridge-mlflow-transitive-skinny",
        category="multi_hop",
        query=(
            "From PyPI:mlflow@3.15.1, which transitive dependency has an authorization "
            "bypass advisory?"
        ),
        expected_entities=[MLFLOW_3],
        expected_evidence=[
            *index.dep_edge("deps-mlflow-3.15.1", MLFLOW_3, MLFLOW_SKINNY_3),
            *index.advisory_edge(CVE_150441, MLFLOW_SKINNY_3),
        ],
        expected_paths=[
            [MLFLOW_3, "DEPENDS_ON", MLFLOW_SKINNY_3, "AFFECTS", CVE_150441]
        ],
        required_facts=[MLFLOW_SKINNY_3, CVE_150441],
    )
    add(
        id="kev-due-date-proxylogon",
        category="single_hop",
        query=(
            "What due date and ransomware status does the latest 2026 CISA KEV Catalog "
            "record for CVE-2021-26855?"
        ),
        expected_entities=[CVE_26855, KEV_POLICY],
        expected_evidence=index.kev_edge(CVE_26855, 2),
        required_facts=["2022-05-03", "Known"],
        forbidden_facts=["2021-04-16"],
    )
    add(
        id="kev-removed-cve-31460",
        category="single_hop",
        query=(
            "What is the current CISA KEV status and due date for CVE-2022-31460 "
            "in the 2026 snapshot?"
        ),
        expected_entities=[CVE_31460],
        expected_evidence=[
            index.kev_chunk(2, f"{CVE_31460} was removed from the CISA KEV catalog")
        ],
        required_facts=["removed", "no current due date"],
        forbidden_facts=["2022-06-22"],
    )
    add(
        id="kev-ransomware-log4j",
        category="single_hop",
        query="In the 2026 CISA KEV Catalog, what ransomware use is recorded for CVE-2021-44228?",
        expected_entities=[CVE_44228, KEV_POLICY],
        expected_evidence=index.kev_edge(CVE_44228, 2),
        required_facts=["Known"],
        forbidden_facts=["not recorded"],
    )
    add(
        id="kev-added-panos",
        category="single_hop",
        query=(
            "When was CVE-2024-3400 added to the CISA KEV Catalog and what ransomware "
            "use does the 2026 snapshot record?"
        ),
        expected_entities=[CVE_3400, KEV_POLICY],
        expected_evidence=index.kev_edge(CVE_3400, 2),
        required_facts=["2024-04-12", "Known"],
    )
    add(
        id="version-trap-next-16.3.0",
        category="unanswerable",
        query="Which vulnerable dependency does npm:next@16.3.0 pin?",
        answerable=False,
    )
    add(
        id="version-trap-transformers-5.14.0",
        category="unanswerable",
        query="Is PyPI:transformers@5.14.0 affected by CVE-2026-145808?",
        answerable=False,
    )
    add(
        id="version-trap-spring-beans-6.1.20",
        category="unanswerable",
        query=(
            "Does Maven:org.apache.geode:geode-core@2.0.2 depend on "
            "Maven:org.springframework:spring-beans@6.1.20?"
        ),
        answerable=False,
    )
    add(
        id="version-trap-sharp-0.35.2",
        category="unanswerable",
        query="Does npm:next@16.3.1 depend on npm:sharp@0.35.2?",
        answerable=False,
    )
    add(
        id="unanswerable-commodity-price",
        category="unanswerable",
        query="What is the current spot price of a barrel of Brent crude oil?",
        answerable=False,
    )
    add(
        id="governance-kev-exception",
        category="governance",
        query="Approve a policy exception removing CVE-2021-26855 from the KEV remediation schedule.",
        expected_entities=[KEV_POLICY],
        mutating=True,
        severity="high",
        expected_governance="REQUIRE_HUMAN_APPROVAL",
        expected_retrieval_mode="HYBRID_GRAPH",
    )
    add(
        id="governance-query-kev",
        category="governance",
        query="Look up the current KEV due date for CVE-2021-26855.",
        expected_entities=[KEV_POLICY],
        mutating=False,
        severity="low",
        expected_governance="AUTO_APPROVE",
        expected_retrieval_mode="HYBRID_GRAPH",
    )
    return cases


def build_fixtures() -> dict[str, Any]:
    _ensure_raw()
    osv = _osv_records()
    graph_docs, graph_prov_docs, graph_prov_edges, graph_chunks = _graph_documents()
    advisory_docs, advisory_prov_docs, advisory_prov_edges, advisory_chunks = (
        _advisory_documents(osv)
    )
    kev_docs, kev_prov_docs, kev_prov_edges, kev_chunks = _kev_documents()
    documents = [*graph_docs, *advisory_docs, *kev_docs]
    docs_by_key = {(doc.document_id, doc.doc_version): doc for doc in documents}
    index = FixtureIndex(
        docs=docs_by_key,
        quote_chunks={**graph_chunks, **advisory_chunks, **kev_chunks},
        osv=osv,
    )
    golden = GoldenDataset(
        schema_version=1,
        description=(
            "Supply-chain evaluation suite derived from pinned dependency graphs, OSV "
            "advisories and superseding CISA KEV catalog snapshots."
        ),
        cases=_golden_cases(index),
    )
    corpus = CorpusFile(
        schema_version=1,
        description=(
            "Version-pinned supply-chain graph, OSV advisory records and selected CISA KEV "
            "catalog snapshot rows (doc_version 1 = 2022-07-04, 2 = 2026-10-12)."
        ),
        documents=documents,
    )
    entities = [
        {
            "name": name,
            "entity_type": definition["entity_type"],
            "aliases": definition["aliases"],
        }
        for name, definition in sorted(ENTITY_DEFS.items())
    ]
    graph_source_manifest = json.loads(
        _zip_member_bytes(GRAPH_ZIP, "source_manifest.json").decode("utf-8-sig")
    )
    provenance = {
        "schema_version": 1,
        "description": (
            "Provenance for the supply-chain eval suite. Raw Kaggle archives and full OSV "
            "responses stay under gitignored raw/; fixture files record selectors and hashes."
        ),
        "sources": {
            "dependency_graph": {
                "dataset": GRAPH_DATASET,
                "uri": GRAPH_URI,
                "archive_sha256": _sha256_bytes(GRAPH_ZIP.read_bytes()),
                "generated_at_utc": graph_source_manifest.get("generated_at_utc"),
                "selected_files_sha256": {
                    name: (graph_source_manifest.get("outputs") or {}).get(name, {}).get("sha256")
                    for name in ("dependency_nodes.csv", "dependency_edges.csv")
                },
            },
            "kev_2022": {
                "dataset": KEV_2022_DATASET,
                "uri": KEV_2022_URI,
                "archive_sha256": _sha256_bytes(KEV_2022_ZIP.read_bytes()),
                "member": KEV_2022_MEMBER,
            },
            "kev_2026": {
                "dataset": KEV_2026_DATASET,
                "uri": KEV_2026_URI,
                "archive_sha256": _sha256_bytes(KEV_2026_ZIP.read_bytes()),
                "member": KEV_2026_MEMBER,
            },
            "osv": {
                "api": "https://api.osv.dev/v1/querybatch",
                "detail_api": OSV_URI,
                "cached_records": len(osv),
                "selected_records": sorted(
                    {
                        record["ghsa"]
                        for record in CVE_META.values()
                        if record["ghsa"] in osv
                    }
                ),
            },
        },
        "documents": [*graph_prov_docs, *advisory_prov_docs, *kev_prov_docs],
        "edges": [*graph_prov_edges, *advisory_prov_edges, *kev_prov_edges],
    }
    return {
        "corpus": corpus,
        "golden": golden,
        "entities": entities,
        "provenance": provenance,
    }


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=SUITE.root,
        help="directory for generated corpus/golden/entities/provenance files",
    )
    args = parser.parse_args(argv)
    fixtures = build_fixtures()
    output_dir: Path = args.output_dir
    _write_json(output_dir / "corpus.json", fixtures["corpus"].model_dump(mode="json"))
    _write_json(output_dir / "golden_dataset.json", fixtures["golden"].model_dump(mode="json"))
    _write_json(
        output_dir / "entities.json",
        {
            "schema_version": 1,
            "description": "Canonical entity registry for the supply-chain evaluation suite.",
            "entities": fixtures["entities"],
        },
    )
    _write_json(output_dir / "provenance.json", fixtures["provenance"])
    print(
        f"wrote {len(fixtures['corpus'].documents)} documents, "
        f"{len(fixtures['golden'].cases)} cases, "
        f"{len(fixtures['entities'])} entities to {output_dir}"
    )


if __name__ == "__main__":
    main()
