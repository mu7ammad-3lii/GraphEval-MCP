"""Validation tests for the static GraphEval-MCP GitHub Pages case study."""

from __future__ import annotations

import base64
import hashlib
import re
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
INDEX = DOCS / "index.html"
BASE_URL = "https://mu7ammad-3lii.github.io/GraphEval-MCP/"


class SiteParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tags: list[tuple[str, dict[str, str | None]]] = []
        self.ids: set[str] = set()
        self.inline_scripts: list[str] = []
        self._script_attrs: dict[str, str | None] | None = None
        self._script_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        parsed = dict(attrs)
        self.tags.append((tag, parsed))
        if parsed.get("id"):
            self.ids.add(parsed["id"])
        if tag == "script":
            self._script_attrs = parsed
            self._script_parts = []

    def handle_data(self, data: str) -> None:
        if self._script_attrs is not None:
            self._script_parts.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "script" and self._script_attrs is not None:
            if "src" not in self._script_attrs:
                self.inline_scripts.append("".join(self._script_parts))
            self._script_attrs = None
            self._script_parts = []


def parse_site() -> tuple[str, SiteParser]:
    html = INDEX.read_text(encoding="utf-8")
    parser = SiteParser()
    parser.feed(html)
    return html, parser


def meta_content(
    parser: SiteParser,
    *,
    name: str | None = None,
    prop: str | None = None,
    http_equiv: str | None = None,
) -> str:
    for tag, attrs in parser.tags:
        if tag != "meta":
            continue
        if name is not None and attrs.get("name") == name:
            return attrs.get("content") or ""
        if prop is not None and attrs.get("property") == prop:
            return attrs.get("content") or ""
        if http_equiv is not None and attrs.get("http-equiv") == http_equiv:
            return attrs.get("content") or ""
    raise AssertionError(f"missing meta tag: {name or prop or http_equiv}")


def test_site_assets_exist_and_use_no_remote_files() -> None:
    assert (DOCS / ".nojekyll").is_file()
    assert INDEX.is_file()
    assert (DOCS / "assets" / "favicon.svg").is_file()
    og_image = DOCS / "assets" / "og.png"
    assert og_image.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    for font in (
        "bricolage-grotesque-latin.woff2",
        "geist-latin.woff2",
        "jetbrains-mono-latin.woff2",
    ):
        assert (DOCS / "assets" / "fonts" / font).stat().st_size > 0
    for diagram in ("architecture-query.svg", "architecture-ingestion.svg"):
        assert (DOCS / diagram).is_file()

    _, parser = parse_site()
    for tag, attrs in parser.tags:
        if tag not in {"a", "link", "script", "img"}:
            continue
        for attr in ("href", "src"):
            value = attrs.get(attr)
            if not value:
                continue
            parsed = urlparse(value)
            if parsed.scheme or parsed.netloc or value.startswith("#"):
                continue
            assert not value.startswith("/"), f"root-absolute local path: {value}"
            target = (DOCS / parsed.path).resolve()
            assert target.is_relative_to(DOCS.resolve()), f"asset escapes docs/: {value}"
            assert target.is_file(), f"missing local asset: {value}"

    for stylesheet in (DOCS / "assets" / "styles.css", DOCS / "assets" / "site.css"):
        css = stylesheet.read_text(encoding="utf-8")
        assert "@import" not in css
        assert not re.search(r"url\(\s*['\"]?https?://", css)
        for match in re.finditer(r"url\(\s*['\"]?([^'\")]+)['\"]?\s*\)", css):
            reference = match.group(1).strip()
            assert not reference.startswith(("data:", "#"))
            target = (stylesheet.parent / reference).resolve()
            assert target.is_file(), f"missing CSS asset {reference} in {stylesheet.name}"


def test_site_metadata_canonical_and_social_preview() -> None:
    html, parser = parse_site()
    assert '<html lang="en">' in html
    assert meta_content(parser, name="description")
    assert meta_content(parser, name="author") == "Muhammad Ali"
    assert meta_content(parser, name="color-scheme") == "light dark"
    assert meta_content(parser, prop="og:url") == BASE_URL
    assert meta_content(parser, prop="og:type") == "website"
    assert meta_content(parser, prop="og:image") == f"{BASE_URL}assets/og.png"
    assert meta_content(parser, prop="og:image:width") == "1200"
    assert meta_content(parser, prop="og:image:height") == "630"
    assert meta_content(parser, name="twitter:card") == "summary_large_image"
    assert meta_content(parser, name="twitter:image") == f"{BASE_URL}assets/og.png"

    canonical = [
        attrs.get("href")
        for tag, attrs in parser.tags
        if tag == "link" and attrs.get("rel") == "canonical"
    ]
    assert canonical == [BASE_URL]

    structured = "".join(parser.inline_scripts)
    assert '"@type":"SoftwareSourceCode"' in structured
    assert "https://github.com/mu7ammad-3lii/GraphEval-MCP" in structured


def test_site_csp_hashes_every_inline_script_and_forbids_inline_styles() -> None:
    _, parser = parse_site()
    csp = meta_content(parser, http_equiv="Content-Security-Policy")
    assert "default-src 'self'" in csp
    assert "style-src 'self'" in csp
    assert "object-src 'none'" in csp
    assert "frame-src 'none'" in csp
    assert "'unsafe-inline'" not in csp
    assert "'unsafe-eval'" not in csp

    csp_hashes = set(re.findall(r"'sha256-([A-Za-z0-9+/=]+)'", csp))
    assert csp_hashes
    assert len(parser.inline_scripts) == 2
    inline_hashes = {
        base64.b64encode(hashlib.sha256(script.encode("utf-8")).digest()).decode("ascii")
        for script in parser.inline_scripts
    }
    assert inline_hashes == csp_hashes

    assert not re.search(r"\sstyle\s*=", INDEX.read_text(encoding="utf-8"))
    for tag, attrs in parser.tags:
        assert tag != "style"
        assert not any(key.lower().startswith("on") for key in attrs)


def test_site_links_fragments_and_icons_are_consistent() -> None:
    html, parser = parse_site()
    symbols = set(re.findall(r'<symbol id="([^"]+)"', html))
    uses = set(re.findall(r'<use href="#([^"]+)"', html))
    assert symbols and uses <= symbols

    for tag, attrs in parser.tags:
        if tag != "a":
            continue
        href = attrs.get("href") or ""
        if href.startswith("#"):
            assert href[1:] in parser.ids, f"missing fragment target: {href}"
        if attrs.get("target") == "_blank":
            rel = attrs.get("rel") or ""
            assert "noopener" in rel and "noreferrer" in rel
            assert href


def test_site_is_a_full_case_study_with_verified_metrics() -> None:
    html, parser = parse_site()
    for section_id in (
        "overview",
        "architecture",
        "capabilities",
        "benchmarks",
        "quickstart",
        "contact",
    ):
        assert section_id in parser.ids

    required_content = [
        "GraphEval-MCP",
        "Hybrid GraphRAG",
        "PostgreSQL + pgvector",
        "Neo4j 5",
        "MCP",
        "LangGraph",
        "When a Kubernetes Pod authenticates with its service account, which role does Vault authorize it for?",
        "latest version wins",
        "document_id + doc_version",
        "upstage/solar-mini-4-5:free",
        "35 real HashiCorp Vault documentation pages",
        "11 synthetic documents",
        "0.933",
        "0.367",
        "0.510",
        "0.721",
        "0.955",
        "0.804",
        "0.923",
        "1.000",
        "Three deterministic suites",
        "Live synthesis, cached embeddings",
        "LIVE · NOT CI GATE",
        "supply_chain_ci.json",
        "docs/case-study-supply-chain.md",
        "openai/gpt-oss-120b",
        "gemini-3.1-flash-lite",
        "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
    ]
    for snippet in required_content:
        assert snippet in html, f"missing case-study content: {snippet}"

    assert html.count('class="metric-value"') == 5
    assert "Two deterministic suites" not in html
    assert html.count('class="eval-card') >= 4
    assert "0 unsupported citations" in html.lower()
    assert "https://mu7ammad-3lii.github.io/assets/" not in html
