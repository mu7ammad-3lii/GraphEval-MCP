"""Guardrails for finalized live benchmark reports committed under evals/results/live."""

from __future__ import annotations

import json
import re

from evals.config import PROJECT_ROOT

LIVE_DIR = PROJECT_ROOT / "evals" / "results" / "live"
EXPECTED_SUITES = {"acme", "vault", "supply_chain"}
EXPECTED_PROVIDERS = {"gemini", "nvidia", "groq"}
EXPECTED_MODELS = {
    "gemini": "gemini-3.1-flash-lite",
    "nvidia": "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
    "groq": "openai/gpt-oss-120b",
}
_SECRET_PATTERNS = (
    re.compile(r"nvapi-[A-Za-z0-9_-]{8,}"),
    re.compile(r"gsk_[A-Za-z0-9]{8,}"),
    re.compile(r"AIza[0-9A-Za-z_-]{20,}"),
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
)


def test_committed_live_reports_are_complete_and_auditable() -> None:
    paths = sorted(LIVE_DIR.glob("*.json"))
    assert len(paths) == len(EXPECTED_SUITES) * len(EXPECTED_PROVIDERS)

    observed: set[tuple[str, str]] = set()
    for path in paths:
        raw = path.read_text(encoding="utf-8")
        for pattern in _SECRET_PATTERNS:
            assert pattern.search(raw) is None, f"secret-like string in {path.name}"

        payload = json.loads(raw)
        metadata = payload["metadata"]
        assert metadata["status"] == "complete", f"{path.name} is not complete"
        assert metadata["remaining_calls"] == 0, f"{path.name} has remaining calls"
        assert metadata["completed_calls"] == metadata["planned_calls"]
        assert metadata["completed_calls"] == len(payload["cases"])
        assert all(case.get("error") is None for case in payload["cases"])
        assert metadata["provider"] in EXPECTED_PROVIDERS
        assert metadata["suite"] in EXPECTED_SUITES
        assert metadata["model"] == EXPECTED_MODELS[metadata["provider"]]
        assert isinstance(metadata["temperature"], (int, float))
        assert metadata["temperature"] == 0.0
        assert re.fullmatch(r"[0-9a-f]{64}", metadata["prompt_hash"])
        assert metadata["embedding_source"] == "cache:openai/text-embedding-3-small"
        assert isinstance(metadata["cache_hits"], int)
        assert isinstance(metadata["new_calls"], int)
        observed.add((metadata["suite"], metadata["provider"]))

    assert observed == {
        (suite, provider) for suite in EXPECTED_SUITES for provider in EXPECTED_PROVIDERS
    }


def test_readme_documents_live_results_and_failure_analysis() -> None:
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    assert "<!-- live-benchmark -->" not in readme
    assert "### Live benchmark" in readme
    assert "### CI regression gate (recorded fixtures)" in readme
    assert "## Known limitations & failure analysis" in readme
    assert "### Where hybrid still fails" not in readme
    assert "#### Acme Cloud" in readme
    assert "#### Vault Challenge" in readme
    assert "#### Supply-chain" in readme
    for model in EXPECTED_MODELS.values():
        assert model in readme
    assert "cloudfoundry-identity-model@4.30.0" in readme
    assert "not a natural-language\nentailment model" in readme
