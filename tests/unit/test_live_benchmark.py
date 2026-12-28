"""Unit tests for free-tier live benchmark presets, cache and runner helpers."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Sequence
from pathlib import Path

import pytest
from evals.config import live_synthesis_settings
from evals.live_cache import (
    CallCapReached,
    LiveCache,
    ResumableSynthesis,
    live_cache_key,
    model_slug,
    prompt_hash,
)
from evals.providers import (
    DROPPED_PROVIDERS,
    PROVIDER_PRESETS,
    MissingAPIKeyError,
    UnknownProviderError,
    format_presets,
    resolve_preset,
)
from scripts import run_live_benchmark as runner
from src.agent.llm import Claim, SynthesisResult
from src.retrieval.models import EvidenceItem


def evidence(evidence_id: str = "chunk:11111111-1111-1111-1111-111111111111") -> EvidenceItem:
    return EvidenceItem(
        evidence_id=evidence_id,
        source_type="chunk",
        text="Alpha is linked to beta.",
        score=1.0,
    )


class CountingSynthesis:
    def __init__(self, *, error: Exception | None = None) -> None:
        self.calls: list[tuple[str, list[str]]] = []
        self._error = error

    async def synthesize(
        self, query: str, evidence_items: Sequence[EvidenceItem]
    ) -> SynthesisResult:
        self.calls.append((query, [item.evidence_id for item in evidence_items]))
        if self._error is not None:
            raise self._error
        first = evidence_items[0].evidence_id
        return SynthesisResult(
            answer="Alpha is linked.",
            claims=[Claim(text="Alpha is linked.", citation_ids=[first])],
            confidence=0.8,
            model="delegate-model",
            prompt_tokens=11,
            completion_tokens=5,
        )


def make_cache(tmp_path: Path, **overrides: object) -> LiveCache:
    values: dict[str, object] = {
        "provider": "gemini",
        "base_url": "https://example.test/v1",
        "model": "gemini-test",
        "temperature": 0.0,
        "max_tokens": 2500,
        "prompt_hash": prompt_hash(),
        "path": tmp_path / "cache" / "gemini" / "gemini-test.json",
    }
    values.update(overrides)
    return LiveCache(**values)  # type: ignore[arg-type]


# ---- provider presets -------------------------------------------------------


def test_presets_include_primary_and_optional_providers() -> None:
    assert list(PROVIDER_PRESETS) == [
        "nvidia",
        "gemini",
        "groq",
        "sambanova",
        "openrouter",
        "cerebras",
        "custom",
    ]
    assert resolve_preset("NVIDIA").slug == "nvidia"
    assert PROVIDER_PRESETS["nvidia"].base_url == "https://integrate.api.nvidia.com/v1"
    assert PROVIDER_PRESETS["gemini"].key_env == "GEMINI_API_KEY"
    assert {"github", "mistral", "hf"} <= set(DROPPED_PROVIDERS)


def test_unknown_provider_lists_supported_slugs() -> None:
    with pytest.raises(UnknownProviderError, match="expected one of: nvidia, gemini"):
        resolve_preset("does-not-exist")
    with pytest.raises(UnknownProviderError, match="retired"):
        resolve_preset("github")


def test_format_presets_mentions_dropped_providers() -> None:
    rendered = format_presets()

    assert "nvidia" in rendered
    assert "GEMINI_API_KEY" in rendered
    assert "Dropped / no longer free" in rendered
    assert "github" in rendered


def test_live_synthesis_settings_uses_environment_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NVIDIA_API_KEY", "nv-test-key")

    settings = live_synthesis_settings(
        "nvidia", "deepseek-ai/test-model", temperature=0.2, max_tokens=900, env_file=None
    )

    assert settings.llm_provider == "openai"
    assert settings.llm_base_url == "https://integrate.api.nvidia.com/v1"
    assert settings.llm_model == "deepseek-ai/test-model"
    assert settings.llm_temperature == 0.2
    assert settings.llm_max_tokens == 900
    assert settings.llm_max_retries == 0
    assert settings.embedding_provider == "fake"
    assert settings.openai_api_key is not None
    assert settings.openai_api_key.get_secret_value() == "nv-test-key"


def test_live_synthesis_settings_openrouter_uses_openrouter_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test-key")

    settings = live_synthesis_settings("openrouter", "some/model:free", env_file=None)

    assert settings.llm_provider == "openrouter"
    assert settings.llm_base_url == "https://openrouter.ai/api/v1"
    assert settings.openrouter_api_key is not None
    assert settings.openrouter_api_key.get_secret_value() == "or-test-key"


def test_live_synthesis_settings_missing_key_raises_clear_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("LLM_BASE_URL", raising=False)

    with pytest.raises(MissingAPIKeyError, match="GEMINI_API_KEY"):
        live_synthesis_settings("gemini", "gemini-test", env_file=None)


def test_live_synthesis_settings_rejects_empty_model() -> None:
    with pytest.raises(ValueError, match="non-empty model"):
        live_synthesis_settings("gemini", "   ", require_key=False, env_file=None)


def test_live_synthesis_settings_custom_reads_base_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_BASE_URL", "https://custom.example/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "custom-key")

    settings = live_synthesis_settings("custom", "custom-model", env_file=None)

    assert settings.llm_base_url == "https://custom.example/v1"
    assert settings.openai_api_key is not None
    assert settings.openai_api_key.get_secret_value() == "custom-key"

    monkeypatch.delenv("LLM_BASE_URL")
    with pytest.raises(ValueError, match="LLM_BASE_URL"):
        live_synthesis_settings("custom", "custom-model", env_file=None)


def test_live_synthesis_settings_dry_run_does_not_require_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    settings = live_synthesis_settings(
        "groq", "openai/gpt-oss-120b", require_key=False, env_file=None
    )

    assert settings.llm_base_url == "https://api.groq.com/openai/v1"
    assert settings.openai_api_key is not None


# ---- cache key & cache file -------------------------------------------------


def test_model_slug_is_filesystem_safe() -> None:
    assert model_slug("deepseek-ai/deepseek-v4.1-flash") == "deepseek-ai_deepseek-v4.1-flash"
    assert model_slug("  ") == "model"


def test_live_cache_key_is_deterministic_and_sensitive_to_all_inputs() -> None:
    base = {
        "model": "gemini-test",
        "prompt_hash": "abc",
        "query": "What governs alpha?",
        "evidence_ids": ["chunk:b", "chunk:a"],
        "temperature": 0.0,
        "max_tokens": 2500,
    }
    key = live_cache_key(**base)

    assert key == live_cache_key(**{**base, "evidence_ids": ["chunk:a", "chunk:b"]})
    assert key != live_cache_key(**{**base, "model": "other-model"})
    assert key != live_cache_key(**{**base, "prompt_hash": "def"})
    assert key != live_cache_key(**{**base, "query": "Other question?"})
    assert key != live_cache_key(**{**base, "evidence_ids": ["chunk:a"]})
    assert key != live_cache_key(**{**base, "temperature": 0.1})
    assert key != live_cache_key(**{**base, "max_tokens": 1000})


def test_prompt_hash_changes_with_prompt_version(monkeypatch: pytest.MonkeyPatch) -> None:
    baseline = prompt_hash()
    assert len(baseline) == 64

    from src.agent import llm as llm_module

    monkeypatch.setattr(llm_module, "SYNTHESIS_PROMPT_VERSION", "synthesis-json-v2")
    assert prompt_hash() != baseline

    monkeypatch.setattr(llm_module, "SYNTHESIS_SYSTEM_PROMPT", "changed prompt")
    assert prompt_hash() != baseline


def test_live_cache_roundtrip_and_atomic_save(tmp_path: Path) -> None:
    cache = make_cache(tmp_path)
    cache.put("key-1", {"query": "q", "claims": [], "confidence": 0.0})

    assert cache.path.exists()
    assert not cache.path.with_suffix(".json.tmp").exists()
    payload = json.loads(cache.path.read_text(encoding="utf-8"))
    assert payload["model"] == "gemini-test"
    assert payload["provider"] == "gemini"
    assert "key-1" in payload["entries"]

    reloaded = make_cache(tmp_path)
    assert reloaded.get("key-1") == {"query": "q", "claims": [], "confidence": 0.0}
    assert reloaded.get("missing") is None


def test_live_cache_metadata_mismatch_starts_fresh(tmp_path: Path) -> None:
    cache = make_cache(tmp_path)
    cache.put("key-1", {"query": "q"})

    other_temperature = make_cache(tmp_path, temperature=0.7)
    assert other_temperature.entries == {}


def test_live_cache_ignores_corrupt_file(tmp_path: Path) -> None:
    cache_path = tmp_path / "cache" / "gemini" / "gemini-test.json"
    cache_path.parent.mkdir(parents=True)
    cache_path.write_text("{not json", encoding="utf-8")

    cache = make_cache(tmp_path)
    assert cache.entries == {}
    cache.put("key-1", {"query": "q"})
    assert json.loads(cache_path.read_text(encoding="utf-8"))["entries"]["key-1"] == {"query": "q"}


# ---- ResumableSynthesis -----------------------------------------------------


def test_resumable_synthesis_caches_and_resumes_without_delegate_call(tmp_path: Path) -> None:
    delegate = CountingSynthesis()
    cache = make_cache(tmp_path)
    synth = ResumableSynthesis(delegate, cache=cache)
    item = evidence()

    first = asyncio.run(synth.synthesize("What links alpha?", [item]))
    assert len(delegate.calls) == 1
    assert synth.new_calls == 1
    assert synth.cache_hits == 0
    assert first.answer == "Alpha is linked."
    assert first.claims[0].citation_ids == [item.evidence_id]

    # A fresh object reading the same cache file resumes without touching the delegate.
    resumed_delegate = CountingSynthesis()
    resumed = ResumableSynthesis(resumed_delegate, cache=make_cache(tmp_path))
    second = asyncio.run(resumed.synthesize("What links alpha?", [item]))

    assert resumed_delegate.calls == []
    assert resumed.new_calls == 0
    assert resumed.cache_hits == 1
    assert second.answer == first.answer
    assert second.claims == first.claims
    assert second.confidence == first.confidence
    assert second.prompt_tokens == 11
    assert second.completion_tokens == 5
    assert second.model == "gemini-test"


def test_resumable_synthesis_preserves_cache_when_delegate_fails(tmp_path: Path) -> None:
    cache = make_cache(tmp_path)
    first_synth = ResumableSynthesis(CountingSynthesis(), cache=cache)
    item = evidence()
    asyncio.run(first_synth.synthesize("first query", [item]))

    failing = ResumableSynthesis(
        CountingSynthesis(error=RuntimeError("boom")), cache=make_cache(tmp_path)
    )
    with pytest.raises(RuntimeError, match="boom"):
        asyncio.run(failing.synthesize("second query", [item]))

    persisted = make_cache(tmp_path)
    assert len(persisted.entries) == 1
    assert failing.new_calls == 0


def test_resumable_synthesis_no_cache_forces_call_and_overwrites_entry(tmp_path: Path) -> None:
    cache = make_cache(tmp_path)
    item = evidence()
    asyncio.run(ResumableSynthesis(CountingSynthesis(), cache=cache).synthesize("q", [item]))

    delegate = CountingSynthesis()
    forced = ResumableSynthesis(delegate, cache=make_cache(tmp_path), use_cache=False)
    asyncio.run(forced.synthesize("q", [item]))

    assert len(delegate.calls) == 1
    assert forced.cache_hits == 0
    assert forced.new_calls == 1
    assert len(make_cache(tmp_path).entries) == 1


def test_resumable_synthesis_enforces_hard_call_cap_but_allows_cache_hits(
    tmp_path: Path,
) -> None:
    delegate = CountingSynthesis()
    cache = make_cache(tmp_path)
    synth = ResumableSynthesis(delegate, cache=cache, max_new_calls=1)
    item = evidence()
    other = evidence("chunk:22222222-2222-2222-2222-222222222222")

    asyncio.run(synth.synthesize("q1", [item]))
    asyncio.run(synth.synthesize("q1", [item]))  # cache hit still allowed at the cap
    with pytest.raises(CallCapReached):
        asyncio.run(synth.synthesize("q2", [other]))

    assert len(delegate.calls) == 1
    assert synth.cache_hits == 1
    assert synth.new_calls == 1


def test_resumable_synthesis_tracks_per_case_cache_hits(tmp_path: Path) -> None:
    cache = make_cache(tmp_path)
    item = evidence()
    asyncio.run(ResumableSynthesis(CountingSynthesis(), cache=cache).synthesize("q", [item]))

    synth = ResumableSynthesis(CountingSynthesis(), cache=make_cache(tmp_path))
    synth.begin_case()
    asyncio.run(synth.synthesize("q", [item]))
    assert synth.case_had_cache_hit
    assert not synth.case_had_live_call
    assert synth.case_cache_hit_ms >= 0.0

    synth.begin_case()
    asyncio.run(synth.synthesize("new query", [item]))
    assert not synth.case_had_cache_hit
    assert synth.case_had_live_call


# ---- runner helpers ---------------------------------------------------------


def test_default_out_path_and_modes() -> None:
    out = runner.default_out_path("supply_chain", "gemini", "gemini-3.5-flash-lite")
    assert out.name == "supply_chain__gemini__gemini-3.5-flash-lite.json"
    assert runner.resolve_modes("both") == ("HYBRID_GRAPH", "VECTOR_ONLY")
    assert runner.resolve_modes("hybrid") == ("HYBRID_GRAPH",)
    assert runner.resolve_modes("vector") == ("VECTOR_ONLY",)


def test_error_classification_and_retry_after() -> None:
    assert runner._classify_error(ValueError("could not parse synthesis output")) == "transient"
    assert runner._classify_error(ValueError("something else")) == "fatal"

    class DummyResponse:
        def __init__(self) -> None:
            self.headers = {"retry-after": "30"}

    class DummyError(Exception):
        response = DummyResponse()

    assert runner._retry_after_seconds(DummyError()) == 30.0
    assert runner.retry_delay_seconds(DummyError(), 1, rng=lambda: 0.0) == 30.0
    assert runner.retry_delay_seconds(RuntimeError("x"), 2, rng=lambda: 1.0) == 10.0
    assert runner.retry_delay_seconds(RuntimeError("x"), 10, rng=lambda: 1.0) == 60.0


def test_cli_list_presets_and_config_errors(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    assert runner.main(["--list-presets"]) == 0
    assert "GEMINI_API_KEY" in capsys.readouterr().out

    assert runner.main(["--suite", "acme", "--provider", "nope", "--model", "x"]) == 2
    assert "unknown provider" in capsys.readouterr().err

    monkeypatch.setenv("GEMINI_API_KEY", "")
    assert runner.main(["--suite", "acme", "--provider", "gemini", "--model", "x"]) == 2
    assert "GEMINI_API_KEY" in capsys.readouterr().err

    with pytest.raises(SystemExit) as exc_info:
        runner.main(["--suite", "acme", "--provider", "gemini"])
    assert exc_info.value.code == 2
