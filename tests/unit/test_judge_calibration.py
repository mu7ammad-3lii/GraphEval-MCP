"""Unit tests for the independent-judge calibration protocol and runner."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from evals.config import PROJECT_ROOT
from evals.judge_calibration import (
    DEFAULT_MANIFEST_PATH,
    JudgeCache,
    JudgeCalibrationReport,
    JudgeVerdict,
    agreement_stats,
    build_items,
    build_judge_prompt,
    build_report,
    collect_disagreements,
    deterministic_verdicts,
    load_manifest,
    parse_judge_verdicts,
    prompt_hash,
    resolve_judge_provider,
)
from scripts.run_judge_calibration import run_calibration

LIVE_DIR = PROJECT_ROOT / "evals" / "results" / "live"


def _verdict(
    case_id: str,
    *,
    facts: list[str],
    deterministic: list[int],
    judge: list[int],
    suite: str = "vault",
    generator: str = "gemini",
    judge_provider: str = "nvidia",
) -> JudgeVerdict:
    return JudgeVerdict(
        suite=suite,
        case_id=case_id,
        category="single_hop",
        generator_provider=generator,
        generator_model="generator-model",
        judge_provider=judge_provider,
        judge_model="judge-model",
        query="question?",
        answer="answer",
        required_facts=facts,
        deterministic_verdicts=deterministic,
        judge_verdicts=judge,
    )


def test_frozen_manifest_builds_balanced_60_item_sample() -> None:
    manifest = load_manifest(DEFAULT_MANIFEST_PATH)
    assert set(manifest.suites) == {"vault", "supply_chain"}
    assert manifest.generators == {
        "gemini": "gemini-3.1-flash-lite",
        "nvidia": "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning",
        "groq": "openai/gpt-oss-120b",
    }
    for suite, entries in manifest.suites.items():
        assert len(entries) == 10, suite
        assert len({entry.case_id for entry in entries}) == 10
        assert [entry.groq_judge for entry in entries].count("gemini") == 5
        assert [entry.groq_judge for entry in entries].count("nvidia") == 5

    items = build_items(manifest, live_dir=LIVE_DIR)
    assert len(items) == 60
    assert {item.suite for item in items} == {"vault", "supply_chain"}
    assert {item.generator_provider for item in items} == {"gemini", "nvidia", "groq"}
    assert all(item.judge_provider != item.generator_provider for item in items)
    assert all(item.required_facts for item in items)
    assert sum(1 for item in items if item.judge_provider == "gemini") == 30
    assert sum(1 for item in items if item.judge_provider == "nvidia") == 30
    # Every vault item has at least one fact; supply-chain items are stratified.
    vault_categories = [
        item.category
        for item in items
        if item.suite == "vault" and item.generator_provider == "gemini"
    ]
    assert vault_categories.count("multi_hop") == 5
    assert vault_categories.count("single_hop") == 4
    assert vault_categories.count("ambiguous") == 1
    supply_categories = [
        item.category
        for item in items
        if item.suite == "supply_chain" and item.generator_provider == "gemini"
    ]
    assert supply_categories.count("multi_hop") == 4
    assert supply_categories.count("ambiguous") == 2
    assert supply_categories.count("single_hop") == 4
    assert len(prompt_hash()) == 64


def test_resolve_judge_provider_is_cross_provider() -> None:
    manifest = load_manifest(DEFAULT_MANIFEST_PATH)
    entry = manifest.suites["vault"][0]
    assert resolve_judge_provider("gemini", entry) == "nvidia"
    assert resolve_judge_provider("nvidia", entry) == "gemini"
    assert resolve_judge_provider("groq", entry) == entry.groq_judge
    with pytest.raises(ValueError, match="unsupported generator"):
        resolve_judge_provider("other", entry)


def test_judge_prompt_and_parsing() -> None:
    prompt = build_judge_prompt("What changed?", "It changed.", ["2022-05-03", "Known"])
    assert "1. 2022-05-03" in prompt
    assert "2. Known" in prompt
    assert "What changed?" in prompt

    assert parse_judge_verdicts('{"verdicts": [1, 0]}', 2) == [1, 0]
    assert parse_judge_verdicts('Here you go:\n```json\n{"verdicts": [0, 1]}\n```', 2) == [
        0,
        1,
    ]
    with pytest.raises(ValueError, match="expected 2 verdicts"):
        parse_judge_verdicts('{"verdicts": [1]}', 2)
    with pytest.raises(ValueError, match="0 or 1"):
        parse_judge_verdicts('{"verdicts": [true, 1]}', 2)
    with pytest.raises(ValueError, match="0 or 1"):
        parse_judge_verdicts('{"verdicts": [2, 1]}', 2)
    with pytest.raises(ValueError, match="at least one"):
        parse_judge_verdicts('{"verdicts": []}', 0)


def test_deterministic_verdicts_match_lexical_rule() -> None:
    answer = "The CVE-2022-22965 is listed as Known."
    assert deterministic_verdicts(answer, ["CVE-2022-22965", "known", "2022-05-03"]) == [1, 1, 0]


def test_agreement_stats_and_disagreements() -> None:
    cases = [
        _verdict("c1", facts=["a", "b"], deterministic=[1, 0], judge=[1, 1]),
        _verdict("c2", facts=["c"], deterministic=[1], judge=[0]),
    ]
    stats = agreement_stats(cases)
    assert stats.cases == 2
    assert stats.facts == 3
    assert stats.fact_agreement == pytest.approx(1 / 3)
    assert stats.case_coverage_exact == pytest.approx(0.0)
    assert stats.case_vector_exact == pytest.approx(0.0)
    assert stats.deterministic_coverage_mean == pytest.approx(0.75)
    assert stats.judge_coverage_mean == pytest.approx(0.5)
    assert stats.mean_delta == pytest.approx(-0.25)
    assert stats.deterministic_only == 1
    assert stats.judge_only == 1
    assert stats.cohen_kappa == pytest.approx(-0.5)

    total, sample = collect_disagreements(cases)
    assert total == 2
    assert [(item.case_id, item.fact_index, item.fact) for item in sample] == [
        ("c1", 1, "b"),
        ("c2", 0, "c"),
    ]
    assert sample[0].deterministic == 0 and sample[0].judge == 1
    assert sample[1].deterministic == 1 and sample[1].judge == 0

    perfect = agreement_stats([_verdict("ok", facts=["a"], deterministic=[1], judge=[1])])
    assert perfect.fact_agreement == 1.0
    assert perfect.cohen_kappa == 1.0


def test_cache_persists_entries_and_call_budget(tmp_path: Path) -> None:
    manifest = load_manifest(DEFAULT_MANIFEST_PATH)
    items = build_items(manifest, live_dir=LIVE_DIR)
    cache_path = tmp_path / "cache.json"
    cache = JudgeCache(cache_path)
    item = items[0]
    key = cache.entry_key(item=item, prompt_digest=prompt_hash())
    assert cache.get(key) is None
    cache.record_call()
    cache.put(
        key, [1] * len(item.required_facts), provider=item.judge_provider, model=item.judge_model
    )
    assert cache.calls_used == 1

    reloaded = JudgeCache(cache_path)
    assert reloaded.calls_used == 1
    assert reloaded.get(key) == [1] * len(item.required_facts)
    other_key = reloaded.entry_key(item=items[1], prompt_digest=prompt_hash())
    assert other_key != key


class FakeJudgeTransport:
    """Returns 1 for every fact, derived from the numbered prompt."""

    def __init__(self, *, fail_first: bool = False) -> None:
        self.calls = 0
        self.fail_first = fail_first

    def complete(self, *, provider: str, model: str, system: str, user: str) -> str:
        self.calls += 1
        if self.fail_first and self.calls == 1:
            raise ValueError("simulated parse failure")
        facts_section = user.split("Required facts:\n", 1)[1]
        count = len(re.findall(r"^\d+\. ", facts_section, flags=re.MULTILINE))
        return json.dumps({"verdicts": [1] * count})


def test_runner_budget_resume_and_report(tmp_path: Path) -> None:
    cache_path = tmp_path / "cache.json"
    out_path = tmp_path / "calibration.json"
    transport = FakeJudgeTransport()

    first = run_calibration(
        cache_path=cache_path,
        out_path=out_path,
        max_calls=5,
        delay=0.0,
        retries=1,
        transport=transport,
        sleep=lambda _seconds: None,
    )
    assert first == 3
    assert not out_path.exists()
    partial_cache = JudgeCache(cache_path)
    assert partial_cache.calls_used == 5
    assert len(partial_cache.entries) == 5
    assert transport.calls == 5

    second = run_calibration(
        cache_path=cache_path,
        out_path=out_path,
        max_calls=75,
        delay=0.0,
        retries=1,
        transport=transport,
        sleep=lambda _seconds: None,
    )
    assert second == 0
    final_cache = JudgeCache(cache_path)
    # Identical judge prompts (same answer text) share one cached verdict.
    assert transport.calls == final_cache.calls_used <= 60
    assert len(final_cache.entries) == final_cache.calls_used

    report = JudgeCalibrationReport.model_validate_json(out_path.read_text(encoding="utf-8"))
    assert report.metadata["status"] == "complete"
    assert report.metadata["calls_used"] == final_cache.calls_used
    assert report.metadata["max_calls"] == 75
    assert report.metadata["new_calls"] == final_cache.calls_used - 5
    assert report.metadata["prompt_hash"] == prompt_hash()
    assert report.metadata["ci_gate"] is False
    assert len(report.cases) == 60
    assert report.agreement.cases == 60
    assert set(report.by_generator) == {"gemini", "groq", "nvidia"}
    assert set(report.by_suite) == {"supply_chain", "vault"}
    assert all(case.judge_provider != case.generator_provider for case in report.cases)


def test_runner_respects_hard_cap_and_never_overwrites_on_failure(tmp_path: Path) -> None:
    cache_path = tmp_path / "cache.json"
    out_path = tmp_path / "calibration.json"
    cache = JudgeCache(cache_path)
    cache.calls_used = 75
    cache.save()
    result = run_calibration(
        cache_path=cache_path,
        out_path=out_path,
        max_calls=75,
        delay=0.0,
        retries=1,
        transport=FakeJudgeTransport(),
        sleep=lambda _seconds: None,
    )
    assert result == 3
    assert not out_path.exists()


def test_build_report_is_sorted_and_auditable() -> None:
    cases = [
        _verdict("b", facts=["x"], deterministic=[1], judge=[1], suite="vault"),
        _verdict("a", facts=["y"], deterministic=[0], judge=[1], suite="supply_chain"),
    ]
    manifest = load_manifest(DEFAULT_MANIFEST_PATH)
    report = build_report(
        cases,
        calls_used=2,
        new_calls=2,
        max_calls=75,
        manifest=manifest,
        manifest_path=DEFAULT_MANIFEST_PATH,
    )
    assert [case.suite for case in report.cases] == ["supply_chain", "vault"]
    assert report.disagreement_total == 1
    assert report.disagreements[0].fact == "y"
    assert report.agreement.facts == 2
    assert report.metadata["manifest"] == "evals/judge_calibration_sample.json"


JUDGE_REPORT_PATH = PROJECT_ROOT / "evals" / "results" / "judge_calibration.json"
_SECRET_PATTERNS = (
    re.compile(r"nvapi-[A-Za-z0-9_-]{8,}"),
    re.compile(r"gsk_[A-Za-z0-9]{8,}"),
    re.compile(r"AIza[0-9A-Za-z_-]{20,}"),
    re.compile(r"sk-[A-Za-z0-9]{20,}"),
)


def test_committed_judge_report_is_complete_balanced_and_within_budget() -> None:
    assert JUDGE_REPORT_PATH.is_file()
    raw = JUDGE_REPORT_PATH.read_text(encoding="utf-8")
    for pattern in _SECRET_PATTERNS:
        assert pattern.search(raw) is None, "secret-like string in judge_calibration.json"
    report = JudgeCalibrationReport.model_validate_json(raw)
    metadata = report.metadata
    assert metadata["gate"] == "judge_calibration"
    assert metadata["status"] == "complete"
    assert metadata["ci_gate"] is False
    assert metadata["max_calls"] == 75
    assert isinstance(metadata["calls_used"], int)
    assert 1 <= metadata["calls_used"] <= 75
    assert metadata["planned_cases"] == 60
    assert metadata["completed_cases"] == 60
    assert metadata["prompt_hash"] == prompt_hash()
    assert metadata["manifest"] == "evals/judge_calibration_sample.json"
    assert len(report.cases) == 60

    manifest = load_manifest(DEFAULT_MANIFEST_PATH)
    expected_ids = {
        (suite, entry.case_id) for suite, entries in manifest.suites.items() for entry in entries
    }
    observed_ids = {(case.suite, case.case_id) for case in report.cases}
    assert observed_ids == expected_ids
    assert len(report.cases) == 60
    observed_answers = {
        (case.suite, case.case_id, case.generator_provider) for case in report.cases
    }
    assert len(observed_answers) == 60

    for case in report.cases:
        assert case.judge_provider != case.generator_provider
        assert len(case.judge_verdicts) == len(case.required_facts)
        assert len(case.deterministic_verdicts) == len(case.required_facts)
        assert case.deterministic_verdicts == deterministic_verdicts(
            case.answer, case.required_facts
        )
        assert case.judge_model == manifest.judges[case.judge_provider]
        assert case.generator_model == manifest.generators[case.generator_provider]

    for suite in manifest.suites:
        suite_cases = [case for case in report.cases if case.suite == suite]
        for generator in manifest.generators:
            generated = [case for case in suite_cases if case.generator_provider == generator]
            assert len(generated) == 10
    assert sum(1 for case in report.cases if case.judge_provider == "gemini") == 30
    assert sum(1 for case in report.cases if case.judge_provider == "nvidia") == 30

    assert report.agreement == agreement_stats(report.cases)
    assert set(report.by_generator) == {"gemini", "groq", "nvidia"}
    assert set(report.by_suite) == {"supply_chain", "vault"}
    for generator, stats in report.by_generator.items():
        assert stats == agreement_stats(
            [case for case in report.cases if case.generator_provider == generator]
        )
    total, sample = collect_disagreements(report.cases)
    assert report.disagreement_total == total
    assert report.disagreements == sample


def test_readme_and_docs_document_judge_calibration() -> None:
    readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    assert (
        "### Independent judge calibration (required-fact audit, 2026-12-28, not a CI gate)"
        in readme
    )
    assert "| Overall | 60 | 105 | 0.933 | 0.762 | 0.839 | 0.886 | +0.047 | 7 |" in readme
    assert "All 7 factual disagreements were **judge-only**" in readme
    evaluation = (PROJECT_ROOT / "docs" / "evaluation.md").read_text(encoding="utf-8")
    assert "## Independent judge calibration (not a CI gate)" in evaluation
    assert "evals/results/judge_calibration.json" in evaluation
    assert "make judge-calibration-dry" in evaluation
    site = (PROJECT_ROOT / "docs" / "index.html").read_text(encoding="utf-8")
    assert "60-answer cross-provider judge audit" in site
    assert "Cohen&rsquo;s &kappa; 0.762" in site
