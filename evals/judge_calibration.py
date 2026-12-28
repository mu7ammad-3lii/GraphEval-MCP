"""Independent LLM-judge calibration for required-fact coverage.

A small pre-frozen sample of live ``HYBRID_GRAPH`` answers is re-scored by a
different provider on binary required-fact satisfaction and compared with the
deterministic lexical check. This is a calibration audit, not a CI gate.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from typing import Literal, Protocol

from openai import OpenAI
from pydantic import BaseModel, ConfigDict

from evals.config import PROJECT_ROOT
from evals.models import EvalCategory, GoldenCase

DEFAULT_MANIFEST_PATH = PROJECT_ROOT / "evals" / "judge_calibration_sample.json"
DEFAULT_REPORT_PATH = PROJECT_ROOT / "evals" / "results" / "judge_calibration.json"
DEFAULT_CACHE_PATH = PROJECT_ROOT / "evals" / "results" / "judge_cache" / "cache.json"
DEFAULT_MAX_CALLS = 75
DEFAULT_DISAGREEMENT_LIMIT = 30

JudgeSlug = Literal["gemini", "nvidia"]

JUDGE_SYSTEM_PROMPT = (
    "You are an independent evaluator for a retrieval-augmented QA benchmark. "
    "You receive a question, a candidate answer, and a numbered list of required facts. "
    "For each required fact decide independently whether the candidate answer semantically "
    "conveys that fact: a clear paraphrase or equivalent wording counts, while a missing, "
    "contradicted, or only vaguely implied fact does not. Exact identifiers, versions, "
    "dates, and numbers must match. "
    'Return only a JSON object of the form {"verdicts": [0, 1, ...]} with exactly one '
    "integer (1 = satisfied, 0 = not satisfied) per required fact, in order."
)
JUDGE_PROMPT_VERSION = "v1"


class JudgeManifestCase(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str
    groq_judge: JudgeSlug


class JudgeManifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    description: str = ""
    hybrid_mode: str = "HYBRID_GRAPH"
    generators: dict[str, str]
    judges: dict[str, str]
    suites: dict[str, list[JudgeManifestCase]]


class CalibrationItem(BaseModel):
    """One sampled live answer with its frozen judge assignment."""

    model_config = ConfigDict(extra="forbid")

    suite: str
    case_id: str
    category: EvalCategory
    generator_provider: str
    generator_model: str
    judge_provider: str
    judge_model: str
    query: str
    answer: str
    required_facts: list[str]
    deterministic_verdicts: list[int]


class JudgeVerdict(BaseModel):
    """One judged answer with both deterministic and LLM verdicts."""

    model_config = ConfigDict(extra="forbid")

    suite: str
    case_id: str
    category: EvalCategory
    generator_provider: str
    generator_model: str
    judge_provider: str
    judge_model: str
    query: str
    answer: str
    required_facts: list[str]
    deterministic_verdicts: list[int]
    judge_verdicts: list[int]

    @property
    def deterministic_coverage(self) -> float:
        return mean(self.deterministic_verdicts) if self.deterministic_verdicts else 0.0

    @property
    def judge_coverage(self) -> float:
        return mean(self.judge_verdicts) if self.judge_verdicts else 0.0


class JudgeAgreement(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cases: int
    facts: int
    fact_agreement: float
    case_coverage_exact: float
    case_vector_exact: float
    cohen_kappa: float
    deterministic_coverage_mean: float
    judge_coverage_mean: float
    mean_delta: float
    deterministic_only: int
    judge_only: int


class JudgeDisagreement(BaseModel):
    model_config = ConfigDict(extra="forbid")

    suite: str
    case_id: str
    generator_provider: str
    generator_model: str
    judge_provider: str
    judge_model: str
    fact_index: int
    fact: str
    deterministic: int
    judge: int


class JudgeCalibrationReport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: int = 1
    generated_at: str
    metadata: dict[str, object]
    agreement: JudgeAgreement
    by_generator: dict[str, JudgeAgreement]
    by_suite: dict[str, JudgeAgreement]
    disagreement_total: int
    disagreements: list[JudgeDisagreement]
    cases: list[JudgeVerdict]


class JudgeTransport(Protocol):
    """Minimal transport interface for testable judge calls."""

    def complete(self, *, provider: str, model: str, system: str, user: str) -> str: ...


def prompt_hash() -> str:
    """Hash the system prompt, template version, and user template."""
    payload = f"{JUDGE_SYSTEM_PROMPT}\n{JUDGE_PROMPT_VERSION}\n{JUDGE_USER_TEMPLATE}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


JUDGE_USER_TEMPLATE = """Question: {query}

Candidate answer:
{answer}

Required facts:
{facts}

Return only the JSON object with "verdicts", one integer per required fact in order."""


def build_judge_prompt(query: str, answer: str, required_facts: Sequence[str]) -> str:
    facts = "\n".join(f"{index}. {fact}" for index, fact in enumerate(required_facts, start=1))
    return JUDGE_USER_TEMPLATE.format(query=query, answer=answer, facts=facts)


def deterministic_verdicts(answer: str, required_facts: Sequence[str]) -> list[int]:
    """Reproduce the harness's lexical required-fact check per fact."""
    lowered = answer.lower()
    return [1 if fact.lower() in lowered else 0 for fact in required_facts]


def parse_judge_verdicts(content: str, fact_count: int) -> list[int]:
    """Parse and validate the judge's JSON verdict list."""
    from src.agent.llm import extract_json

    if fact_count <= 0:
        raise ValueError("judge prompt requires at least one required fact")
    payload = extract_json(content)
    raw = payload.get("verdicts")
    if not isinstance(raw, list):
        raise ValueError("judge response missing verdicts list")
    if len(raw) != fact_count:
        raise ValueError(f"expected {fact_count} verdicts, got {len(raw)}")
    verdicts: list[int] = []
    for value in raw:
        if isinstance(value, bool) or value not in (0, 1):
            raise ValueError(f"judge verdict must be 0 or 1, got {value!r}")
        verdicts.append(int(value))
    return verdicts


def load_manifest(path: Path = DEFAULT_MANIFEST_PATH) -> JudgeManifest:
    return JudgeManifest.model_validate_json(path.read_text(encoding="utf-8"))


def resolve_judge_provider(generator: str, entry: JudgeManifestCase) -> str:
    """Cross-provider assignment plus the pre-frozen Groq split."""
    if generator == "gemini":
        return "nvidia"
    if generator == "nvidia":
        return "gemini"
    if generator == "groq":
        return entry.groq_judge
    raise ValueError(f"unsupported generator provider: {generator!r}")


def _load_report_cases(
    live_dir: Path, suite: str, provider: str, model: str, *, hybrid_mode: str
) -> dict[str, dict[str, object]]:
    from evals.live_cache import model_slug

    path = live_dir / f"{suite}__{provider}__{model_slug(model)}.json"
    if not path.exists():
        raise FileNotFoundError(f"live report not found: {path}")
    payload: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"live report is not an object: {path}")
    metadata = payload.get("metadata")
    if not isinstance(metadata, dict):
        raise ValueError(f"live report missing metadata: {path}")
    if metadata.get("status") != "complete" or metadata.get("remaining_calls") != 0:
        raise ValueError(f"live report is not complete: {path}")
    if metadata.get("suite") != suite or metadata.get("provider") != provider:
        raise ValueError(f"live report metadata mismatch: {path}")
    if metadata.get("model") != model:
        raise ValueError(f"live report model mismatch: {path}")
    raw_cases = payload.get("cases")
    if not isinstance(raw_cases, list):
        raise ValueError(f"live report missing cases: {path}")
    selected: dict[str, dict[str, object]] = {}
    for case in raw_cases:
        if not isinstance(case, dict):
            raise ValueError(f"malformed case in {path}")
        if case.get("mode") != hybrid_mode:
            continue
        case_id = case.get("case_id")
        if not isinstance(case_id, str):
            raise ValueError(f"case missing case_id in {path}")
        if case.get("error") is not None:
            raise ValueError(f"live case {case_id!r} has an error in {path}")
        selected[case_id] = case
    return selected


def _load_golden_cases(suite: str) -> dict[str, GoldenCase]:
    from evals.config import suite_paths
    from evals.corpus import load_golden

    golden = load_golden(suite_paths(suite).golden_path)
    return {case.id: case for case in golden.cases}


def build_items(
    manifest: JudgeManifest,
    *,
    live_dir: Path,
) -> list[CalibrationItem]:
    """Build deterministic 60-item calibration sample from frozen manifest + live reports."""
    items: list[CalibrationItem] = []
    required_generators = ("gemini", "nvidia", "groq")
    for suite, entries in manifest.suites.items():
        golden_cases = _load_golden_cases(suite)
        reports = {
            generator: _load_report_cases(
                live_dir,
                suite,
                generator,
                manifest.generators[generator],
                hybrid_mode=manifest.hybrid_mode,
            )
            for generator in required_generators
        }
        for entry in entries:
            case = golden_cases.get(entry.case_id)
            if case is None:
                raise ValueError(f"unknown golden case {entry.case_id!r} in suite {suite!r}")
            if not case.answerable or case.category == "governance":
                raise ValueError(f"sample case {suite}/{entry.case_id} is not answerable")
            required_facts = list(case.required_facts)
            if not required_facts:
                raise ValueError(f"sample case {suite}/{entry.case_id} has no required facts")
            for generator in required_generators:
                reported = reports[generator].get(entry.case_id)
                if reported is None:
                    raise ValueError(
                        f"live report {suite}/{generator} missing case {entry.case_id!r}"
                    )
                answer = reported.get("answer")
                if not isinstance(answer, str):
                    raise ValueError("live case missing answer text")
                verdicts = deterministic_verdicts(answer, required_facts)
                expected_coverage = sum(verdicts) / len(verdicts)
                stored_coverage = reported.get("required_fact_coverage")
                if not isinstance(stored_coverage, (int, float)):
                    raise ValueError("live case missing required_fact_coverage")
                if abs(expected_coverage - float(stored_coverage)) > 1e-9:
                    raise ValueError(
                        f"deterministic coverage mismatch for {suite}/{entry.case_id}/{generator}"
                    )
                judge_provider = resolve_judge_provider(generator, entry)
                if judge_provider == generator:
                    raise ValueError("judge provider must differ from generator")
                if judge_provider not in manifest.judges:
                    raise ValueError(f"no judge model configured for provider {judge_provider!r}")
                items.append(
                    CalibrationItem(
                        suite=suite,
                        case_id=entry.case_id,
                        category=case.category,
                        generator_provider=generator,
                        generator_model=manifest.generators[generator],
                        judge_provider=judge_provider,
                        judge_model=manifest.judges[judge_provider],
                        query=case.query,
                        answer=answer,
                        required_facts=required_facts,
                        deterministic_verdicts=verdicts,
                    )
                )
    return items


def agreement_stats(cases: Sequence[JudgeVerdict]) -> JudgeAgreement:
    """Compute binary per-fact agreement, coverage agreement, and Cohen's kappa."""
    deterministic: list[int] = []
    judged: list[int] = []
    fact_agreement_values: list[int] = []
    coverage_exact: list[int] = []
    vector_exact: list[int] = []
    deterministic_only = 0
    judge_only = 0
    for case in cases:
        if len(case.deterministic_verdicts) != len(case.judge_verdicts):
            raise ValueError(f"verdict length mismatch in {case.suite}/{case.case_id}")
        coverage_exact.append(int(sum(case.deterministic_verdicts) == sum(case.judge_verdicts)))
        vector_exact.append(int(case.deterministic_verdicts == case.judge_verdicts))
        for det, judge in zip(case.deterministic_verdicts, case.judge_verdicts, strict=True):
            deterministic.append(det)
            judged.append(judge)
            fact_agreement_values.append(int(det == judge))
            if det == 1 and judge == 0:
                deterministic_only += 1
            if det == 0 and judge == 1:
                judge_only += 1
    facts = len(deterministic)
    if not cases or facts == 0:
        return JudgeAgreement(
            cases=len(cases),
            facts=facts,
            fact_agreement=0.0,
            case_coverage_exact=0.0,
            case_vector_exact=0.0,
            cohen_kappa=0.0,
            deterministic_coverage_mean=0.0,
            judge_coverage_mean=0.0,
            mean_delta=0.0,
            deterministic_only=deterministic_only,
            judge_only=judge_only,
        )
    agreement_observed = mean(fact_agreement_values)
    det_positive = mean(deterministic)
    judge_positive = mean(judged)
    expected_agreement = det_positive * judge_positive + (1.0 - det_positive) * (
        1.0 - judge_positive
    )
    if expected_agreement >= 1.0:
        kappa = 1.0 if agreement_observed >= 1.0 else 0.0
    else:
        kappa = (agreement_observed - expected_agreement) / (1.0 - expected_agreement)
    det_coverage = [case.deterministic_coverage for case in cases]
    judge_coverage = [case.judge_coverage for case in cases]
    return JudgeAgreement(
        cases=len(cases),
        facts=facts,
        fact_agreement=agreement_observed,
        case_coverage_exact=mean(coverage_exact),
        case_vector_exact=mean(vector_exact),
        cohen_kappa=kappa,
        deterministic_coverage_mean=mean(det_coverage),
        judge_coverage_mean=mean(judge_coverage),
        mean_delta=mean(judge_coverage) - mean(det_coverage),
        deterministic_only=deterministic_only,
        judge_only=judge_only,
    )


def collect_disagreements(
    cases: Sequence[JudgeVerdict], *, limit: int = DEFAULT_DISAGREEMENT_LIMIT
) -> tuple[int, list[JudgeDisagreement]]:
    disagreements: list[JudgeDisagreement] = []
    for case in cases:
        for index, (fact, det, judge) in enumerate(
            zip(
                case.required_facts,
                case.deterministic_verdicts,
                case.judge_verdicts,
                strict=True,
            )
        ):
            if det == judge:
                continue
            disagreements.append(
                JudgeDisagreement(
                    suite=case.suite,
                    case_id=case.case_id,
                    generator_provider=case.generator_provider,
                    generator_model=case.generator_model,
                    judge_provider=case.judge_provider,
                    judge_model=case.judge_model,
                    fact_index=index,
                    fact=fact,
                    deterministic=det,
                    judge=judge,
                )
            )
    disagreements.sort(
        key=lambda item: (
            item.suite,
            item.case_id,
            item.generator_provider,
            item.fact_index,
        )
    )
    return len(disagreements), disagreements[:limit]


def build_report(
    cases: Sequence[JudgeVerdict],
    *,
    calls_used: int,
    new_calls: int,
    max_calls: int,
    manifest: JudgeManifest,
    manifest_path: Path,
    disagreement_limit: int = DEFAULT_DISAGREEMENT_LIMIT,
) -> JudgeCalibrationReport:
    ordered = sorted(
        cases,
        key=lambda case: (case.suite, case.case_id, case.generator_provider),
    )
    generators = sorted({case.generator_provider for case in ordered})
    suites = sorted({case.suite for case in ordered})
    total_disagreements, sample = collect_disagreements(ordered, limit=disagreement_limit)
    metadata: dict[str, object] = {
        "gate": "judge_calibration",
        "status": "complete",
        "source": "live_synthesis_hybrid_graph_answers",
        "hybrid_mode": manifest.hybrid_mode,
        "prompt_hash": prompt_hash(),
        "prompt_version": JUDGE_PROMPT_VERSION,
        "manifest": str(manifest_path.relative_to(PROJECT_ROOT)),
        "generators": dict(manifest.generators),
        "judges": dict(manifest.judges),
        "temperature": 0.0,
        "max_calls": max_calls,
        "calls_used": calls_used,
        "new_calls": new_calls,
        "planned_cases": len(ordered),
        "completed_cases": len(ordered),
        "ci_gate": False,
    }
    return JudgeCalibrationReport(
        generated_at=datetime.now(UTC).isoformat(timespec="seconds"),
        metadata=metadata,
        agreement=agreement_stats(ordered),
        by_generator={
            generator: agreement_stats(
                [case for case in ordered if case.generator_provider == generator]
            )
            for generator in generators
        },
        by_suite={
            suite: agreement_stats([case for case in ordered if case.suite == suite])
            for suite in suites
        },
        disagreement_total=total_disagreements,
        disagreements=sample,
        cases=list(ordered),
    )


class JudgeCache:
    """Resumable per-call verdict cache plus a persistent API-call budget ledger."""

    SCHEMA_VERSION = 1

    def __init__(self, path: Path = DEFAULT_CACHE_PATH) -> None:
        self.path = path
        self.calls_used = 0
        self.entries: dict[str, dict[str, object]] = {}
        self._load()

    def _load(self) -> None:
        if not self.path.exists():
            return
        payload: object = json.loads(self.path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("judge cache must be a JSON object")
        if payload.get("schema_version") != self.SCHEMA_VERSION:
            raise ValueError("unsupported judge cache schema version")
        calls = payload.get("calls_used")
        entries = payload.get("entries")
        if not isinstance(calls, int) or isinstance(calls, bool) or calls < 0:
            raise ValueError("judge cache calls_used must be a non-negative integer")
        if not isinstance(entries, dict):
            raise ValueError("judge cache entries must be an object")
        self.calls_used = calls
        self.entries = {
            str(key): dict(value) for key, value in entries.items() if isinstance(value, dict)
        }

    def entry_key(self, *, item: CalibrationItem, prompt_digest: str) -> str:
        raw = json.dumps(
            [
                item.judge_provider,
                item.judge_model,
                prompt_digest,
                item.suite,
                item.case_id,
                item.query,
                item.answer,
                item.required_facts,
            ],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def get(self, key: str) -> list[int] | None:
        entry = self.entries.get(key)
        if entry is None:
            return None
        verdicts = entry.get("verdicts")
        if not isinstance(verdicts, list):
            return None
        return [int(value) for value in verdicts]

    def put(self, key: str, verdicts: Sequence[int], *, provider: str, model: str) -> None:
        self.entries[key] = {
            "verdicts": [int(value) for value in verdicts],
            "provider": provider,
            "model": model,
            "recorded_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        self.save()

    def record_call(self) -> None:
        """Count one attempted judge API request before it is sent."""
        self.calls_used += 1
        self.save()

    def save(self) -> None:
        payload: dict[str, object] = {
            "schema_version": self.SCHEMA_VERSION,
            "calls_used": self.calls_used,
            "entries": self.entries,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(f"{self.path.suffix}.tmp")
        temporary.write_text(
            json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        temporary.replace(self.path)


class OpenAIChatJudge:
    """OpenAI-compatible judge transport using the existing free-tier provider presets."""

    def __init__(self, *, timeout_seconds: float = 90.0, max_tokens: int = 2500) -> None:
        self._timeout = timeout_seconds
        self._max_tokens = max_tokens
        self._clients: dict[tuple[str, str], OpenAI] = {}

    def _client(self, provider: str, model: str) -> tuple[OpenAI, str]:
        from evals.config import live_synthesis_settings

        cache_key = (provider, model)
        cached = self._clients.get(cache_key)
        if cached is not None:
            return cached, model
        settings = live_synthesis_settings(
            provider,
            model,
            temperature=0.0,
            max_tokens=self._max_tokens,
            require_key=True,
        )
        secret = settings.openai_api_key
        api_key = secret.get_secret_value() if secret is not None else ""
        base_url = settings.llm_base_url or ""
        client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=self._timeout,
            max_retries=0,
        )
        self._clients[cache_key] = client
        return client, model

    def complete(self, *, provider: str, model: str, system: str, user: str) -> str:
        client, resolved_model = self._client(provider, model)
        response = client.chat.completions.create(
            model=resolved_model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0.0,
            max_tokens=self._max_tokens,
        )
        choices = response.choices
        if not choices:
            raise ValueError("judge response has no choices")
        content = choices[0].message.content
        if not isinstance(content, str) or not content.strip():
            raise ValueError("judge response content is empty")
        return content
