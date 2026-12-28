"""Resumable live benchmark runner for free-tier OpenAI-compatible providers.

Runs the hybrid/vector evaluation suites with live synthesis, reusing the
committed embedding caches (no embedding API calls) and caching each model
response on disk so quota-limited runs can stop and resume across days.
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import random
import subprocess
import sys
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from evals.config import (
    EVAL_TENANT,
    PROJECT_ROOT,
    SUPPORTED_SUITES,
    eval_settings,
    live_synthesis_settings,
    suite_paths,
)
from evals.corpus import corpus_hash, load_corpus, load_golden, validate_references
from evals.embeddings import CachedEmbeddingProvider
from evals.harness import (
    EvalStack,
    Expectations,
    build_expectations,
    build_stack,
    evaluate_case,
    ingest_corpus,
    make_agent,
    make_vector_agent,
    reset_storage,
    summarize,
    write_report,
)
from evals.live_cache import (
    LIVE_DIR,
    CallCapReached,
    LiveCache,
    ResumableSynthesis,
    live_cache_key,
    model_slug,
    prompt_hash,
    result_from_entry,
)
from evals.models import CaseResult, GoldenCase, ModeSummary
from evals.providers import (
    MissingAPIKeyError,
    UnknownProviderError,
    format_presets,
    resolve_preset,
)
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    LengthFinishReasonError,
    RateLimitError,
)
from src.agent.graph import HybridAgent
from src.agent.llm import LangChainSynthesis, SynthesisProvider, SynthesisResult
from src.config import Settings
from src.retrieval.models import EvidenceItem

LOGGER = logging.getLogger("grapheval.live_benchmark")
QUERY_TIMEOUT_SECONDS = 180.0
RETRY_BASE_DELAY_SECONDS = 5.0
RETRY_MAX_DELAY_SECONDS = 60.0


class ConfigError(RuntimeError):
    """Invalid configuration or non-retryable provider error (exit code 2)."""


class PersistentFailure(RuntimeError):
    """A case failed after exhausting retries."""


class QuotaExceeded(PersistentFailure):
    """Provider quota/rate limit persisted after retries."""


class TransientFailure(PersistentFailure):
    """Provider timeout/connection/parse failure persisted after retries."""


@dataclass(frozen=True, slots=True)
class RetryPolicy:
    retries: int = 6
    base_delay: float = RETRY_BASE_DELAY_SECONDS
    max_delay: float = RETRY_MAX_DELAY_SECONDS


class DryRunSynthesis:
    """Reports cache hits/misses along the real retrieval path without any API call."""

    def __init__(self, cache: LiveCache) -> None:
        self._cache = cache
        self.cache_hits = 0
        self.cache_misses = 0

    async def synthesize(self, query: str, evidence: Sequence[EvidenceItem]) -> SynthesisResult:
        key = live_cache_key(
            model=self._cache.model,
            prompt_hash=self._cache.prompt_hash,
            query=query,
            evidence_ids=[item.evidence_id for item in evidence],
            temperature=self._cache.temperature,
            max_tokens=self._cache.max_tokens,
        )
        entry = self._cache.get(key)
        if entry is not None:
            self.cache_hits += 1
            return result_from_entry(self._cache.model, entry)
        self.cache_misses += 1
        return SynthesisResult(
            answer="",
            claims=[],
            confidence=0.0,
            model=self._cache.model,
            prompt_tokens=0,
            completion_tokens=0,
        )


def default_out_path(suite: str, provider: str, model: str) -> Path:
    """Default committed-report path: ``live/<suite>__<provider>__<model-slug>.json``."""
    return LIVE_DIR / f"{suite}__{provider}__{model_slug(model)}.json"


def resolve_modes(selected: str) -> tuple[str, ...]:
    if selected == "both":
        return ("HYBRID_GRAPH", "VECTOR_ONLY")
    if selected == "hybrid":
        return ("HYBRID_GRAPH",)
    if selected == "vector":
        return ("VECTOR_ONLY",)
    raise ValueError(f"unsupported modes selection: {selected!r}")


def _retry_after_seconds(exc: BaseException) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    raw = headers.get("retry-after")
    if raw is None:
        return None
    try:
        return max(0.0, float(raw))
    except (TypeError, ValueError):
        return None


def _is_quota_error(exc: BaseException) -> bool:
    if isinstance(exc, RateLimitError):
        return True
    return isinstance(exc, APIStatusError) and exc.status_code == 429


def _classify_error(exc: BaseException) -> str:
    """Return ``quota``, ``transient``, ``config`` or ``fatal``."""
    if _is_quota_error(exc):
        return "quota"
    if isinstance(
        exc,
        (APITimeoutError, APIConnectionError, LengthFinishReasonError, TimeoutError),
    ):
        return "transient"
    if isinstance(exc, APIStatusError):
        if exc.status_code == 408 or exc.status_code >= 500:
            return "transient"
        return "config"
    if isinstance(exc, ValueError) and "could not parse synthesis output" in str(exc):
        return "transient"
    return "fatal"


def retry_delay_seconds(
    exc: BaseException,
    attempt: int,
    *,
    base_delay: float = RETRY_BASE_DELAY_SECONDS,
    max_delay: float = RETRY_MAX_DELAY_SECONDS,
    rng: Callable[[], float] = random.random,
) -> float:
    """Capped exponential backoff with jitter, honoring numeric ``Retry-After``."""
    backoff = min(max_delay, base_delay * (2.0 ** (attempt - 1)))
    jittered = backoff * (0.5 + 0.5 * rng())
    retry_after = _retry_after_seconds(exc)
    if retry_after is not None:
        return min(max_delay, max(jittered, retry_after))
    return jittered


async def evaluate_with_retry(
    *,
    agent: HybridAgent,
    case: GoldenCase,
    expectations: Expectations,
    mode: str,
    policy: RetryPolicy,
    sleep: Callable[[float], Awaitable[object]] = asyncio.sleep,
    rng: Callable[[], float] = random.random,
) -> CaseResult:
    """Evaluate one case, retrying transient/quota errors with backoff."""
    if policy.retries < 1:
        raise ValueError("retries must be >= 1")
    for attempt in range(1, policy.retries + 1):
        try:
            return await asyncio.wait_for(
                evaluate_case(
                    agent=agent,
                    case=case,
                    expectations=expectations,
                    mode=mode,
                    tenant=EVAL_TENANT,
                ),
                timeout=QUERY_TIMEOUT_SECONDS,
            )
        except CallCapReached:
            raise
        except Exception as exc:
            kind = _classify_error(exc)
            if kind == "config":
                raise ConfigError(f"{type(exc).__name__}: {exc}") from exc
            if kind == "fatal":
                raise
            retry_after = _retry_after_seconds(exc)
            if kind == "quota" and retry_after is not None and retry_after > policy.max_delay:
                # Daily/window quota: sleeping a few seconds will not help.
                raise QuotaExceeded(f"{type(exc).__name__}: {exc}") from exc
            if attempt >= policy.retries:
                if kind == "quota":
                    raise QuotaExceeded(f"{type(exc).__name__}: {exc}") from exc
                raise TransientFailure(f"{type(exc).__name__}: {exc}") from exc
            delay = retry_delay_seconds(
                exc,
                attempt,
                base_delay=policy.base_delay,
                max_delay=policy.max_delay,
                rng=rng,
            )
            LOGGER.warning(
                "case=%s mode=%s attempt=%s/%s failed (%s); retrying in %.1fs",
                case.id,
                mode,
                attempt,
                policy.retries,
                type(exc).__name__,
                delay,
            )
            await sleep(delay)
    raise TransientFailure(f"case {case.id}: retries exhausted")


def _agent_for_mode(stack: EvalStack, synthesis: SynthesisProvider, mode: str) -> HybridAgent:
    if mode == "VECTOR_ONLY":
        return make_vector_agent(stack, synthesis)
    return make_agent(stack, synthesis, mode=mode)


def _git_sha() -> str:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return completed.stdout.strip() or "unknown"


def resolve_partial_reason(
    *,
    partial_reason: str | None,
    remaining: int,
    last_failure_reason: str | None,
) -> str | None:
    """Never label a report complete while case evaluations are missing."""
    if partial_reason is not None:
        return partial_reason
    if remaining > 0:
        return last_failure_reason or "transient"
    return None


def format_summary(modes: Sequence[ModeSummary]) -> str:
    """Compact per-mode metrics table printed at the end of a run."""
    header = (
        "mode",
        "cases",
        "ev_rec",
        "ev_prec",
        "cit_prec",
        "cit_rec",
        "fact_cov",
        "refusal",
        "false_ref",
        "unsup",
        "prompt_tok",
        "compl_tok",
        "p50_ms",
        "p95_ms",
    )
    rows: list[tuple[str, ...]] = []
    for mode in modes:
        rows.append(
            (
                mode.mode,
                str(mode.cases),
                f"{mode.evidence_recall:.3f}",
                f"{mode.evidence_precision:.3f}",
                f"{mode.citation_precision:.3f}",
                f"{mode.citation_recall:.3f}",
                f"{mode.required_fact_coverage:.3f}",
                f"{mode.refusal_accuracy:.3f}",
                f"{mode.false_refusal_rate:.3f}",
                str(mode.unsupported_citations),
                str(mode.total_prompt_tokens),
                str(mode.total_completion_tokens),
                f"{mode.p50_latency_ms:.0f}",
                f"{mode.p95_latency_ms:.0f}",
            )
        )
    widths = [
        max(len(header[index]), *(len(row[index]) for row in rows)) for index in range(len(header))
    ]
    lines = [
        "  ".join(value.ljust(widths[index]) for index, value in enumerate(header)),
        "  ".join("-" * width for width in widths),
    ]
    lines.extend(
        "  ".join(value.ljust(widths[index]) for index, value in enumerate(row)) for row in rows
    )
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.run_live_benchmark",
        description=(
            "Resumable live synthesis benchmark over the committed evaluation suites "
            "(cached embeddings, per-call disk cache)."
        ),
    )
    parser.add_argument("--suite", choices=SUPPORTED_SUITES, help="evaluation suite to run")
    parser.add_argument("--provider", help="provider preset slug (see --list-presets)")
    parser.add_argument("--model", help="provider model id")
    parser.add_argument(
        "--modes",
        choices=("both", "hybrid", "vector"),
        default="both",
        help="retrieval modes to evaluate (default: both)",
    )
    parser.add_argument("--out", type=Path, help="output report path (JSON)")
    parser.add_argument(
        "--max-calls",
        type=int,
        default=60,
        help="hard cap on new API calls per invocation (default: 60)",
    )
    parser.add_argument(
        "--max-quota-failures",
        type=int,
        default=1,
        help="stop as partial after N persistent quota/transient failures (default: 1)",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=4.0,
        help="seconds to sleep after each new API call (default: 4.0)",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=6,
        help="attempts per case on transient/quota errors (default: 6)",
    )
    parser.add_argument("--temperature", type=float, default=0.0, help="sampling temperature")
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="completion token cap (default: EVAL_LLM_MAX_TOKENS or 2500)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="no network calls: print planned cases and cache hits/misses",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="force live calls even on cache hits (new results are still cached)",
    )
    parser.add_argument(
        "--list-presets",
        action="store_true",
        help="print free-provider presets and exit",
    )
    return parser


def _validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    missing = [
        flag
        for flag, value in (
            ("--suite", args.suite),
            ("--provider", args.provider),
            ("--model", args.model),
        )
        if not value
    ]
    if missing:
        parser.error(f"the following arguments are required: {', '.join(missing)}")
    if args.max_calls < 1:
        parser.error("--max-calls must be >= 1")
    if args.max_quota_failures < 1:
        parser.error("--max-quota-failures must be >= 1")
    if args.retries < 1:
        parser.error("--retries must be >= 1")
    if args.delay < 0:
        parser.error("--delay must be >= 0")
    if args.max_tokens is not None and args.max_tokens < 1:
        parser.error("--max-tokens must be >= 1")
    if args.out is not None and args.out.is_dir():
        parser.error("--out must be a file path, not a directory")


async def _run(args: argparse.Namespace) -> int:
    try:
        preset = resolve_preset(args.provider)
        modes = resolve_modes(args.modes)
        settings = live_synthesis_settings(
            preset.slug,
            args.model,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            require_key=not args.dry_run,
        )
    except (UnknownProviderError, MissingAPIKeyError, ValueError) as exc:
        raise ConfigError(str(exc)) from exc

    paths = suite_paths(args.suite)
    golden = load_golden(paths.golden_path)
    validate_references(golden, paths.corpus_path)
    cases = [case for case in golden.cases if case.category != "governance"]
    planned = len(cases) * len(modes)
    base_url = settings.llm_base_url or preset.resolve_base_url()
    prompt_digest = prompt_hash()
    cache = LiveCache(
        provider=preset.slug,
        base_url=base_url,
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        prompt_hash=prompt_digest,
    )

    try:
        stack = build_stack(
            settings=eval_settings(),
            embedder=CachedEmbeddingProvider(paths.embedding_cache_path),
        )
        reset_storage(stack)
        ingest_corpus(stack, load_corpus(paths.corpus_path))
    except Exception as exc:
        raise ConfigError(
            f"failed to prepare evaluation stack for suite {paths.name!r} ({exc}); "
            "ensure Postgres/Neo4j are running (`make up`, `make migrate`)"
        ) from exc

    try:
        expectations = build_expectations(stack, golden.cases)
        if args.dry_run:
            return await _dry_run(
                args=args,
                stack=stack,
                suite=paths.name,
                cases=cases,
                modes=modes,
                cache=cache,
                provider=preset.slug,
                model=settings.llm_model,
                planned=planned,
            )
        return await _live_run(
            args=args,
            stack=stack,
            paths_corpus_hash=corpus_hash(paths.corpus_path),
            suite=paths.name,
            cases=cases,
            expectations=expectations,
            modes=modes,
            settings=settings,
            cache=cache,
            provider=preset.slug,
            base_url=base_url,
            prompt_digest=prompt_digest,
            planned=planned,
        )
    finally:
        stack.close()


async def _dry_run(
    *,
    args: argparse.Namespace,
    stack: EvalStack,
    suite: str,
    cases: Sequence[GoldenCase],
    modes: Sequence[str],
    cache: LiveCache,
    provider: str,
    model: str,
    planned: int,
) -> int:
    dry = DryRunSynthesis(cache)
    for mode in modes:
        agent = _agent_for_mode(stack, dry, mode)
        for case in cases:
            await agent.aquery(EVAL_TENANT, case.query)
    print(f"dry run: suite={suite} provider={provider} model={model}")
    print(f"planned case evaluations: {planned} ({len(cases)} cases x {len(modes)} modes)")
    print(
        f"cache hits: {dry.cache_hits}; planned live calls: {dry.cache_misses} "
        f"(cap {args.max_calls}/invocation)"
    )
    if dry.cache_misses > args.max_calls:
        print(
            f"note: planned live calls exceed --max-calls={args.max_calls}; "
            "the run will resume across invocations"
        )
    print(f"cache file: {cache.path}")
    return 0


async def _live_run(
    *,
    args: argparse.Namespace,
    stack: EvalStack,
    paths_corpus_hash: str,
    suite: str,
    cases: Sequence[GoldenCase],
    expectations: dict[str, Expectations],
    modes: Sequence[str],
    settings: Settings,
    cache: LiveCache,
    provider: str,
    base_url: str,
    prompt_digest: str,
    planned: int,
) -> int:
    synthesis = ResumableSynthesis(
        LangChainSynthesis(settings),
        cache=cache,
        use_cache=not args.no_cache,
        delay_seconds=args.delay,
        max_new_calls=args.max_calls,
    )
    policy = RetryPolicy(retries=args.retries)
    started_at = datetime.now(UTC).isoformat()
    results: list[CaseResult] = []
    partial_reason: str | None = None
    last_failure_reason: str | None = None
    persistent_failures = 0
    for mode in modes:
        agent = _agent_for_mode(stack, synthesis, mode)
        stop = False
        for case in cases:
            synthesis.begin_case()
            try:
                result = await evaluate_with_retry(
                    agent=agent,
                    case=case,
                    expectations=expectations[case.id],
                    mode=mode,
                    policy=policy,
                )
            except CallCapReached as exc:
                LOGGER.info("stopping: %s", exc)
                partial_reason = "max_calls"
                stop = True
                break
            except PersistentFailure as exc:
                persistent_failures += 1
                failure_reason = "quota" if isinstance(exc, QuotaExceeded) else "transient"
                last_failure_reason = failure_reason
                LOGGER.warning("case=%s mode=%s failed after retries (%s)", case.id, mode, exc)
                if persistent_failures >= args.max_quota_failures:
                    partial_reason = failure_reason
                    stop = True
                    break
                continue
            if synthesis.case_had_cache_hit:
                result.latency_ms += synthesis.case_cache_hit_ms
            results.append(result)
        if stop:
            break

    completed = len(results)
    remaining = max(0, planned - completed)
    partial_reason = resolve_partial_reason(
        partial_reason=partial_reason,
        remaining=remaining,
        last_failure_reason=last_failure_reason,
    )
    summaries = [
        summarize([result for result in results if result.mode == mode], mode=mode)
        for mode in modes
    ]
    out_path = (
        args.out if args.out is not None else default_out_path(suite, provider, settings.llm_model)
    )
    metadata: dict[str, object] = {
        "gate": "live_benchmark",
        "status": "partial" if partial_reason is not None else "complete",
        "partial_reason": partial_reason,
        "suite": suite,
        "provider": provider,
        "base_url": base_url,
        "model": settings.llm_model,
        "temperature": settings.llm_temperature,
        "max_tokens": settings.llm_max_tokens,
        "prompt_hash": prompt_digest,
        "embedding_source": "cache:openai/text-embedding-3-small",
        "cache_hits": synthesis.cache_hits,
        "cache_misses": synthesis.cache_misses,
        "new_calls": synthesis.new_calls,
        "planned_calls": planned,
        "completed_calls": completed,
        "remaining_calls": remaining,
        "max_calls": args.max_calls,
        "modes": list(modes),
        "no_cache": bool(args.no_cache),
        "git_sha": _git_sha(),
        "started_at": started_at,
        "finished_at": datetime.now(UTC).isoformat(),
    }
    write_report(
        path=out_path,
        results=results,
        modes=summaries,
        settings=settings,
        corpus_hash=paths_corpus_hash,
        metadata=metadata,
    )
    print(f"suite={suite} provider={provider} model={settings.llm_model}")
    print(format_summary(summaries))
    print(
        f"cache hits={synthesis.cache_hits} new_calls={synthesis.new_calls} "
        f"completed={completed}/{planned} remaining={remaining}"
    )
    print(f"report: {out_path}")
    if partial_reason is not None:
        print(
            f"partial run ({partial_reason}): rerun the same command to resume; "
            f"{remaining} case evaluations remain"
        )
        return 3
    print("complete")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.list_presets:
        print(format_presets())
        return 0
    _validate_args(parser, args)
    try:
        return asyncio.run(_run(args))
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("interrupted; rerun the same command to resume", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
