"""Run the pre-frozen cross-provider judge calibration (not a CI gate)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from evals.config import PROJECT_ROOT
from evals.judge_calibration import (
    DEFAULT_CACHE_PATH,
    DEFAULT_MANIFEST_PATH,
    DEFAULT_REPORT_PATH,
    JUDGE_SYSTEM_PROMPT,
    CalibrationItem,
    JudgeCache,
    JudgeCalibrationReport,
    JudgeTransport,
    JudgeVerdict,
    OpenAIChatJudge,
    build_items,
    build_judge_prompt,
    build_report,
    load_manifest,
    parse_judge_verdicts,
    prompt_hash,
)
from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAIError, RateLimitError

MAX_CALIBRATION_CALLS = 75
DEFAULT_DELAY_SECONDS = 2.0
BASE_RETRY_DELAY_SECONDS = 5.0
MAX_RETRY_DELAY_SECONDS = 60.0


class ConfigError(RuntimeError):
    """Invalid configuration or non-retryable provider error (exit 2)."""


class QuotaExceeded(RuntimeError):
    """Provider quota persisted; rerun later to resume (exit 3)."""


class TransientFailure(RuntimeError):
    """Transient/parse failure persisted; rerun later to resume (exit 3)."""


class CallCapReached(RuntimeError):
    """The hard API-call budget is exhausted (exit 3)."""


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


def _is_transient_error(exc: BaseException) -> bool:
    if isinstance(exc, (ValueError, APITimeoutError, APIConnectionError, TimeoutError)):
        return True
    if isinstance(exc, APIStatusError):
        return exc.status_code == 408 or exc.status_code >= 500
    return False


def _request_verdicts(
    *,
    item: CalibrationItem,
    cache: JudgeCache,
    transport: JudgeTransport,
    max_calls: int,
    delay: float,
    retries: int,
    sleep: Callable[[float], None],
) -> list[int]:
    prompt_digest = prompt_hash()
    key = cache.entry_key(item=item, prompt_digest=prompt_digest)
    last_error: BaseException | None = None
    for attempt in range(1, retries + 1):
        if cache.calls_used >= max_calls:
            raise CallCapReached(
                f"judge call budget exhausted at {cache.calls_used}/{max_calls} calls"
            )
        cache.record_call()
        try:
            content = transport.complete(
                provider=item.judge_provider,
                model=item.judge_model,
                system=JUDGE_SYSTEM_PROMPT,
                user=build_judge_prompt(item.query, item.answer, item.required_facts),
            )
            verdicts = parse_judge_verdicts(content, len(item.required_facts))
        except (QuotaExceeded, CallCapReached):
            raise
        except Exception as exc:  # provider SDK errors and parse failures
            last_error = exc
            quota = _is_quota_error(exc)
            transient = _is_transient_error(exc)
            if not quota and not transient:
                if isinstance(exc, OpenAIError):
                    raise ConfigError(f"{type(exc).__name__}: {exc}") from exc
                raise
            retry_after = _retry_after_seconds(exc)
            if quota and retry_after is not None and retry_after > MAX_RETRY_DELAY_SECONDS:
                raise QuotaExceeded(f"{type(exc).__name__}: {exc}") from exc
            if attempt >= retries:
                if quota:
                    raise QuotaExceeded(f"{type(exc).__name__}: {exc}") from exc
                raise TransientFailure(f"{type(exc).__name__}: {exc}") from exc
            backoff = min(
                MAX_RETRY_DELAY_SECONDS,
                BASE_RETRY_DELAY_SECONDS * (2.0 ** (attempt - 1)),
            )
            sleep(max(backoff, retry_after or 0.0))
            continue
        cache.put(
            key,
            verdicts,
            provider=item.judge_provider,
            model=item.judge_model,
        )
        if delay > 0:
            sleep(delay)
        return verdicts
    raise TransientFailure(f"{type(last_error).__name__}: {last_error}")


def format_agreement(report: JudgeCalibrationReport) -> str:
    agreement = report.agreement
    lines = [
        "cases  facts  fact_agree  case_cov_eq  vector_eq  kappa   det_cov  judge_cov  delta  "
        "det_only  judge_only",
        f"{agreement.cases:5d}  {agreement.facts:5d}  "
        f"{agreement.fact_agreement:10.3f}  {agreement.case_coverage_exact:11.3f}  "
        f"{agreement.case_vector_exact:9.3f}  {agreement.cohen_kappa:6.3f}  "
        f"{agreement.deterministic_coverage_mean:7.3f}  "
        f"{agreement.judge_coverage_mean:9.3f}  {agreement.mean_delta:+5.3f}  "
        f"{agreement.deterministic_only:8d}  {agreement.judge_only:10d}",
    ]
    for generator, stats in report.by_generator.items():
        lines.append(
            f"  generator={generator:<7} cases={stats.cases} facts={stats.facts} "
            f"fact_agree={stats.fact_agreement:.3f} coverage_delta={stats.mean_delta:+.3f} "
            f"det_only={stats.deterministic_only} judge_only={stats.judge_only}"
        )
    for suite, stats in report.by_suite.items():
        lines.append(
            f"  suite={suite:<13} cases={stats.cases} facts={stats.facts} "
            f"fact_agree={stats.fact_agreement:.3f} coverage_delta={stats.mean_delta:+.3f} "
            f"det_only={stats.deterministic_only} judge_only={stats.judge_only}"
        )
    lines.append(
        f"disagreements: {report.disagreement_total} total (showing {len(report.disagreements)})"
    )
    return "\n".join(lines)


def run_calibration(
    *,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    live_dir: Path | None = None,
    cache_path: Path = DEFAULT_CACHE_PATH,
    out_path: Path = DEFAULT_REPORT_PATH,
    max_calls: int = MAX_CALIBRATION_CALLS,
    delay: float = DEFAULT_DELAY_SECONDS,
    retries: int = 2,
    dry_run: bool = False,
    transport: JudgeTransport | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    manifest = load_manifest(manifest_path)
    resolved_live_dir = (
        live_dir if live_dir is not None else PROJECT_ROOT / "evals" / "results" / "live"
    )
    items = build_items(manifest, live_dir=resolved_live_dir)
    cache = JudgeCache(cache_path)
    digest = prompt_hash()
    judge = transport if transport is not None else OpenAIChatJudge()
    start_calls = cache.calls_used
    verdicts_by_index: list[JudgeVerdict | None] = [None] * len(items)
    cache_hits = 0
    planned_new = 0
    stopped_reason: str | None = None

    for index, item in enumerate(items):
        key = cache.entry_key(item=item, prompt_digest=digest)
        cached = cache.get(key)
        if cached is not None:
            if len(cached) != len(item.required_facts):
                raise ConfigError(f"cached verdict length mismatch for {item.suite}/{item.case_id}")
            cache_hits += 1
        elif dry_run:
            planned_new += 1
            continue
        else:
            try:
                cached = _request_verdicts(
                    item=item,
                    cache=cache,
                    transport=judge,
                    max_calls=max_calls,
                    delay=delay,
                    retries=retries,
                    sleep=sleep,
                )
            except (CallCapReached, QuotaExceeded, TransientFailure) as exc:
                stopped_reason = str(exc)
                break
        verdicts_by_index[index] = JudgeVerdict(
            **item.model_dump(),
            judge_verdicts=cached,
        )

    if dry_run:
        print(
            f"dry run: cases={len(items)} cache_hits={cache_hits} "
            f"planned_new_calls={planned_new} calls_used={cache.calls_used}/{max_calls}"
        )
        return 0

    completed = sum(1 for value in verdicts_by_index if value is not None)
    if stopped_reason is not None or completed != len(items):
        remaining = len(items) - completed
        print(
            f"partial: completed={completed}/{len(items)} remaining={remaining} "
            f"calls_used={cache.calls_used}/{max_calls} cache_hits={cache_hits}",
            file=sys.stderr,
        )
        if stopped_reason is not None:
            print(f"reason: {stopped_reason}", file=sys.stderr)
        print("rerun the same command later to resume from cache", file=sys.stderr)
        return 3

    verdicts = [value for value in verdicts_by_index if value is not None]
    new_calls = cache.calls_used - start_calls
    report = build_report(
        verdicts,
        calls_used=cache.calls_used,
        new_calls=new_calls,
        max_calls=max_calls,
        manifest=manifest,
        manifest_path=manifest_path,
    )
    report.metadata["finished_at"] = datetime.now(UTC).isoformat(timespec="seconds")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = out_path.with_suffix(f"{out_path.suffix}.tmp")
    temporary.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    temporary.replace(out_path)
    print(
        f"judge calibration complete: cases={len(verdicts)} cache_hits={cache_hits} "
        f"new_calls={new_calls} calls_used={cache.calls_used}/{max_calls}"
    )
    print(format_agreement(report))
    print(f"report: {out_path}")
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.run_judge_calibration",
        description=(
            "Cross-provider LLM-judge calibration over the pre-frozen 60-answer sample "
            "(hard cap 75 judge API calls; not a CI gate)."
        ),
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST_PATH)
    parser.add_argument("--live-dir", type=Path, default=None)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE_PATH)
    parser.add_argument("--out", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument(
        "--max-calls",
        type=int,
        default=MAX_CALIBRATION_CALLS,
        help=f"hard API-call budget (must be <= {MAX_CALIBRATION_CALLS})",
    )
    parser.add_argument("--delay", type=float, default=DEFAULT_DELAY_SECONDS)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args: Any = parser.parse_args(argv)
    if args.max_calls < 1 or args.max_calls > MAX_CALIBRATION_CALLS:
        parser.error(f"--max-calls must be between 1 and {MAX_CALIBRATION_CALLS}")
    if args.delay < 0:
        parser.error("--delay must be >= 0")
    if args.retries < 1:
        parser.error("--retries must be >= 1")
    try:
        return run_calibration(
            manifest_path=args.manifest,
            live_dir=args.live_dir,
            cache_path=args.cache,
            out_path=args.out,
            max_calls=args.max_calls,
            delay=args.delay,
            retries=args.retries,
            dry_run=args.dry_run,
        )
    except ConfigError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
