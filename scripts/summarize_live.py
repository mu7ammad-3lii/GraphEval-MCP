"""Summarize finalized live benchmark reports for README and site copy.

Only reports with ``metadata.status == "complete"`` and
``metadata.remaining_calls == 0`` are included; partial runs are reported on
stderr and skipped so incomplete numbers are never cited.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from typing import Any

from evals.config import PROJECT_ROOT
from evals.metrics import calculate_mode_summary, percentile
from evals.models import CaseResult
from evals.stats import bootstrap_mean_ci, wilson_interval

LIVE_DIR = PROJECT_ROOT / "evals" / "results" / "live"
SUITE_ORDER = ("acme", "vault", "supply_chain")
SUITE_TITLES = {
    "acme": "Acme Cloud",
    "vault": "Vault Challenge",
    "supply_chain": "Supply-chain",
}
MODE_ORDER = ("HYBRID_GRAPH", "VECTOR_ONLY")

SummaryValue = dict[str, Any]


@dataclass(frozen=True)
class LiveReport:
    path: Path
    suite: str
    provider: str
    model: str
    status: str
    remaining_calls: int
    generated_at: str
    cases: tuple[CaseResult, ...]


def load_report(path: Path) -> LiveReport:
    payload: Any = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("report must be a JSON object")
    metadata = payload.get("metadata")
    if not isinstance(metadata, dict):
        raise ValueError("report is missing metadata")
    suite = metadata.get("suite")
    provider = metadata.get("provider")
    model = metadata.get("model")
    status = metadata.get("status")
    if not all(isinstance(value, str) and value for value in (suite, provider, model, status)):
        raise ValueError("report metadata needs suite, provider, model, and status")
    raw_cases = payload.get("cases")
    if not isinstance(raw_cases, list):
        raise ValueError("report is missing cases")
    cases = tuple(CaseResult.model_validate(case) for case in raw_cases)
    generated_at = payload.get("generated_at")
    raw_remaining = metadata.get("remaining_calls", 0)
    remaining_calls = (
        raw_remaining
        if isinstance(raw_remaining, int) and not isinstance(raw_remaining, bool)
        else 0
    )
    return LiveReport(
        path=path,
        suite=str(suite),
        provider=str(provider),
        model=str(model),
        status=str(status),
        remaining_calls=remaining_calls,
        generated_at=str(generated_at or ""),
        cases=cases,
    )


def load_reports(directory: Path) -> tuple[list[LiveReport], list[LiveReport]]:
    complete: list[LiveReport] = []
    partial: list[LiveReport] = []
    seen: dict[tuple[str, str, str], Path] = {}
    for path in sorted(directory.glob("*.json")):
        try:
            report = load_report(path)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print(f"warning: skipping {path.name}: {exc}", file=sys.stderr)
            continue
        key = (report.suite, report.provider, report.model)
        if key in seen:
            print(
                f"warning: skipping duplicate report {path.name} (already read {seen[key].name})",
                file=sys.stderr,
            )
            continue
        seen[key] = path
        if report.status != "complete" or report.remaining_calls != 0:
            partial.append(report)
        else:
            complete.append(report)
    return complete, partial


def mode_summary(mode: str, cases: Sequence[CaseResult]) -> SummaryValue:
    valid = [case for case in cases if case.error is None]
    selected = [case for case in valid if case.category != "governance"]
    answerable = [case for case in selected if case.category != "unanswerable"]
    unanswerable = [case for case in selected if case.category == "unanswerable"]
    correct = sum(1 for case in selected if case.correctness)
    fact_coverage = [float(case.required_fact_coverage) for case in answerable]
    summary = calculate_mode_summary(valid, mode=mode)
    return {
        "n": len(cases),
        "evaluated": len(selected),
        "errors": len(cases) - len(valid),
        "correct": correct,
        "correctness": correct / len(selected) if selected else 0.0,
        "correctness_ci": wilson_interval(correct, len(selected)),
        "fact_coverage": mean(fact_coverage) if fact_coverage else 0.0,
        "fact_coverage_ci": bootstrap_mean_ci(fact_coverage),
        "citation_precision": summary.citation_precision,
        "citation_recall": summary.citation_recall,
        "unsupported_citations": summary.unsupported_citations,
        "refusal_accuracy": (
            sum(1 for case in unanswerable if case.refused) / len(unanswerable)
            if unanswerable
            else 1.0
        ),
        "false_refusal_rate": (
            sum(1 for case in answerable if case.false_refusal) / len(answerable)
            if answerable
            else 0.0
        ),
        "answerable": len(answerable),
        "unanswerable": len(unanswerable),
        "stale_answers": sum(1 for case in selected if case.stale_answer),
        "forbidden_fact_hits": sum(len(case.forbidden_fact_hits) for case in selected),
        "p50_latency_ms": percentile([case.latency_ms for case in selected], 0.50),
        "p95_latency_ms": percentile([case.latency_ms for case in selected], 0.95),
        "prompt_tokens": sum(case.prompt_tokens for case in selected),
        "completion_tokens": sum(case.completion_tokens for case in selected),
        "incorrect_case_ids": [case.case_id for case in selected if not case.correctness],
    }


def summarize_reports(reports: Sequence[LiveReport]) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for report in sorted(
        reports,
        key=lambda item: (
            suite_rank(item.suite),
            item.model,
            item.provider,
        ),
    ):
        modes: dict[str, SummaryValue] = {}
        for mode in MODE_ORDER:
            selected = [case for case in report.cases if case.mode == mode]
            if selected:
                modes[mode] = mode_summary(mode, selected)
        rows.append(
            {
                "suite": report.suite,
                "provider": report.provider,
                "model": report.model,
                "generated_at": report.generated_at,
                "path": report.path.name,
                "modes": modes,
            }
        )
    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "reports": rows,
        "failures": worst_hybrid_failures(reports),
    }


def suite_rank(suite: str) -> int:
    try:
        return SUITE_ORDER.index(suite)
    except ValueError:
        return len(SUITE_ORDER)


def worst_hybrid_failures(
    reports: Sequence[LiveReport], *, limit: int = 3
) -> dict[str, list[dict[str, Any]]]:
    failures: dict[str, list[dict[str, Any]]] = {}
    suites = sorted({report.suite for report in reports}, key=suite_rank)
    for suite in suites:
        entries: list[dict[str, Any]] = []
        for report in reports:
            if report.suite != suite:
                continue
            hybrid = [
                case
                for case in report.cases
                if case.mode == "HYBRID_GRAPH" and (not case.correctness or case.error)
            ]
            for case in hybrid:
                flags = []
                if case.error:
                    flags.append("error")
                if case.refused:
                    flags.append("refused")
                if case.false_refusal:
                    flags.append("false_refusal")
                if case.verifier_flag:
                    flags.append("verifier_flag")
                if case.stale_answer:
                    flags.append("stale_answer")
                if case.unsupported_citations:
                    flags.append(f"unsupported={case.unsupported_citations}")
                if case.forbidden_fact_hits:
                    flags.append(f"forbidden_hits={len(case.forbidden_fact_hits)}")
                entries.append(
                    {
                        "provider": report.provider,
                        "model": report.model,
                        "case_id": case.case_id,
                        "category": case.category,
                        "query": case.query,
                        "fact_coverage": case.required_fact_coverage,
                        "citation_precision": case.citation_precision,
                        "citation_recall": case.citation_recall,
                        "flags": flags,
                    }
                )
        entries.sort(
            key=lambda item: (
                float(item["fact_coverage"]),
                float(item["citation_precision"]),
                float(item["citation_recall"]),
                str(item["model"]),
                str(item["case_id"]),
            )
        )
        failures[suite] = entries[:limit]
    return failures


def _pct(value: float) -> str:
    return f"{value:.3f}"


def _ci_values(interval: Sequence[float]) -> str:
    return f"{interval[0]:.2f}-{interval[1]:.2f}"


def render_markdown(summary: dict[str, Any]) -> str:
    reports: list[dict[str, Any]] = summary["reports"]
    lines: list[str] = []
    for suite in sorted({row["suite"] for row in reports}, key=suite_rank):
        title = SUITE_TITLES.get(suite, suite)
        lines.append(f"### {title}")
        lines.append("")
        lines.append(
            "| Model | Mode | n | Correct (95% CI) | Fact cov (95% CI) | "
            "Cit. P / R | Refusal | Unsup. | p50 ms | Tokens P / C |"
        )
        lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for row in reports:
            if row["suite"] != suite:
                continue
            label = f"{row['provider']} / {row['model']}"
            for mode in MODE_ORDER:
                stats = row["modes"].get(mode)
                if stats is None:
                    continue
                correct_ci = stats["correctness_ci"]
                fact_ci = stats["fact_coverage_ci"]
                lines.append(
                    f"| `{label}` | {mode} | {stats['n']} | "
                    f"{stats['correct']}/{stats['evaluated']} {_pct(stats['correctness'])} "
                    f"({_ci_values(correct_ci)}) | "
                    f"{_pct(stats['fact_coverage'])} ({_ci_values(fact_ci)}) | "
                    f"{_pct(stats['citation_precision'])} / {_pct(stats['citation_recall'])} | "
                    f"{_pct(stats['refusal_accuracy'])} | {stats['unsupported_citations']} | "
                    f"{stats['p50_latency_ms']:.0f} | "
                    f"{stats['prompt_tokens']:,} / {stats['completion_tokens']:,} |"
                )
        lines.append("")
    failures: dict[str, list[dict[str, Any]]] = summary["failures"]
    for suite in sorted(failures, key=suite_rank):
        entries = failures[suite]
        title = SUITE_TITLES.get(suite, suite)
        lines.append(f"### Where hybrid still fails: {title}")
        lines.append("")
        if not entries:
            lines.append("No incorrect hybrid cases in the finalized reports.")
            lines.append("")
            continue
        lines.append("| Model | Case | Category | Fact cov | Cit. P / R | Flags |")
        lines.append("| --- | --- | --- | ---: | ---: | --- |")
        for entry in entries:
            flags = ", ".join(entry["flags"]) or "incorrect"
            lines.append(
                f"| `{entry['provider']} / {entry['model']}` | `{entry['case_id']}` | "
                f"{entry['category']} | {_pct(float(entry['fact_coverage']))} | "
                f"{_pct(float(entry['citation_precision']))} / "
                f"{_pct(float(entry['citation_recall']))} | {flags} |"
            )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.summarize_live",
        description="Summarize complete live benchmark reports.",
    )
    parser.add_argument("--dir", type=Path, default=LIVE_DIR)
    parser.add_argument(
        "--format", choices=("markdown", "json"), default="markdown", dest="output_format"
    )
    parser.add_argument("--out", type=Path, help="write output to a file instead of stdout")
    args = parser.parse_args(argv)

    complete, partial = load_reports(args.dir)
    for report in partial:
        print(
            f"warning: {report.path.name} is {report.status} "
            f"({report.suite}/{report.provider}/{report.model}); skipping",
            file=sys.stderr,
        )
    if not complete:
        print(f"error: no complete live reports found in {args.dir}", file=sys.stderr)
        return 2

    summary = summarize_reports(complete)
    if args.output_format == "json":
        rendered = json.dumps(summary, indent=2) + "\n"
    else:
        rendered = render_markdown(summary)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered, encoding="utf-8")
        print(f"wrote {args.out} ({len(complete)} report(s))", file=sys.stderr)
    else:
        sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
