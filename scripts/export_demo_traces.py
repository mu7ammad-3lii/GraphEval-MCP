"""Export curated, committed demo traces for the static project site.

The default source replays the committed synthesis fixtures (fully offline).
``--source live`` reads the resumable live cache for a provider/model in
cache-only mode and never makes API calls; every curated query must already be
cached by the live benchmark runner.
"""

from __future__ import annotations

import argparse
import asyncio
import html
import json
import sys
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

from evals.config import (
    EVAL_TENANT,
    PROJECT_ROOT,
    eval_settings,
    live_synthesis_settings,
    suite_paths,
)
from evals.corpus import load_corpus, load_golden, validate_references
from evals.embeddings import CachedEmbeddingProvider
from evals.harness import (
    EvalStack,
    build_expectations,
    build_stack,
    ingest_corpus,
    make_agent,
    make_vector_agent,
    reset_storage,
    score_response,
)
from evals.live_cache import CacheMissError, LiveCache, ResumableSynthesis, prompt_hash
from evals.providers import resolve_preset
from evals.synthesis import ReplaySynthesis
from evals.trace import (
    DemoCaseTrace,
    DemoConfig,
    DemoPick,
    DemoTraceFile,
    TraceSource,
    build_demo_trace,
    excerpt,
    trace_key,
)
from src.agent.graph import HybridAgent
from src.agent.llm import LangChainSynthesis, SynthesisProvider

CONFIG_PATH = PROJECT_ROOT / "evals" / "demo_cases.json"
OUT_PATH = PROJECT_ROOT / "docs" / "assets" / "demo-traces.json"
INDEX_PATH = PROJECT_ROOT / "docs" / "index.html"
FALLBACK_START = "<!-- demo-fallback:start -->"
FALLBACK_END = "<!-- demo-fallback:end -->"


class DemoExportError(RuntimeError):
    """User-facing export error (bad config, missing case, etc.)."""


def load_demo_config(path: Path) -> DemoConfig:
    try:
        payload: Any = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DemoExportError(f"unable to read demo config {path}: {exc}") from exc
    try:
        return DemoConfig.model_validate(payload)
    except Exception as exc:
        raise DemoExportError(f"invalid demo config {path}: {exc}") from exc


def load_document_titles(stack: EvalStack) -> dict[tuple[str, int], str]:
    with stack.pool.connection() as conn:
        raw_rows = conn.execute(
            "SELECT document_id, doc_version, title FROM documents WHERE tenant_id = %s",
            (EVAL_TENANT,),
        ).fetchall()
    rows = cast(list[Mapping[str, Any]], raw_rows)
    return {(str(row["document_id"]), int(row["doc_version"])): str(row["title"]) for row in rows}


def build_live_cache_synthesis(provider: str, model: str) -> ResumableSynthesis:
    preset = resolve_preset(provider)
    settings = live_synthesis_settings(
        preset.slug,
        model,
        temperature=0.0,
        require_key=False,
    )
    base_url = settings.llm_base_url or preset.resolve_base_url()
    cache = LiveCache(
        provider=preset.slug,
        base_url=base_url,
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        prompt_hash=prompt_hash(),
    )
    return ResumableSynthesis(
        LangChainSynthesis(settings),
        cache=cache,
        cache_only=True,
    )


def agent_for_mode(stack: EvalStack, synthesis: SynthesisProvider, mode: str) -> HybridAgent:
    if mode == "VECTOR_ONLY":
        return make_vector_agent(stack, synthesis)
    return make_agent(stack, synthesis, mode=mode)


async def _export_suite(
    *,
    suite: str,
    picks: list[DemoPick],
    source: TraceSource,
    live: ResumableSynthesis | None,
    provider: str,
    model: str,
    generated_at: str,
    titles_out: dict[str, list[DemoCaseTrace]],
) -> str:
    paths = suite_paths(suite)
    golden = load_golden(paths.golden_path)
    validate_references(golden, paths.corpus_path)
    cases_by_id = {case.id: case for case in golden.cases}

    if source == "recorded_fixtures":
        replay = ReplaySynthesis(paths.synthesis_recordings_path)
        synthesis: SynthesisProvider = replay
        suite_provider = "recorded_fixtures"
        suite_model = replay.model_id
    else:
        assert live is not None
        synthesis = live
        suite_provider = provider
        suite_model = model

    stack = build_stack(
        settings=eval_settings(),
        embedder=CachedEmbeddingProvider(paths.embedding_cache_path),
    )
    try:
        reset_storage(stack)
        ingest_corpus(stack, load_corpus(paths.corpus_path))
        expectations = build_expectations(stack, golden.cases)
        titles = load_document_titles(stack)
        embedding_model = str(getattr(stack.embedder, "model_id", stack.settings.embedding_model))
        for pick in picks:
            case = cases_by_id.get(pick.case_id)
            if case is None:
                raise DemoExportError(f"case {pick.case_id!r} not found in suite {suite!r}")
            key = trace_key(suite, case.id)
            traces = titles_out.setdefault(key, [])
            for mode in pick.modes:
                if live is not None:
                    live.begin_case()
                agent = agent_for_mode(stack, synthesis, mode)
                started = time.perf_counter()
                response = await agent.aquery(EVAL_TENANT, case.query)
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                result = score_response(
                    case=case,
                    expectations=expectations[case.id],
                    response=response,
                    mode=mode,
                    latency_ms=elapsed_ms,
                )
                if live is not None and live.case_had_cache_hit:
                    result.latency_ms += live.case_cache_hit_ms
                recorded_at = (
                    live.case_recorded_at
                    if live is not None and live.case_recorded_at
                    else generated_at
                )
                traces.append(
                    build_demo_trace(
                        suite=suite,
                        case=case,
                        mode=mode,
                        response=response,
                        result=result,
                        provider=suite_provider,
                        model=suite_model,
                        source=source,
                        recorded_at=recorded_at,
                        titles=titles,
                        title=pick.title,
                    )
                )
    finally:
        stack.close()
    return embedding_model


def _format_metric(value: object) -> str:
    return (
        f"{value:.3f}" if isinstance(value, (int, float)) and not isinstance(value, bool) else "—"
    )


def _escape(value: object) -> str:
    return html.escape(str(value), quote=True)


def render_fallback_html(dataset: DemoTraceFile, config: DemoConfig) -> str:
    """Static, no-JavaScript summary of the default trace for the demo section."""
    pick = config.picks[0]
    traces = dataset.cases.get(trace_key(pick.suite, pick.case_id), [])
    if not traces:
        raise DemoExportError(f"missing default demo trace for {pick.suite}:{pick.case_id}")
    default_mode = pick.modes[0]
    trace = next((item for item in traces if item.mode == default_mode), traces[0])
    date = trace.recorded_at[:10]
    if trace.source == "live_cache":
        source_text = (
            f"Recorded live trace from {trace.provider} · {trace.model} on {date}; "
            f"embeddings from cached {dataset.embedding_model}. Reproduce locally: make demo."
        )
    else:
        source_text = (
            f"Recorded fixture replay ({trace.model}) on {date}; not a live model call. "
            f"Embeddings from cached {dataset.embedding_model}. Reproduce locally: make demo."
        )
    metrics = trace.metrics
    metric_items = [
        ("Evidence recall", _format_metric(metrics.get("evidence_recall"))),
        ("Fact coverage", _format_metric(metrics.get("required_fact_coverage"))),
        ("Citation precision", _format_metric(metrics.get("citation_precision"))),
        ("Citation recall", _format_metric(metrics.get("citation_recall"))),
        ("Correctness", "pass" if metrics.get("correctness") else "fail"),
    ]
    metric_html = "".join(
        f"<li><span>{_escape(label)}</span><strong>{_escape(value)}</strong></li>"
        for label, value in metric_items
    )
    answer = excerpt(trace.answer, 320)
    return "\n".join(
        [
            FALLBACK_START,
            '<p class="demo-fallback-kicker">Recorded trace · '
            f"{_escape(trace.suite.replace('_', '-'))} · {_escape(trace.mode)}</p>",
            f'<h3 class="demo-fallback-title">{_escape(trace.title or trace.case_id)}</h3>',
            f'<p class="demo-fallback-query">{_escape(trace.query)}</p>',
            f'<p class="demo-fallback-answer"><strong>Answer:</strong> {_escape(answer)}</p>',
            f'<ul class="demo-fallback-metrics">{metric_html}</ul>',
            '<p class="demo-fallback-note">'
            f"{_escape(source_text)} "
            '<a class="text-link" href="assets/demo-traces.json">Open the full trace JSON</a> '
            "for every step, or enable JavaScript to step through it.</p>",
            FALLBACK_END,
        ]
    )


def update_index_fallback(dataset: DemoTraceFile, config: DemoConfig) -> bool:
    """Rewrite the no-JS fallback block in docs/index.html; return True if changed."""
    if not INDEX_PATH.exists():
        return False
    text = INDEX_PATH.read_text(encoding="utf-8")
    start = text.find(FALLBACK_START)
    end = text.find(FALLBACK_END)
    if start == -1 or end == -1 or end < start:
        raise DemoExportError(
            f"index.html is missing the {FALLBACK_START} / {FALLBACK_END} markers"
        )
    replacement = render_fallback_html(dataset, config)
    updated = text[:start] + replacement + text[end + len(FALLBACK_END) :]
    if updated == text:
        return False
    INDEX_PATH.write_text(updated, encoding="utf-8")
    return True


async def _run(args: argparse.Namespace) -> tuple[DemoTraceFile, Path, bool]:
    config = load_demo_config(args.config)
    source: TraceSource = "live_cache" if args.source == "live" else "recorded_fixtures"
    provider = args.provider or config.provider
    model = args.model or config.model
    generated_at = datetime.now(UTC).isoformat()

    live = build_live_cache_synthesis(provider, model) if source == "live_cache" else None

    grouped: dict[str, list[DemoPick]] = {}
    for pick in config.picks:
        grouped.setdefault(pick.suite, []).append(pick)

    traces: dict[str, list[DemoCaseTrace]] = {}
    embedding_model = "openai/text-embedding-3-small"
    for suite, picks in grouped.items():
        embedding_model = await _export_suite(
            suite=suite,
            picks=picks,
            source=source,
            live=live,
            provider=provider,
            model=model,
            generated_at=generated_at,
            titles_out=traces,
        )

    dataset = DemoTraceFile(
        generated_at=generated_at,
        embedding_model=embedding_model,
        cases=traces,
    )
    out = args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(dataset.model_dump_json(indent=2) + "\n", encoding="utf-8")
    index_updated = False
    if out.resolve() == OUT_PATH.resolve():
        index_updated = update_index_fallback(dataset, config)
    return dataset, out, index_updated


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.export_demo_traces",
        description="Export curated demo traces to docs/assets/demo-traces.json.",
    )
    parser.add_argument(
        "--source",
        choices=("recorded", "live"),
        default="recorded",
        help="recorded fixtures (offline) or live cache (cache-only, no API calls)",
    )
    parser.add_argument("--provider", help="provider preset for --source live")
    parser.add_argument("--model", help="model id for --source live")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH, help="curated picks JSON")
    parser.add_argument("--out", type=Path, default=OUT_PATH, help="output trace JSON")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    try:
        dataset, out, index_updated = asyncio.run(_run(args))
    except CacheMissError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except DemoExportError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    trace_count = sum(len(items) for items in dataset.cases.values())
    size_kb = out.stat().st_size / 1024
    source_label = "live cache" if args.source == "live" else "recorded fixtures"
    print(
        f"exported {trace_count} trace(s) across {len(dataset.cases)} case(s) "
        f"from {source_label} to {out} ({size_kb:.1f} KB)"
    )
    if index_updated:
        print(f"updated no-JS fallback in {INDEX_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
