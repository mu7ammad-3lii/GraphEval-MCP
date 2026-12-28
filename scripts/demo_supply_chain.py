"""Offline walkthrough of two supply-chain cases for local demos and GIFs.

Requires the local Postgres/Neo4j stack (``make up``, ``make migrate``) but no
LLM API key: by default it replays the committed synthesis fixtures. Pass
``--live`` to read the resumable live cache instead (cache-only, never calls an
API).
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from typing import Any

from evals.config import (
    EVAL_TENANT,
    PROJECT_ROOT,
    eval_settings,
    suite_paths,
)
from evals.corpus import load_corpus, load_golden, validate_references
from evals.embeddings import CachedEmbeddingProvider
from evals.harness import (
    build_expectations,
    build_stack,
    ingest_corpus,
    make_vector_agent,
    reset_storage,
    score_response,
)
from evals.live_cache import CacheMissError, ResumableSynthesis
from evals.synthesis import ReplaySynthesis
from src.agent.graph import AgentResponse
from src.agent.llm import SynthesisProvider

from scripts.export_demo_traces import (
    agent_for_mode,
    build_live_cache_synthesis,
    load_demo_config,
    load_document_titles,
)

DEFAULT_CASES = ("bridge-cloudfoundry-spring4shell", "version-trap-next-16.3.0")
CONFIG_PATH = PROJECT_ROOT / "evals" / "demo_cases.json"
WIDTH = 82


class Palette:
    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled

    def _wrap(self, code: str, text: str) -> str:
        if not self.enabled:
            return text
        return f"\033[{code}m{text}\033[0m"

    def bold(self, text: str) -> str:
        return self._wrap("1", text)

    def dim(self, text: str) -> str:
        return self._wrap("2", text)

    def cyan(self, text: str) -> str:
        return self._wrap("36", text)

    def green(self, text: str) -> str:
        return self._wrap("32", text)

    def red(self, text: str) -> str:
        return self._wrap("31", text)

    def yellow(self, text: str) -> str:
        return self._wrap("33", text)


def _clip(text: str, limit: int) -> str:
    normalized = " ".join(text.split())
    if len(normalized) <= limit:
        return normalized
    return normalized[: limit - 1].rstrip() + "…"


def _short_ref(ref: str) -> str:
    prefix, _, value = ref.partition(":")
    if not value:
        return ref
    return f"{prefix}:{value[:8]}"


def _path_chains(response: AgentResponse) -> list[list[str]]:
    chains: list[list[str]] = []
    for item in response.evidence:
        metadata = item.get("metadata")
        if not isinstance(metadata, dict):
            continue
        edges = metadata.get("edges")
        if not isinstance(edges, list):
            continue
        labels: list[str] = []
        for edge in edges:
            if not isinstance(edge, dict):
                continue
            source = edge.get("source")
            relation = edge.get("relation_type")
            target = edge.get("target")
            if isinstance(source, str) and isinstance(relation, str) and isinstance(target, str):
                labels.append(f"{source} --{relation}--> {target}")
        if labels:
            chains.append(labels)
    return chains


def _evidence_label(
    evidence_id: str, metadata: Mapping[str, Any], titles: dict[tuple[str, int], str]
) -> str:
    if evidence_id.startswith("path:"):
        return "graph path"
    document_id = metadata.get("document_id")
    if not isinstance(document_id, str) or not document_id:
        return evidence_id
    raw_version = metadata.get("doc_version", 1)
    doc_version = raw_version if isinstance(raw_version, int) else 1
    raw_index = metadata.get("chunk_index", 0)
    chunk_index = raw_index if isinstance(raw_index, int) else 0
    title = titles.get((document_id, doc_version), document_id)
    version = f" v{doc_version}" if doc_version > 1 else ""
    return f"{title}{version} \u203a chunk {chunk_index}"


def _print_case(
    *,
    index: int,
    total: int,
    palette: Palette,
    suite_model: str,
    provider: str,
    source_label: str,
    case_id: str,
    category: str,
    query: str,
    mode: str,
    response: AgentResponse,
    result_answer: str,
    expected_evidence_ids: Sequence[str],
    cited_evidence_ids: Sequence[str],
    metrics: dict[str, float | int | bool],
    titles: dict[tuple[str, int], str],
) -> None:
    p = palette
    expected = set(expected_evidence_ids)
    cited = set(cited_evidence_ids)
    direct_cited = {citation.citation_id for citation in response.citations}
    print()
    print(p.cyan("═" * WIDTH))
    title = f"[{index}/{total}] {mode} · {case_id} ({category})"
    print(p.bold(title))
    print(p.cyan("═" * WIDTH))
    print(f"{p.bold('Question')}: {query}")
    linked = [
        str(entity.get("canonical_name", ""))
        for entity in response.linked_entities
        if isinstance(entity, dict)
    ]
    print(f"{p.bold('Linked entities')}: {', '.join(linked) if linked else p.dim('(none)')}")
    print()
    print(p.bold(f"Retrieved evidence ({len(response.evidence)}):"))
    if not response.evidence:
        print(p.dim("  (no evidence returned)"))
    for item in response.evidence:
        evidence_id = str(item.get("evidence_id", ""))
        raw_chunks = item.get("chunk_ids")
        raw_edges = item.get("edge_ids")
        refs = {
            evidence_id,
            *([f"chunk:{value}" for value in raw_chunks] if isinstance(raw_chunks, list) else []),
            *([f"edge:{value}" for value in raw_edges] if isinstance(raw_edges, list) else []),
        }
        is_expected = bool(refs & expected)
        is_cited = bool(refs & cited) or evidence_id in direct_cited
        marks: list[str] = []
        if is_expected:
            marks.append(p.green("expected"))
        if is_cited:
            marks.append(p.cyan("cited"))
        if is_expected and not is_cited:
            marks.append(p.yellow("missed"))
        mark_text = f"[{' · '.join(marks)}] " if marks else ""
        raw_metadata = item.get("metadata")
        metadata: Mapping[str, Any] = raw_metadata if isinstance(raw_metadata, dict) else {}
        label = _evidence_label(evidence_id, metadata, titles)
        print(f"  {mark_text}{p.dim(evidence_id)}")
        print(f"      {p.bold(label)}: {_clip(str(item.get('text', '')), 220)}")

    paths = _path_chains(response)
    print()
    print(p.bold(f"Graph paths ({len(paths)}):"))
    if not paths:
        print(p.dim("  (none)"))
    for path_index, chain in enumerate(paths, start=1):
        print(f"  {path_index}. {'  '.join(p.cyan(edge) for edge in chain)}")

    print()
    print(p.bold("Answer:"))
    print(f"  {_clip(result_answer, 600)}")
    print()
    if response.claims:
        print(p.bold("Claims and citations:"))
        for claim in response.claims:
            refs_raw = " ".join(_short_ref(ref) for ref in claim.citation_ids)
            print(f"  • {claim.text}  {p.dim('[' + refs_raw + ']')}")
    else:
        print(p.dim("  (no verified claims)"))
    print()
    check = (
        f"citation_precision={metrics['citation_precision']} "
        f"citation_recall={metrics['citation_recall']} "
        f"unsupported={metrics['unsupported_citations']} "
        f"fact_coverage={metrics['required_fact_coverage']}"
    )
    print(f"{p.bold('Citation check')}: {check}")
    verifier = "flag" if response.verifier_flag else "clean"
    verifier_color = p.yellow if response.verifier_flag else p.green
    print(
        f"{p.bold('Verifier')}: {verifier_color(verifier)} · "
        f"retrieval_attempts={response.retrieval_attempts} · "
        f"refused={metrics['refused']}"
    )
    print(
        f"{p.bold('Metrics')}: correctness={metrics['correctness']} "
        f"evidence_recall={metrics['evidence_recall']} "
        f"path_recall={metrics['path_recall']} "
        f"latency={metrics['latency_ms']}ms "
        f"tokens={metrics['prompt_tokens']}+{metrics['completion_tokens']}"
    )
    print(
        p.dim(
            f"source={source_label} provider={provider} model={suite_model} "
            "embeddings=openai/text-embedding-3-small (cached)"
        )
    )


async def _run(args: argparse.Namespace, palette: Palette) -> int:
    paths = suite_paths("supply_chain")
    golden = load_golden(paths.golden_path)
    validate_references(golden, paths.corpus_path)
    cases_by_id = {case.id: case for case in golden.cases}
    selected = list(args.case) if args.case else list(DEFAULT_CASES)
    missing = [case_id for case_id in selected if case_id not in cases_by_id]
    if missing:
        print(f"error: unknown supply-chain case(s): {', '.join(missing)}", file=sys.stderr)
        return 2
    modes: tuple[str, ...]
    if args.mode == "hybrid":
        modes = ("HYBRID_GRAPH",)
    elif args.mode == "vector":
        modes = ("VECTOR_ONLY",)
    else:
        modes = ("HYBRID_GRAPH", "VECTOR_ONLY")

    live: ResumableSynthesis | None = None
    source_label: str
    provider: str
    model: str
    synthesis: SynthesisProvider
    if args.live:
        config = load_demo_config(CONFIG_PATH)
        provider = args.provider or config.provider
        model_arg = args.model or config.model
        live = build_live_cache_synthesis(provider, model_arg)
        synthesis = live
        model = model_arg
        source_label = "live cache (cache-only)"
    else:
        replay = ReplaySynthesis(paths.synthesis_recordings_path)
        synthesis = replay
        provider = "recorded_fixtures"
        model = replay.model_id
        source_label = "committed recorded fixtures (offline)"

    try:
        stack = build_stack(
            settings=eval_settings(),
            embedder=CachedEmbeddingProvider(paths.embedding_cache_path),
        )
    except Exception as exc:
        print(f"error: failed to create evaluation stack: {exc}", file=sys.stderr)
        return 2
    try:
        try:
            reset_storage(stack)
            ingest_corpus(stack, load_corpus(paths.corpus_path))
        except Exception as exc:
            print(
                "error: failed to prepare the stack. Ensure Postgres and Neo4j are running "
                f"(`make up && make migrate`): {exc}",
                file=sys.stderr,
            )
            return 2
        expectations = build_expectations(stack, golden.cases)
        titles = load_document_titles(stack)
        total = len(selected) * len(modes)
        index = 0
        for case_id in selected:
            case = cases_by_id[case_id]
            for mode in modes:
                index += 1
                if live is not None:
                    live.begin_case()
                agent = (
                    make_vector_agent(stack, synthesis)
                    if mode == "VECTOR_ONLY"
                    else agent_for_mode(stack, synthesis, mode)
                )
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
                metrics: dict[str, float | int | bool] = {
                    "evidence_recall": round(result.evidence_recall, 4),
                    "path_recall": round(result.path_recall, 4),
                    "citation_precision": round(result.citation_precision, 4),
                    "citation_recall": round(result.citation_recall, 4),
                    "required_fact_coverage": round(result.required_fact_coverage, 4),
                    "unsupported_citations": result.unsupported_citations,
                    "correctness": result.correctness,
                    "refused": result.refused,
                    "latency_ms": round(result.latency_ms, 1),
                    "prompt_tokens": result.prompt_tokens,
                    "completion_tokens": result.completion_tokens,
                }
                _print_case(
                    index=index,
                    total=total,
                    palette=palette,
                    suite_model=model,
                    provider=provider,
                    source_label=source_label,
                    case_id=case.id,
                    category=case.category,
                    query=case.query,
                    mode=mode,
                    response=response,
                    result_answer=result.answer,
                    expected_evidence_ids=result.expected_evidence_ids,
                    cited_evidence_ids=result.cited_evidence_ids,
                    metrics=metrics,
                    titles=titles,
                )
    finally:
        stack.close()
    print()
    now = datetime.now(UTC).isoformat(timespec="seconds")
    print(palette.dim(f"Finished {total} trace(s) at {now}."))
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.demo_supply_chain",
        description=(
            "Pretty-print a supply-chain hybrid trace using committed recorded "
            "synthesis (offline) or the live cache (--live)."
        ),
    )
    parser.add_argument(
        "--case",
        action="append",
        help="supply-chain case id to run (repeatable; default: curated bridge + version trap)",
    )
    parser.add_argument(
        "--mode",
        choices=("hybrid", "vector", "both"),
        default="hybrid",
        help="retrieval mode(s) to run (default: hybrid)",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="use the resumable live cache instead of recorded fixtures (no API calls)",
    )
    parser.add_argument("--provider", help="provider preset for --live")
    parser.add_argument("--model", help="model id for --live")
    parser.add_argument("--no-color", action="store_true", help="disable ANSI colors")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    color_enabled = sys.stdout.isatty() and "NO_COLOR" not in os.environ and not args.no_color
    try:
        return asyncio.run(_run(args, Palette(color_enabled)))
    except CacheMissError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
