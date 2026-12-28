"""Generate the committed offline BM25 retrieval-only baseline report."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from evals.bm25 import build_report, render_markdown
from evals.config import PROJECT_ROOT, SUPPORTED_SUITES

DEFAULT_OUT = PROJECT_ROOT / "evals" / "results" / "bm25_baseline.json"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m scripts.run_bm25_baseline",
        description=(
            "Offline BM25 retrieval-only baseline (latest doc_version, same 120/16 chunking, "
            "top_k=5, no synthesis or embeddings)."
        ),
    )
    parser.add_argument(
        "--suites",
        nargs="+",
        choices=SUPPORTED_SUITES,
        default=list(SUPPORTED_SUITES),
        help="suites to evaluate (default: all three)",
    )
    parser.add_argument("--top-k", type=int, default=None, help="override top-k (default: 5)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="output JSON report path")
    parser.add_argument(
        "--markdown-out",
        type=Path,
        default=None,
        help="optional path for the rendered markdown table",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.top_k is not None and args.top_k < 1:
        parser.error("--top-k must be >= 1")
    report = build_report(args.suites, top_k=args.top_k)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    markdown = render_markdown(report)
    if args.markdown_out is not None:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(markdown + "\n", encoding="utf-8")
    print(markdown)
    print(f"\nreport: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
