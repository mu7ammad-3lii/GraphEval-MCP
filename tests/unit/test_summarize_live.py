import json
from pathlib import Path

from scripts.summarize_live import (
    load_reports,
    main,
    render_markdown,
    summarize_reports,
)


def _write_report(
    path: Path,
    *,
    status: str,
    cases: list[dict[str, object]],
    model: str = "test-model",
    remaining_calls: int = 0,
) -> None:
    payload = {
        "schema_version": 1,
        "generated_at": "2026-12-28T00:00:00+00:00",
        "corpus_schema_version": 1,
        "corpus_hash": "abc",
        "embedding_model": "openai/text-embedding-3-small",
        "modes": [],
        "cases": cases,
        "metadata": {
            "suite": "acme",
            "provider": "gemini",
            "model": model,
            "status": status,
            "remaining_calls": remaining_calls,
        },
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def _case(case_id: str, mode: str, **overrides: object) -> dict[str, object]:
    case: dict[str, object] = {
        "case_id": case_id,
        "category": "single_hop",
        "mode": mode,
        "query": "What?",
        "answer": "Because.",
        "correctness": True,
        "required_fact_coverage": 1.0,
        "citation_precision": 1.0,
        "citation_recall": 1.0,
        "prompt_tokens": 100,
        "completion_tokens": 20,
        "latency_ms": 50.0,
    }
    case.update(overrides)
    return case


def test_load_and_summarize_reports_skips_partial_and_marks_failures(tmp_path: Path) -> None:
    _write_report(
        tmp_path / "acme.json",
        status="complete",
        cases=[
            _case("ok", "HYBRID_GRAPH"),
            _case(
                "bad",
                "HYBRID_GRAPH",
                correctness=False,
                required_fact_coverage=0.5,
                citation_precision=0.5,
                citation_recall=0.5,
            ),
            _case("vec", "VECTOR_ONLY", prompt_tokens=200),
        ],
    )
    _write_report(
        tmp_path / "partial.json",
        status="partial",
        cases=[_case("x", "HYBRID_GRAPH")],
        model="partial-model",
    )
    _write_report(
        tmp_path / "incomplete.json",
        status="complete",
        cases=[_case("x", "HYBRID_GRAPH")],
        model="incomplete-model",
        remaining_calls=2,
    )

    complete, partial = load_reports(tmp_path)
    assert len(complete) == 1
    assert len(partial) == 2

    summary = summarize_reports(complete)
    assert summary["failures"]["acme"][0]["case_id"] == "bad"
    hybrid = summary["reports"][0]["modes"]["HYBRID_GRAPH"]
    assert hybrid["correct"] == 1
    assert hybrid["evaluated"] == 2
    assert hybrid["correctness"] == 0.5
    assert hybrid["fact_coverage"] == 0.75
    assert hybrid["correctness_ci"][0] < 0.5 < hybrid["correctness_ci"][1]
    assert hybrid["refusal_accuracy"] == 1.0

    markdown = render_markdown(summary)
    assert "gemini / test-model" in markdown
    assert "HYBRID_GRAPH" in markdown
    assert "`bad`" in markdown

    out = tmp_path / "summary.md"
    assert main(["--dir", str(tmp_path), "--out", str(out)]) == 0
    assert "### Acme Cloud" in out.read_text(encoding="utf-8")
