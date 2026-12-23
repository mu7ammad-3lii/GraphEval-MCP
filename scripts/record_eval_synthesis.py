"""Record live OpenRouter synthesis for the deterministic eval replay fixture."""

from __future__ import annotations

import asyncio
import json
import logging
import os
from typing import Any

from evals.config import EVAL_TENANT, SuitePaths, eval_settings, live_settings, suite_paths
from evals.corpus import load_corpus, load_golden
from evals.harness import build_stack, ingest_corpus, make_agent, make_vector_agent, reset_storage
from evals.synthesis import RecordingSynthesis
from openai import LengthFinishReasonError, RateLimitError
from src.agent.graph import HybridAgent
from src.agent.llm import LangChainSynthesis

logger = logging.getLogger("grapheval.record_eval_synthesis")
_RECORD_DELAY_SECONDS = float(os.environ.get("RECORD_DELAY_SECONDS", "5"))


def _load_existing(paths: SuitePaths, model_id: str) -> dict[str, dict[str, Any]]:
    if not paths.synthesis_recordings_path.exists():
        return {}
    payload: dict[str, Any] = json.loads(
        paths.synthesis_recordings_path.read_text(encoding="utf-8")
    )
    if payload.get("model_id") != model_id:
        logger.warning("ignoring existing recordings for model %s", payload.get("model_id"))
        return {}
    entries = payload.get("entries")
    if not isinstance(entries, dict):
        return {}
    return {str(key): dict(value) for key, value in entries.items()}


async def _query_with_retry(agent: HybridAgent, query: str, case_id: str) -> None:
    for attempt in range(1, 9):
        try:
            await asyncio.wait_for(agent.aquery(EVAL_TENANT, query), timeout=180.0)
            return
        except TimeoutError:
            delay = min(60, 5 * attempt)
            logger.warning(
                "query timed out for %s (attempt %s): retrying in %ss",
                case_id,
                attempt,
                delay,
            )
            await asyncio.sleep(delay)
        except RateLimitError as exc:
            delay = min(60, 5 * attempt)
            logger.warning(
                "rate limited on %s (attempt %s): retrying in %ss", case_id, attempt, delay
            )
            logger.debug("rate limit detail: %s", exc)
            await asyncio.sleep(delay)
        except LengthFinishReasonError as exc:
            delay = min(60, 5 * attempt)
            logger.warning(
                "length finish on %s (attempt %s): retrying in %ss", case_id, attempt, delay
            )
            logger.debug("length detail: %s", exc)
            await asyncio.sleep(delay)
        except ValueError as exc:
            if "could not parse synthesis output" not in str(exc):
                raise
            delay = min(60, 5 * attempt)
            logger.warning(
                "unparseable synthesis for %s (attempt %s): retrying in %ss",
                case_id,
                attempt,
                delay,
            )
            await asyncio.sleep(delay)
    raise RuntimeError(f"could not record synthesis for {case_id} after retries")


async def _record() -> int:
    settings = eval_settings()
    live = live_settings()
    paths = suite_paths()
    recorder = RecordingSynthesis(
        LangChainSynthesis(live),
        model_id=live.llm_model,
        existing=_load_existing(paths, live.llm_model),
    )
    stack = build_stack(settings=settings)
    try:
        reset_storage(stack)
        ingest_corpus(stack, load_corpus(paths.corpus_path))
    except Exception:
        stack.close()
        raise

    cases = [case for case in load_golden(paths.golden_path).cases if case.category != "governance"]
    try:
        for mode in ("HYBRID_GRAPH", "VECTOR_ONLY"):
            agent = (
                make_vector_agent(stack, recorder)
                if mode == "VECTOR_ONLY"
                else make_agent(stack, recorder, mode=mode)
            )
            for case in cases:
                before = len(recorder.entries)
                logger.info("recording mode=%s case=%s", mode, case.id)
                await _query_with_retry(agent, case.query, case.id)
                recorder.save(paths.synthesis_recordings_path)
                if len(recorder.entries) == before:
                    logger.info("replayed existing synthesis for %s", case.id)
                else:
                    logger.info("captured new synthesis for %s", case.id)
                    await asyncio.sleep(_RECORD_DELAY_SECONDS)
    finally:
        stack.close()
    return len(recorder.entries)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    count = asyncio.run(_record())
    logger.info(
        "saved %s recorded syntheses to %s",
        count,
        suite_paths().synthesis_recordings_path,
    )


if __name__ == "__main__":
    main()
