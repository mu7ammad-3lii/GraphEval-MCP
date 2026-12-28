"""Resumable on-disk synthesis cache for free-tier live benchmarks.

Unlike the committed ``recordings/synthesis.json`` fixtures used by the offline
CI gate, this cache is per provider/model, disposable, and keyed by everything
that can change a synthesis output (model, prompt version, query, evidence
set, temperature, max tokens).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from src.agent.llm import Claim, SynthesisProvider, SynthesisResult
from src.retrieval.models import EvidenceItem

from evals.config import PROJECT_ROOT
from evals.synthesis import evidence_fingerprint

logger = logging.getLogger("grapheval.live_cache")

LIVE_DIR = PROJECT_ROOT / "evals" / "results" / "live"
CACHE_DIR = LIVE_DIR / "cache"
CACHE_SCHEMA_VERSION = 1
_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")

Metadata = dict[str, object]


class CallCapReached(RuntimeError):
    """Raised before a new live call would exceed the configured call cap."""


class CacheMissError(RuntimeError):
    """Raised in cache-only mode when the requested synthesis is not cached."""


def model_slug(model: str) -> str:
    """Filesystem-safe identifier for a provider model id."""
    slug = _SAFE_NAME.sub("_", model.strip()).strip("_")
    return slug or "model"


def prompt_hash() -> str:
    """Hash the synthesis system prompt and prompt-format version."""
    from src.agent import llm as llm_module

    payload = f"{llm_module.SYNTHESIS_SYSTEM_PROMPT}\n{llm_module.SYNTHESIS_PROMPT_VERSION}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def live_cache_key(
    *,
    model: str,
    prompt_hash: str,
    query: str,
    evidence_ids: Sequence[str],
    temperature: float,
    max_tokens: int,
) -> str:
    """Stable key covering model, prompt version, query, evidence, and decoding params."""
    raw = json.dumps(
        [model, prompt_hash, query, sorted(evidence_ids), temperature, max_tokens],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def cache_path(
    provider: str,
    model: str,
    *,
    cache_dir: Path | None = None,
) -> Path:
    """Return ``<cache_dir>/<provider>/<model-slug>.json``."""
    root = cache_dir if cache_dir is not None else CACHE_DIR
    return root / model_slug(provider) / f"{model_slug(model)}.json"


def result_from_entry(model_id: str, entry: dict[str, Any]) -> SynthesisResult:
    claims = [Claim.model_validate(claim) for claim in entry.get("claims", [])]
    return SynthesisResult(
        answer=" ".join(claim.text for claim in claims),
        claims=claims,
        confidence=float(entry.get("confidence", 0.5)),
        model=model_id,
        prompt_tokens=int(entry.get("prompt_tokens", 0)),
        completion_tokens=int(entry.get("completion_tokens", 0)),
    )


class LiveCache:
    """JSON cache file with atomic save after every entry."""

    def __init__(
        self,
        *,
        provider: str,
        base_url: str,
        model: str,
        temperature: float,
        max_tokens: int,
        prompt_hash: str,
        path: Path | None = None,
    ) -> None:
        self.provider = provider
        self.base_url = base_url
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.prompt_hash = prompt_hash
        self.path = path if path is not None else cache_path(provider, model)
        self.entries: dict[str, dict[str, Any]] = {}
        self._load()

    def metadata(self) -> Metadata:
        return {
            "schema_version": CACHE_SCHEMA_VERSION,
            "provider": self.provider,
            "base_url": self.base_url,
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "prompt_hash": self.prompt_hash,
        }

    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            payload: Any = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            logger.warning("ignoring unreadable live cache %s: %s", self.path, exc)
            return
        if not isinstance(payload, dict):
            logger.warning("ignoring malformed live cache %s: expected an object", self.path)
            return
        current = self.metadata()
        mismatched = [key for key, expected in current.items() if payload.get(key) != expected]
        if mismatched:
            logger.warning(
                "live cache %s metadata mismatch on %s; starting with an empty cache",
                self.path,
                ", ".join(mismatched),
            )
            return
        raw_entries = payload.get("entries")
        if not isinstance(raw_entries, dict):
            logger.warning("ignoring malformed live cache %s: entries must be an object", self.path)
            return
        self.entries = {str(key): dict(value) for key, value in raw_entries.items()}

    def get(self, key: str) -> dict[str, Any] | None:
        entry = self.entries.get(key)
        return dict(entry) if entry is not None else None

    def put(self, key: str, entry: dict[str, Any]) -> None:
        self.entries[key] = entry
        self.save()

    def save(self) -> None:
        payload: dict[str, Any] = {**self.metadata(), "entries": self.entries}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(f"{self.path.suffix}.tmp")
        temporary.write_text(
            json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False),
            encoding="utf-8",
        )
        temporary.replace(self.path)


class ResumableSynthesis:
    """Caches live synthesis calls on disk and resumes across invocations."""

    def __init__(
        self,
        delegate: SynthesisProvider,
        *,
        cache: LiveCache,
        use_cache: bool = True,
        delay_seconds: float = 0.0,
        max_new_calls: int | None = None,
        cache_only: bool = False,
    ) -> None:
        self._delegate = delegate
        self._cache = cache
        self._use_cache = use_cache
        self._delay_seconds = delay_seconds
        self._max_new_calls = max_new_calls
        self._cache_only = cache_only
        self.cache_hits = 0
        self.cache_misses = 0
        self._case_cache_hit_ms = 0.0
        self._case_had_cache_hit = False
        self._case_had_live_call = False
        self._case_recorded_at: str | None = None

    @property
    def model(self) -> str:
        return self._cache.model

    @property
    def new_calls(self) -> int:
        """Number of synthesis calls sent to the live provider."""
        return self.cache_misses

    @property
    def case_cache_hit_ms(self) -> float:
        """Recorded model latency of cache hits seen during the current case."""
        return self._case_cache_hit_ms

    @property
    def case_had_cache_hit(self) -> bool:
        return self._case_had_cache_hit

    @property
    def case_had_live_call(self) -> bool:
        return self._case_had_live_call

    @property
    def case_recorded_at(self) -> str | None:
        """ISO timestamp of the latest cached response seen during the current case."""
        return self._case_recorded_at

    def begin_case(self) -> None:
        """Reset per-case counters before evaluating one case/mode."""
        self._case_cache_hit_ms = 0.0
        self._case_had_cache_hit = False
        self._case_had_live_call = False
        self._case_recorded_at = None

    def _key(self, query: str, evidence: Sequence[EvidenceItem]) -> str:
        return live_cache_key(
            model=self._cache.model,
            prompt_hash=self._cache.prompt_hash,
            query=query,
            evidence_ids=[item.evidence_id for item in evidence],
            temperature=self._cache.temperature,
            max_tokens=self._cache.max_tokens,
        )

    async def synthesize(self, query: str, evidence: Sequence[EvidenceItem]) -> SynthesisResult:
        key = self._key(query, evidence)
        if self._use_cache:
            entry = self._cache.get(key)
            if entry is not None:
                self.cache_hits += 1
                self._case_had_cache_hit = True
                self._case_cache_hit_ms += float(entry.get("latency_ms", 0.0))
                self._case_recorded_at = str(entry.get("recorded_at") or "") or None
                return result_from_entry(self._cache.model, entry)

        if self._cache_only:
            raise CacheMissError(
                f"no cached synthesis for model {self._cache.model!r} "
                f"(query: {query[:80]!r}); run the live benchmark first or export "
                "from recorded fixtures"
            )

        if self._max_new_calls is not None and self.cache_misses >= self._max_new_calls:
            raise CallCapReached(
                f"live call cap reached ({self.cache_misses}/{self._max_new_calls}); "
                "rerun the same command to resume"
            )

        started = time.perf_counter()
        result = await self._delegate.synthesize(query, evidence)
        latency_ms = (time.perf_counter() - started) * 1000.0
        recorded_at = datetime.now(UTC).isoformat()
        self._case_recorded_at = recorded_at
        self._cache.put(
            key,
            {
                "query": query,
                "evidence_fingerprint": evidence_fingerprint(evidence),
                "evidence_ids": sorted(item.evidence_id for item in evidence),
                "claims": [claim.model_dump(mode="json") for claim in result.claims],
                "confidence": result.confidence,
                "prompt_tokens": result.prompt_tokens,
                "completion_tokens": result.completion_tokens,
                "latency_ms": round(latency_ms, 3),
                "recorded_at": recorded_at,
                "attempts": 1,
            },
        )
        self.cache_misses += 1
        self._case_had_live_call = True
        if self._delay_seconds > 0:
            await asyncio.sleep(self._delay_seconds)
        return result
