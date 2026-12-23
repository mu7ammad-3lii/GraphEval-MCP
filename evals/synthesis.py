"""Recorded synthesis replay and recording helpers for deterministic evaluation."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from src.agent.llm import Claim, SynthesisProvider, SynthesisResult
from src.retrieval.models import EvidenceItem

from evals.config import suite_paths


def synthesis_key(model_id: str, query: str, evidence: Sequence[EvidenceItem]) -> str:
    ids = ",".join(sorted(item.evidence_id for item in evidence))
    return hashlib.sha256(f"{model_id}:{query}:{ids}".encode()).hexdigest()


def evidence_fingerprint(evidence: Sequence[EvidenceItem]) -> str:
    ids = ",".join(sorted(item.evidence_id for item in evidence))
    return hashlib.sha256(ids.encode("utf-8")).hexdigest()


class ReplaySynthesis:
    """Returns recorded model output for a query/evidence pair."""

    def __init__(self, path: Path | None = None) -> None:
        resolved = path if path is not None else suite_paths().synthesis_recordings_path
        self._path = resolved
        if not resolved.exists():
            raise FileNotFoundError(
                f"synthesis recordings not found at {resolved}; run `make record-eval-synthesis`"
            )
        payload: dict[str, Any] = json.loads(resolved.read_text(encoding="utf-8"))
        self._model_id = str(payload["model_id"])
        raw_entries = payload["entries"]
        if not isinstance(raw_entries, dict):
            raise ValueError("synthesis recordings entries must be an object")
        self._entries: dict[str, dict[str, Any]] = {
            str(key): dict(value) for key, value in raw_entries.items()
        }

    @property
    def model_id(self) -> str:
        return self._model_id

    async def synthesize(self, query: str, evidence: Sequence[EvidenceItem]) -> SynthesisResult:
        key = synthesis_key(self._model_id, query, evidence)
        entry = self._entries.get(key)
        if entry is None:
            raise KeyError(
                f"no recorded synthesis for query {query!r} with the current evidence set; "
                "run `make record-eval-synthesis` after changing retrieval"
            )
        return _result_from_entry(self._model_id, entry)


class RecordingSynthesis:
    """Delegates to a live provider and captures its raw output."""

    def __init__(
        self,
        delegate: SynthesisProvider,
        *,
        model_id: str,
        existing: dict[str, dict[str, Any]] | None = None,
    ) -> None:
        self._delegate = delegate
        self._model_id = model_id
        self.entries: dict[str, dict[str, Any]] = dict(existing or {})
        self.fingerprints: dict[str, str] = {}

    @property
    def model_id(self) -> str:
        return self._model_id

    async def synthesize(self, query: str, evidence: Sequence[EvidenceItem]) -> SynthesisResult:
        key = synthesis_key(self._model_id, query, evidence)
        existing = self.entries.get(key)
        if existing is not None:
            return _result_from_entry(self._model_id, existing)
        result = await self._delegate.synthesize(query, evidence)
        self.entries[key] = {
            "query": query,
            "evidence_fingerprint": evidence_fingerprint(evidence),
            "answer": result.answer,
            "claims": [claim.model_dump(mode="json") for claim in result.claims],
            "confidence": result.confidence,
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
        }
        return result

    def save(self, path: Path | None = None) -> None:
        target = path if path is not None else suite_paths().synthesis_recordings_path
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": 1,
            "model_id": self._model_id,
            "entries": self.entries,
        }
        temporary = target.with_suffix(f"{target.suffix}.tmp")
        temporary.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
        temporary.replace(target)


def _result_from_entry(model_id: str, entry: dict[str, Any]) -> SynthesisResult:
    claims = [Claim.model_validate(claim) for claim in entry.get("claims", [])]
    return SynthesisResult(
        # Claims are the sole source of answer prose; stale recorded ``answer``
        # fields are ignored so unverified text can never leak into a response.
        answer=" ".join(claim.text for claim in claims),
        claims=claims,
        confidence=float(entry.get("confidence", 0.5)),
        model=model_id,
        prompt_tokens=int(entry.get("prompt_tokens", 0)),
        completion_tokens=int(entry.get("completion_tokens", 0)),
    )
