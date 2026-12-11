"""LLM synthesis providers.

The live provider speaks the OpenAI chat-completions protocol, so it works
against OpenAI or OpenRouter. Free OpenRouter models are used in ``json_text``
mode with tolerant parsing because tool/JSON-schema support varies.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from openai import BadRequestError
from pydantic import BaseModel, Field

from src.config import Settings
from src.retrieval.models import EvidenceItem

logger = logging.getLogger("grapheval.llm")

_DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
_CODE_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


class Claim(BaseModel):
    text: str = Field(min_length=1)
    citation_ids: list[str] = Field(default_factory=list)


class SynthesisOutput(BaseModel):
    answer: str = Field(min_length=1)
    claims: list[Claim] = Field(default_factory=list)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)


@dataclass(frozen=True, slots=True)
class SynthesisResult:
    answer: str
    claims: list[Claim] = field(default_factory=list)
    confidence: float = 0.5
    model: str = "fake"
    prompt_tokens: int = 0
    completion_tokens: int = 0


class SynthesisProvider(Protocol):
    async def synthesize(self, query: str, evidence: Sequence[EvidenceItem]) -> SynthesisResult: ...


class FakeSynthesis:
    """Deterministic, network-free synthesis for tests and offline CI."""

    def __init__(
        self,
        *,
        answer: str | None = None,
        citation_ids: list[str] | None = None,
        confidence: float = 0.9,
    ) -> None:
        self._answer = answer
        self._citation_ids = citation_ids
        self._confidence = confidence

    async def synthesize(self, query: str, evidence: Sequence[EvidenceItem]) -> SynthesisResult:
        citations = (
            self._citation_ids
            if self._citation_ids is not None
            else [item.evidence_id for item in evidence[:1]]
        )
        answer = self._answer or f"Answer for: {query}"
        return SynthesisResult(
            answer=answer,
            claims=[Claim(text=answer, citation_ids=citations)],
            confidence=self._confidence,
            model="fake",
            prompt_tokens=len(query.split()),
            completion_tokens=len(answer.split()),
        )


class LangChainSynthesis:
    """ChatOpenAI-backed synthesis with strict JSON/structured output."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        model = settings.llm_model
        api_key = _api_key(settings)
        base_url = settings.llm_base_url
        if settings.llm_provider == "openrouter" and not base_url:
            base_url = _DEFAULT_OPENROUTER_BASE_URL
        self._llm = ChatOpenAI(
            model=model,
            api_key=api_key,
            base_url=base_url,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
            timeout=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
        )

    async def synthesize(self, query: str, evidence: Sequence[EvidenceItem]) -> SynthesisResult:
        messages = _messages(query, evidence)
        if self._settings.llm_structured_method == "json_text":
            output, response = await self._json_text(messages)
        else:
            structured = self._llm.with_structured_output(
                SynthesisOutput, method=self._settings.llm_structured_method
            )
            structured_output = await structured.ainvoke(messages)
            output = SynthesisOutput.model_validate(structured_output)
            response = None

        prompt_tokens, completion_tokens = _usage(response)
        return SynthesisResult(
            answer=output.answer,
            claims=_normalize_claim_citations(output.claims, evidence),
            confidence=output.confidence,
            model=self._settings.llm_model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

    async def _json_text(self, messages: list[Any]) -> tuple[SynthesisOutput, Any]:
        last_error: Exception | None = None
        request: Any = self._llm.bind(response_format={"type": "json_object"})
        for attempt in range(2):
            try:
                response = await request.ainvoke(messages)
            except BadRequestError:
                request = self._llm
                response = await request.ainvoke(messages)
            content = _text_content(response.content)
            try:
                return SynthesisOutput.model_validate(extract_json(content)), response
            except Exception as exc:  # pragma: no cover - model dependent
                last_error = exc
                logger.warning("synthesis JSON parse attempt %s failed: %s", attempt + 1, exc)
        raise ValueError(f"could not parse synthesis output: {last_error}")


def build_synthesis_provider(settings: Settings) -> SynthesisProvider:
    if settings.llm_provider == "fake":
        return FakeSynthesis()
    return LangChainSynthesis(settings)


def extract_json(text: str) -> dict[str, Any]:
    """Extract the first balanced JSON object from a free-form model response."""
    fenced = _CODE_FENCE.search(text)
    candidate = fenced.group(1) if fenced else text
    try:
        return json.loads(candidate)  # type: ignore[no-any-return]
    except json.JSONDecodeError:
        pass
    start = candidate.find("{")
    if start < 0:
        raise ValueError("no JSON object found in synthesis output")
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(candidate)):
        char = candidate[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return json.loads(candidate[start : index + 1])  # type: ignore[no-any-return]
    raise ValueError("unbalanced JSON object in synthesis output")


def _normalize_claim_citations(
    claims: Sequence[Claim], evidence: Sequence[EvidenceItem]
) -> list[Claim]:
    """Map bare evidence UUIDs back to their canonical prefixed citation id."""
    suffix_map: dict[str, str] = {}
    collisions: set[str] = set()
    for item in evidence:
        suffix = item.evidence_id.rsplit(":", 1)[-1]
        if suffix in suffix_map and suffix_map[suffix] != item.evidence_id:
            collisions.add(suffix)
        suffix_map[suffix] = item.evidence_id
    known = {item.evidence_id for item in evidence}

    normalized: list[Claim] = []
    for claim in claims:
        citation_ids: list[str] = []
        for citation in claim.citation_ids:
            if citation in known:
                citation_ids.append(citation)
            elif citation in suffix_map and citation not in collisions:
                citation_ids.append(suffix_map[citation])
            else:
                citation_ids.append(citation)
        normalized.append(Claim(text=claim.text, citation_ids=citation_ids))
    return normalized


def _api_key(settings: Settings) -> str:
    if settings.llm_provider == "openrouter":
        secret = settings.openrouter_api_key
    else:
        secret = settings.openai_api_key
    return secret.get_secret_value() if secret is not None else ""


def _messages(query: str, evidence: Sequence[EvidenceItem]) -> list[Any]:
    evidence_text = "\n".join(
        f"[{item.evidence_id}] ({item.source_type}) {item.text}" for item in evidence
    )
    system = (
        "You are a careful GraphRAG assistant. Answer only from the supplied "
        "evidence. Every factual claim must cite one or more evidence ids copied "
        "exactly from the brackets. Respond with a single JSON object of the form "
        '{"answer": string, "claims": [{"text": string, "citation_ids": '
        '[string]}], "confidence": number}. Do not invent evidence ids.'
    )
    human = f"Question: {query}\n\nEvidence:\n{evidence_text or '(none)'}"
    return [SystemMessage(content=system), HumanMessage(content=human)]


def _text_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return "".join(parts)
    return str(content)


def _usage(response: Any) -> tuple[int, int]:
    if response is None:
        return 0, 0
    usage = getattr(response, "usage_metadata", None)
    if isinstance(usage, dict):
        return int(usage.get("input_tokens", 0) or 0), int(usage.get("output_tokens", 0) or 0)
    metadata = getattr(response, "response_metadata", {}) or {}
    token_usage = metadata.get("token_usage") or {}
    return int(token_usage.get("prompt_tokens", 0) or 0), int(
        token_usage.get("completion_tokens", 0) or 0
    )
