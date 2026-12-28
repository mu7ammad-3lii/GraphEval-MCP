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
from pydantic import BaseModel, Field, field_validator

from src.config import Settings
from src.retrieval.models import EvidenceItem

logger = logging.getLogger("grapheval.llm")

_DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
_CODE_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)
_ALIAS_REF = re.compile(r"\[\s*([Ee]\d+(?:\s*[,;]\s*[Ee]\d+)*)\s*\]")
_INLINE_REF = re.compile(
    r"\[(?:(?:chunk|edge):[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}|path:[0-9a-fA-F]{24})\]"
)
_INVALID_ALIAS_REF = f"path:{'0' * 24}"

SYNTHESIS_SYSTEM_PROMPT = (
    "You are a grounded GraphRAG assistant. Use only the supplied evidence; "
    "never add outside knowledge or invent evidence aliases. Graph paths are "
    "written as Entity --RELATION--> Entity. Return a single JSON object: "
    '{"claims": [string], "confidence": number}. Each claim must be one concise, '
    "standalone fact that directly helps answer the question, supported by the "
    "evidence, with its evidence alias inline, for example "
    '"Vault issues a token [E1]." Every claim must cite at least one alias. Do not '
    "repeat facts or add background detail. If the evidence does not answer the "
    'question, return {"claims": [], "confidence": 0.0}.'
)
SYNTHESIS_PROMPT_VERSION = "synthesis-json-v1"


class Claim(BaseModel):
    text: str = Field(min_length=1)
    citation_ids: list[str] = Field(default_factory=list)


class SynthesisOutput(BaseModel):
    claims: list[str] = Field(default_factory=list)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)

    @field_validator("claims", mode="before")
    @classmethod
    def _coerce_claims(cls, value: object) -> object:
        if value is None:
            return []
        if not isinstance(value, list):
            return value
        rendered: list[str] = []
        for item in value:
            if isinstance(item, str):
                rendered.append(item)
            elif isinstance(item, dict):
                text = str(item.get("text", "")).strip()
                refs = item.get("citation_ids", item.get("citations", []))
                if isinstance(refs, str):
                    refs = [refs]
                elif not isinstance(refs, list):
                    refs = []
                markers = " ".join(
                    f"[{ref}]" for ref in refs if isinstance(ref, str) and ref.strip()
                )
                rendered.append(f"{text} {markers}".strip())
            else:
                rendered.append(str(item))
        return rendered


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
        claims = _claims_from_generated(output.claims, evidence)
        return SynthesisResult(
            answer=" ".join(claim.text for claim in claims),
            claims=claims,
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


def _collect_claim_refs(text: str, alias_map: dict[str, str]) -> tuple[str, list[str]]:
    refs: list[str] = []

    def replace_alias(match: re.Match[str]) -> str:
        for alias in re.split(r"\s*[,;]\s*", match.group(1)):
            refs.append(alias_map.get(alias.upper(), _INVALID_ALIAS_REF))
        return ""

    def replace_inline_ref(match: re.Match[str]) -> str:
        refs.append(match.group(0)[1:-1])
        return ""

    text = _ALIAS_REF.sub(replace_alias, text)
    text = _INLINE_REF.sub(replace_inline_ref, text)
    return text, refs


def _claims_from_generated(claims: Sequence[str], evidence: Sequence[EvidenceItem]) -> list[Claim]:
    """Resolve model-facing evidence aliases into canonical citation ids."""
    alias_map = {f"E{index}": item.evidence_id for index, item in enumerate(evidence, start=1)}
    resolved: list[Claim] = []
    for raw in claims:
        text, refs = _collect_claim_refs(str(raw), alias_map)
        clean = re.sub(r"\s+", " ", text)
        clean = re.sub(r"\s+([.,;:!?])", r"\1", clean).strip()
        if not clean:
            continue
        if not refs:
            refs.append(_INVALID_ALIAS_REF)
        resolved.append(Claim(text=clean, citation_ids=_dedupe(refs)))
    return _normalize_claim_citations(resolved, evidence)


def _dedupe(values: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        ordered.append(value)
    return ordered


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
        normalized.append(Claim(text=claim.text, citation_ids=_dedupe(citation_ids)))
    return normalized


def _api_key(settings: Settings) -> str:
    if settings.llm_provider == "openrouter":
        secret = settings.openrouter_api_key
    else:
        secret = settings.openai_api_key
    return secret.get_secret_value() if secret is not None else ""


def _messages(query: str, evidence: Sequence[EvidenceItem]) -> list[Any]:
    evidence_text = "\n".join(
        f"[E{index}] {item.text}" for index, item in enumerate(evidence, start=1)
    )
    count_label = f"E1..E{len(evidence)}" if evidence else "none"
    human = f"Question: {query}\n\nEvidence ({count_label}):\n{evidence_text or '(none)'}"
    return [SystemMessage(content=SYNTHESIS_SYSTEM_PROMPT), HumanMessage(content=human)]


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
