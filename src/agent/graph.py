"""Step-capped LangGraph agent: route -> retrieve -> synthesize -> verify.

The verifier is deterministic. It only accepts citations whose UUID appears in
the retrieved ``EvidenceItem`` set, strips unsupported claims, and permits at
most one targeted re-retrieval pass before returning an uncertainty notice.
"""

from __future__ import annotations

import re
from typing import Any, TypedDict
from uuid import UUID

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from src.agent.decision import DecisionContext, DecisionProvider, DecisionResult
from src.agent.grounding import grounding_gaps
from src.agent.llm import Claim, SynthesisProvider, SynthesisResult
from src.config import Settings
from src.ingestion.identity import unresolved_query_version_identities
from src.retrieval.hybrid import HybridRetriever, _content_tokens
from src.retrieval.models import EvidenceItem, HybridContext, LinkResult
from src.telemetry.otel import query_attributes, record_llm_usage, span
from src.telemetry.pricing import estimate_cost_usd

_CITATION = re.compile(
    r"\[(?:(chunk|edge):([0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
    r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12})|path:([0-9a-fA-F]{24}))\]"
)
_UNCERTAINTY = (
    "Uncertainty notice: one or more claims could not be verified against the "
    "retrieved evidence and were removed."
)
_NO_EVIDENCE = (
    "I could not verify any claims against the retrieved evidence. Please "
    "rephrase the question or provide more authoritative documents."
)


class AgentState(TypedDict, total=False):
    tenant_id: UUID
    query: str
    caller_id: str
    hops: int
    top_k: int
    linked: LinkResult
    decision: DecisionResult
    context: HybridContext
    evidence: tuple[EvidenceItem, ...]
    synthesis: SynthesisResult
    answer: str
    claims: list[Claim]
    citations: list[str]
    retrieval_attempts: int
    missing_chunk_ids: list[UUID]
    missing_edge_ids: list[UUID]
    verifier_flag: bool
    insufficient_evidence: bool
    usage: dict[str, Any]


class Citation(BaseModel):
    citation_id: str
    source_type: str
    text: str


class AgentResponse(BaseModel):
    answer: str
    claims: list[Claim] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    evidence: list[dict[str, Any]] = Field(default_factory=list)
    linked_entities: list[dict[str, Any]] = Field(default_factory=list)
    decision: dict[str, Any]
    verifier_flag: bool = False
    insufficient_evidence: bool = False
    retrieval_attempts: int = 0
    usage: dict[str, Any] = Field(default_factory=dict)
    token_estimate: int = 0
    truncated: bool = False
    max_vector_similarity: float = 0.0


class HybridAgent:
    """Compiles and runs the bounded retrieval/synthesis/verification graph."""

    def __init__(
        self,
        *,
        retriever: HybridRetriever,
        decision: DecisionProvider,
        synthesis: SynthesisProvider,
        settings: Settings,
    ) -> None:
        self._retriever = retriever
        self._decision = decision
        self._synthesis = synthesis
        self._settings = settings
        self._graph = self._build_graph()

    def _build_graph(self) -> Any:
        builder = StateGraph(AgentState)
        builder.add_node("router", self._router)
        builder.add_node("refuse", self._refuse)
        builder.add_node("retrieve", self._retrieve)
        builder.add_node("synthesize", self._synthesize)
        builder.add_node("verify", self._verify)
        builder.add_node("re_retrieve", self._re_retrieve)

        builder.add_edge(START, "router")
        builder.add_conditional_edges(
            "router",
            self._after_router,
            {"retrieve": "retrieve", "refuse": "refuse"},
        )
        builder.add_conditional_edges(
            "retrieve",
            self._after_retrieve,
            {"synthesize": "synthesize", "refuse": "refuse"},
        )
        builder.add_edge("synthesize", "verify")
        builder.add_conditional_edges(
            "verify",
            self._after_verify,
            {"re_retrieve": "re_retrieve", "finish": END},
        )
        builder.add_edge("re_retrieve", "synthesize")
        builder.add_edge("refuse", END)
        return builder.compile()

    async def aquery(
        self,
        tenant_id: UUID,
        query: str,
        *,
        hops: int | None = None,
        top_k: int | None = None,
        caller_id: str = "api",
    ) -> AgentResponse:
        initial: AgentState = {
            "tenant_id": tenant_id,
            "query": query,
            "caller_id": caller_id,
            "hops": hops if hops is not None else self._settings.retrieval_default_hops,
            "top_k": top_k if top_k is not None else self._settings.retrieval_vector_top_k,
            "retrieval_attempts": 0,
        }
        with span("agent.run", attributes=query_attributes(query)):
            final: AgentState = await self._graph.ainvoke(initial, config={"recursion_limit": 8})
        return _to_response(final)

    def _router(self, state: AgentState) -> AgentState:
        linked = self._retriever.link(state["tenant_id"], state["query"])
        decision = self._decision.evaluate(_decision_context(state, linked))
        return {"linked": linked, "decision": decision}

    def _retrieve(self, state: AgentState) -> AgentState:
        decision = state["decision"]
        context = self._retriever.search(
            state["tenant_id"],
            state["query"],
            hops=state["hops"],
            top_k=state["top_k"],
            vector_only=decision.retrieval_mode == "VECTOR_ONLY",
            alpha=decision.alpha,
            linked=state["linked"],
        )
        return {"context": context, "evidence": context.items}

    async def _synthesize(self, state: AgentState) -> AgentState:
        usage: dict[str, Any] = {}
        with span(
            "llm.synthesize",
            attributes={
                "llm.evidence_items": len(state.get("evidence", ())),
                "llm.provider": self._settings.llm_provider,
            },
        ) as current:
            result = await self._synthesis.synthesize(state["query"], state.get("evidence", ()))
            record_llm_usage(
                current,
                model=result.model,
                prompt_tokens=result.prompt_tokens,
                completion_tokens=result.completion_tokens,
            )
            usage = {
                "model": result.model,
                "prompt_tokens": result.prompt_tokens,
                "completion_tokens": result.completion_tokens,
                "cost_usd": estimate_cost_usd(
                    result.model, result.prompt_tokens, result.completion_tokens
                ),
            }
        return {"synthesis": result, "usage": usage}

    def _verify(self, state: AgentState) -> AgentState:
        with span("agent.verify") as current:
            synthesis = state["synthesis"]
            evidence = state.get("evidence", ())
            valid = _valid_ids(evidence)
            attempts = int(state.get("retrieval_attempts", 0))
            kept: list[Claim] = []
            missing_chunk: set[UUID] = set()
            missing_edge: set[UUID] = set()
            dropped = False
            grounding_rejected = 0

            for claim in synthesis.claims:
                refs = _claim_refs(claim)
                if not refs:
                    dropped = True
                    continue
                invalid_refs = [ref for ref in refs if ref not in valid]
                if invalid_refs:
                    dropped = True
                    for ref in invalid_refs:
                        kind, value = ref.split(":", 1)
                        if kind not in {"chunk", "edge"}:
                            continue
                        try:
                            identifier = UUID(value)
                        except ValueError:
                            continue
                        if kind == "chunk":
                            missing_chunk.add(identifier)
                        else:
                            missing_edge.add(identifier)
                    continue
                narrowed_refs = _narrow_claim_refs(claim, refs, evidence, query=state["query"])
                cited_texts = _evidence_texts_for_refs(evidence, narrowed_refs)
                gaps = grounding_gaps(claim.text, cited_texts, state["query"])
                if gaps and narrowed_refs != refs:
                    cited_texts = _evidence_texts_for_refs(evidence, refs)
                    gaps = grounding_gaps(claim.text, cited_texts, state["query"])
                    if not gaps:
                        narrowed_refs = refs
                if gaps:
                    dropped = True
                    grounding_rejected += 1
                    continue
                kept.append(Claim(text=claim.text, citation_ids=narrowed_refs))

            kept = _dedupe_claims(kept)
            if dropped and attempts < 1 and (missing_chunk or missing_edge):
                current.set_attribute("verify.reretrieve", True)
                current.set_attribute("verify.grounding_rejected", grounding_rejected)
                return {
                    "retrieval_attempts": attempts + 1,
                    "missing_chunk_ids": sorted(missing_chunk),
                    "missing_edge_ids": sorted(missing_edge),
                    "verifier_flag": True,
                }

            citations = sorted({ref for claim in kept for ref in _claim_refs(claim)})
            current.set_attribute("verify.citations", len(citations))
            current.set_attribute("verify.dropped", dropped)
            current.set_attribute("verify.grounding_rejected", grounding_rejected)

            rendered = " ".join(claim.text.strip() for claim in kept if claim.text.strip())
            if dropped:
                answer = f"{rendered}\n\n{_UNCERTAINTY}" if rendered else _NO_EVIDENCE
            else:
                answer = rendered or _NO_EVIDENCE

            return {
                "answer": answer,
                "claims": kept,
                "citations": citations,
                "verifier_flag": dropped,
                "insufficient_evidence": not kept,
                "missing_chunk_ids": [],
                "missing_edge_ids": [],
            }

    def _re_retrieve(self, state: AgentState) -> AgentState:
        new_items = self._retriever.fetch_evidence(
            state["tenant_id"],
            chunk_ids=state.get("missing_chunk_ids", []),
            edge_ids=state.get("missing_edge_ids", []),
        )
        merged: dict[str, EvidenceItem] = {
            item.evidence_id: item for item in state.get("evidence", ())
        }
        for item in new_items:
            merged[item.evidence_id] = item
        return {
            "evidence": tuple(merged.values()),
            "missing_chunk_ids": [],
            "missing_edge_ids": [],
        }

    def _refuse(self, state: AgentState) -> AgentState:
        return {
            "answer": _NO_EVIDENCE,
            "claims": [],
            "citations": [],
            "verifier_flag": True,
            "insufficient_evidence": True,
        }

    def _after_router(self, state: AgentState) -> str:
        if state["decision"].governance == "REJECT_INSUFFICIENT_EVIDENCE":
            return "refuse"
        return "retrieve"

    def _after_retrieve(self, state: AgentState) -> str:
        context = state.get("context")
        if context is None or not context.items:
            return "refuse"
        linked = state.get("linked")
        linked_names = (
            [entity.canonical_name for entity in linked.entities] if linked is not None else []
        )
        if unresolved_query_version_identities(state["query"], linked_names):
            return "refuse"
        if context.max_vector_similarity >= self._settings.retrieval_min_similarity:
            return "synthesize"
        has_graph_evidence = any(item.source_type == "edge" for item in context.items)
        return "synthesize" if has_graph_evidence else "refuse"

    def _after_verify(self, state: AgentState) -> str:
        if state.get("missing_chunk_ids") or state.get("missing_edge_ids"):
            return "re_retrieve"
        return "finish"


def _decision_context(state: AgentState, linked: LinkResult) -> DecisionContext:
    return DecisionContext(
        tenant_id=state["tenant_id"],
        query=state["query"],
        intent_type="lookup",
        mutating=False,
        entity_link_confidence=linked.confidence,
        resolved_entity_count=len(linked.entities),
        hops_requested=state.get("hops", 2),
        caller_id=state.get("caller_id", "api"),
    )


def _valid_ids(evidence: tuple[EvidenceItem, ...]) -> set[str]:
    valid: set[str] = set()
    for item in evidence:
        if _CITATION.fullmatch(f"[{item.evidence_id}]"):
            valid.add(item.evidence_id)
        for chunk_id in item.chunk_ids:
            valid.add(f"chunk:{chunk_id}")
        for edge_id in item.edge_ids:
            valid.add(f"edge:{edge_id}")
    return valid


def _evidence_texts_for_refs(evidence: tuple[EvidenceItem, ...], refs: list[str]) -> list[str]:
    texts: list[str] = []
    for ref in refs:
        kind, value = ref.split(":", 1)
        identifier: UUID | None = None
        if kind in {"chunk", "edge"}:
            try:
                identifier = UUID(value)
            except ValueError:
                continue
        for item in evidence:
            matches = item.evidence_id == ref
            if not matches and identifier is not None:
                if kind == "chunk":
                    matches = identifier in item.chunk_ids
                else:
                    matches = identifier in item.edge_ids
            if matches:
                texts.append(item.text)
    return texts


def _narrow_claim_refs(
    claim: Claim,
    refs: list[str],
    evidence: tuple[EvidenceItem, ...],
    *,
    query: str,
) -> list[str]:
    """Translate broad path citations into the matching edge segment.

    A path citation expands to every edge and backing chunk in the chain, which
    over-cites unrelated relationships when the model cites a traversal that
    contains only some of the claim entities. Keep direct chunk/edge refs,
    narrow each path to the contiguous edge span between mentioned entities (or
    the best-matching adjacent edge), and add each selected edge's backing
    chunk as supporting evidence. Fall back to the original refs when the
    narrowed set cannot satisfy deterministic grounding.
    """
    claim_tokens = _content_tokens(claim.text)
    narrowed: list[str] = []
    for ref in refs:
        if not ref.startswith("path:"):
            narrowed.append(ref)
            continue
        item = next((entry for entry in evidence if entry.evidence_id == ref), None)
        if item is None:
            narrowed.append(ref)
            continue
        selected = _narrow_path_edges(item, claim_tokens)
        if selected:
            narrowed.extend(_path_edge_refs(selected))
        else:
            narrowed.append(ref)
    result = _dedupe(narrowed)
    if not result:
        return refs
    cited_texts = _evidence_texts_for_refs(evidence, result)
    if grounding_gaps(claim.text, cited_texts, query):
        return refs
    return result


def _narrow_path_edges(item: EvidenceItem, claim_tokens: set[str]) -> list[dict[str, str | None]]:
    edges = _path_edges(item)
    if not edges:
        return []
    node_names: list[str] = []
    first_source = edges[0].get("source")
    if isinstance(first_source, str) and first_source:
        node_names.append(first_source)
    for edge in edges:
        target = edge.get("target")
        if isinstance(target, str) and target:
            node_names.append(target)

    mentioned = [
        index
        for index, name in enumerate(node_names)
        if (node_tokens := _content_tokens(name)) and node_tokens <= claim_tokens
    ]
    selected_indices: list[int] = []
    if len(mentioned) >= 2:
        selected_indices = list(range(min(mentioned), max(mentioned)))
    else:
        adjacent: list[int]
        if len(mentioned) == 1:
            position = mentioned[0]
            adjacent = [index for index in (position - 1, position) if 0 <= index < len(edges)]
        else:
            adjacent = list(range(len(edges)))
        scored = [
            (len(claim_tokens & _content_tokens(_path_edge_text(edges[index]))), index)
            for index in adjacent
        ]
        if scored:
            best_score, best_index = max(scored, key=lambda item: (item[0], -item[1]))
            if best_score > 0:
                selected_indices = [best_index]
    if not selected_indices:
        if len(mentioned) >= 2:
            return []
        score_all = [
            (len(claim_tokens & _content_tokens(_path_edge_text(edge))), index)
            for index, edge in enumerate(edges)
        ]
        best_score, best_index = max(score_all, key=lambda item: (item[0], -item[1]))
        if best_score > 0:
            selected_indices = [best_index]
    return [edges[index] for index in selected_indices]


def _path_edges(item: EvidenceItem) -> list[dict[str, str | None]]:
    raw = item.metadata.get("edges")
    if not isinstance(raw, list):
        return []
    edges: list[dict[str, str | None]] = []
    for entry in raw:
        if not isinstance(entry, dict):
            continue
        edge_id = entry.get("edge_id")
        source = entry.get("source")
        relation = entry.get("relation_type")
        target = entry.get("target")
        chunk_id = entry.get("chunk_id")
        if not (
            isinstance(edge_id, str)
            and isinstance(source, str)
            and isinstance(relation, str)
            and isinstance(target, str)
        ):
            continue
        edges.append(
            {
                "edge_id": edge_id,
                "source": source,
                "relation_type": relation,
                "target": target,
                "chunk_id": chunk_id if isinstance(chunk_id, str) else None,
            }
        )
    return edges


def _path_edge_text(edge: dict[str, str | None]) -> str:
    source = edge.get("source") or ""
    relation = edge.get("relation_type") or ""
    target = edge.get("target") or ""
    return f"{source} {relation} {target}"


def _path_edge_refs(edges: list[dict[str, str | None]]) -> list[str]:
    refs: list[str] = []
    for edge in edges:
        edge_id = edge.get("edge_id")
        if isinstance(edge_id, str) and edge_id:
            refs.append(f"edge:{edge_id}")
        chunk_id = edge.get("chunk_id")
        if isinstance(chunk_id, str) and chunk_id:
            refs.append(f"chunk:{chunk_id}")
    return _dedupe(refs)


def _dedupe_claims(claims: list[Claim]) -> list[Claim]:
    normalized: dict[str, Claim] = {}
    order: list[str] = []
    for claim in claims:
        key = re.sub(r"\s+", " ", claim.text.strip().lower())
        if key not in normalized:
            normalized[key] = Claim(
                text=claim.text.strip(), citation_ids=_dedupe(claim.citation_ids)
            )
            order.append(key)
            continue
        existing = normalized[key]
        normalized[key] = Claim(
            text=existing.text,
            citation_ids=_dedupe([*existing.citation_ids, *claim.citation_ids]),
        )
    return [normalized[key] for key in order]


def _claim_refs(claim: Claim) -> list[str]:
    refs = [ref for ref in claim.citation_ids if _CITATION.fullmatch(f"[{ref}]")]
    refs.extend(_extract_refs(claim.text))
    return _dedupe(refs)


def _extract_refs(text: str) -> list[str]:
    refs: list[str] = []
    for kind, value, path_id in _CITATION.findall(text):
        refs.append(f"{kind}:{value}" if kind else f"path:{path_id}")
    return refs


def _dedupe(values: list[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        ordered.append(value)
    return ordered


def _to_response(state: AgentState) -> AgentResponse:
    evidence = state.get("evidence", ())
    claim_refs = {ref for claim in state.get("claims", []) for ref in _claim_refs(claim)}
    citations: list[Citation] = []
    for ref in sorted(claim_refs):
        kind, value = ref.split(":", 1)
        if kind == "path":
            text = next(
                (item.text for item in evidence if item.evidence_id == ref),
                "",
            )
            citations.append(Citation(citation_id=ref, source_type="path", text=text))
            continue
        try:
            identifier = UUID(value)
        except ValueError:
            continue
        text = ""
        source_type = kind
        for item in evidence:
            if kind == "chunk" and identifier in item.chunk_ids:
                text = item.text
                break
            if kind == "edge" and identifier in item.edge_ids:
                text = item.text
                break
        citations.append(Citation(citation_id=ref, source_type=source_type, text=text))

    decision = state.get("decision")
    context = state.get("context")
    return AgentResponse(
        answer=state.get("answer", _NO_EVIDENCE),
        claims=state.get("claims", []),
        citations=citations,
        evidence=[item.to_dict() for item in evidence],
        linked_entities=(
            [
                {
                    "canonical_id": str(node.canonical_id),
                    "entity_type": node.entity_type,
                    "canonical_name": node.canonical_name,
                }
                for node in context.linked_entities
            ]
            if context is not None
            else []
        ),
        decision=decision.to_dict() if decision is not None else {},
        verifier_flag=bool(state.get("verifier_flag", False)),
        insufficient_evidence=bool(state.get("insufficient_evidence", False)),
        retrieval_attempts=int(state.get("retrieval_attempts", 0)),
        usage=state.get("usage", {}),
        token_estimate=context.token_estimate if context is not None else 0,
        truncated=context.truncated if context is not None else False,
        max_vector_similarity=context.max_vector_similarity if context is not None else 0.0,
    )
