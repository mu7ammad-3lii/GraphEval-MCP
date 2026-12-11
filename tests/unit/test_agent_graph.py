"""Unit tests for the LangGraph agent and deterministic citation verifier."""

from __future__ import annotations

import asyncio
from uuid import UUID, uuid4

from src.agent.graph import HybridAgent
from src.agent.llm import Claim, SynthesisResult
from src.retrieval.models import EvidenceItem, HybridContext

from tests.unit.fakes import make_settings
from tests.unit.retrieval_fakes import FakeRetriever, StaticDecisionProvider, make_decision


class StubSynthesis:
    def __init__(self, result: SynthesisResult) -> None:
        self.result = result
        self.calls = 0

    async def synthesize(self, query: str, evidence: object) -> SynthesisResult:
        self.calls += 1
        return self.result


def context_with(chunk_id: UUID) -> HybridContext:
    item = EvidenceItem(
        evidence_id=f"chunk:{chunk_id}",
        source_type="chunk",
        text="Alpha Service is governed by the Data Policy.",
        score=1.0,
        chunk_ids=(chunk_id,),
    )
    return HybridContext(
        query="q",
        items=(item,),
        linked_entities=(),
        token_estimate=10,
        truncated=False,
        link_confidence=1.0,
        retrieval_mode="HYBRID_GRAPH",
        max_vector_similarity=1.0,
    )


def build_agent(
    *,
    chunk_id: UUID,
    synthesis: StubSynthesis,
    governance: str = "AUTO_APPROVE",
) -> HybridAgent:
    retriever = FakeRetriever(context=context_with(chunk_id))
    return HybridAgent(
        retriever=retriever,
        decision=StaticDecisionProvider(make_decision(governance=governance)),  # type: ignore[arg-type]
        synthesis=synthesis,
        settings=make_settings(llm_provider="fake"),
    )


def test_valid_citation_passes_verification() -> None:
    chunk_id = uuid4()
    synthesis = StubSynthesis(
        SynthesisResult(
            answer=f"Alpha is governed by the policy [chunk:{chunk_id}].",
            claims=[Claim(text="Alpha is governed.", citation_ids=[f"chunk:{chunk_id}"])],
        )
    )
    agent = build_agent(chunk_id=chunk_id, synthesis=synthesis)

    response = asyncio.run(agent.aquery(uuid4(), "what governs alpha?"))

    assert response.answer == f"Alpha is governed by the policy [chunk:{chunk_id}]."
    assert [citation.citation_id for citation in response.citations] == [f"chunk:{chunk_id}"]
    assert response.verifier_flag is False
    assert response.insufficient_evidence is False
    assert synthesis.calls == 1


def test_invalid_citations_are_stripped_after_one_retrieval() -> None:
    chunk_id = uuid4()
    bad = uuid4()
    synthesis = StubSynthesis(
        SynthesisResult(
            answer=f"Unsupported [chunk:{bad}].",
            claims=[Claim(text="Unsupported.", citation_ids=[f"chunk:{bad}"])],
        )
    )
    agent = build_agent(chunk_id=chunk_id, synthesis=synthesis)

    response = asyncio.run(agent.aquery(uuid4(), "what governs alpha?"))

    assert response.insufficient_evidence is True
    assert response.verifier_flag is True
    assert response.retrieval_attempts == 1
    assert "could not verify" in response.answer.lower()
    assert synthesis.calls == 2


def test_mixed_claims_keep_only_verified_text() -> None:
    chunk_id = uuid4()
    bad = uuid4()
    synthesis = StubSynthesis(
        SynthesisResult(
            answer="mixed",
            claims=[
                Claim(text="Alpha is governed.", citation_ids=[f"chunk:{chunk_id}"]),
                Claim(text="Fabricated.", citation_ids=[f"chunk:{bad}"]),
            ],
        )
    )
    agent = build_agent(chunk_id=chunk_id, synthesis=synthesis)

    response = asyncio.run(agent.aquery(uuid4(), "what governs alpha?"))

    assert "Alpha is governed." in response.answer
    assert "Fabricated." not in response.answer
    assert "Uncertainty notice" in response.answer
    assert [claim.text for claim in response.claims] == ["Alpha is governed."]
    assert [citation.citation_id for citation in response.citations] == [f"chunk:{chunk_id}"]


def test_rejected_decision_refuses_without_synthesis() -> None:
    chunk_id = uuid4()
    synthesis = StubSynthesis(SynthesisResult(answer="should not be used"))
    agent = build_agent(
        chunk_id=chunk_id,
        synthesis=synthesis,
        governance="REJECT_INSUFFICIENT_EVIDENCE",
    )

    response = asyncio.run(agent.aquery(uuid4(), "what governs alpha?"))

    assert response.insufficient_evidence is True
    assert synthesis.calls == 0
