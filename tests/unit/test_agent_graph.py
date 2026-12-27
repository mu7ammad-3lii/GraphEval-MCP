"""Unit tests for the LangGraph agent and deterministic citation verifier."""

from __future__ import annotations

import asyncio
from uuid import UUID, uuid4

from src.agent.graph import HybridAgent
from src.agent.llm import Claim, SynthesisResult
from src.ingestion.models import CanonicalEntity
from src.retrieval.models import EvidenceItem, HybridContext, LinkResult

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

    assert response.answer == "Alpha is governed."
    assert [citation.citation_id for citation in response.citations] == [f"chunk:{chunk_id}"]
    assert response.verifier_flag is False
    assert response.insufficient_evidence is False
    assert synthesis.calls == 1


def test_raw_synthesis_answer_is_never_returned() -> None:
    chunk_id = uuid4()
    synthesis = StubSynthesis(
        SynthesisResult(
            answer="Alpha is governed by an unverified 99% SLA.",
            claims=[Claim(text="Alpha is governed.", citation_ids=[f"chunk:{chunk_id}"])],
        )
    )
    agent = build_agent(chunk_id=chunk_id, synthesis=synthesis)

    response = asyncio.run(agent.aquery(uuid4(), "what governs alpha?"))

    assert response.answer == "Alpha is governed."
    assert "99%" not in response.answer
    assert response.insufficient_evidence is False


def test_path_evidence_citation_passes_verification() -> None:
    path_id = "a" * 24
    evidence_id = f"path:{path_id}"
    path_item = EvidenceItem(
        evidence_id=evidence_id,
        source_type="edge",
        text="Alpha --GOVERNED_BY--> Data Policy",
        score=0.0,
    )
    context = HybridContext(
        query="q",
        items=(path_item,),
        linked_entities=(),
        token_estimate=10,
        truncated=False,
        link_confidence=1.0,
        retrieval_mode="HYBRID_GRAPH",
        max_vector_similarity=1.0,
    )
    synthesis = StubSynthesis(
        SynthesisResult(
            answer=f"Alpha is governed by Data Policy [{evidence_id}].",
            claims=[Claim(text="Alpha is governed.", citation_ids=[evidence_id])],
        )
    )
    agent = HybridAgent(
        retriever=FakeRetriever(context=context),
        decision=StaticDecisionProvider(make_decision()),  # type: ignore[arg-type]
        synthesis=synthesis,
        settings=make_settings(llm_provider="fake"),
    )

    response = asyncio.run(agent.aquery(uuid4(), "what governs alpha?"))

    assert response.verifier_flag is False
    assert response.insufficient_evidence is False
    assert [citation.citation_id for citation in response.citations] == [evidence_id]
    assert response.citations[0].source_type == "path"
    assert response.citations[0].text == path_item.text


def test_path_citation_narrows_to_matching_edge_segment() -> None:
    path_id = "b" * 24
    evidence_id = f"path:{path_id}"
    first_edge, second_edge = uuid4(), uuid4()
    first_chunk, second_chunk = uuid4(), uuid4()
    path_item = EvidenceItem(
        evidence_id=evidence_id,
        source_type="edge",
        text="Alpha --DEPENDS_ON--> Beta --GOVERNED_BY--> Data Policy",
        score=0.0,
        chunk_ids=(first_chunk, second_chunk),
        edge_ids=(first_edge, second_edge),
        metadata={
            "path_id": path_id,
            "edges": [
                {
                    "edge_id": str(first_edge),
                    "source": "Alpha",
                    "relation_type": "DEPENDS_ON",
                    "target": "Beta",
                    "chunk_id": str(first_chunk),
                },
                {
                    "edge_id": str(second_edge),
                    "source": "Beta",
                    "relation_type": "GOVERNED_BY",
                    "target": "Data Policy",
                    "chunk_id": str(second_chunk),
                },
            ],
        },
    )
    context = HybridContext(
        query="q",
        items=(path_item,),
        linked_entities=(),
        token_estimate=10,
        truncated=False,
        link_confidence=1.0,
        retrieval_mode="HYBRID_GRAPH",
        max_vector_similarity=1.0,
    )
    synthesis = StubSynthesis(
        SynthesisResult(
            answer=f"Alpha depends on Beta [{evidence_id}].",
            claims=[Claim(text="Alpha depends on Beta.", citation_ids=[evidence_id])],
        )
    )
    agent = HybridAgent(
        retriever=FakeRetriever(context=context),
        decision=StaticDecisionProvider(make_decision()),  # type: ignore[arg-type]
        synthesis=synthesis,
        settings=make_settings(llm_provider="fake"),
    )

    response = asyncio.run(agent.aquery(uuid4(), "what does alpha depend on?"))

    assert [citation.citation_id for citation in response.citations] == [
        f"chunk:{first_chunk}",
        f"edge:{first_edge}",
    ]
    assert f"edge:{second_edge}" not in response.citations
    assert f"chunk:{second_chunk}" not in response.citations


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


def test_unsupported_claim_with_valid_citation_is_dropped() -> None:
    chunk_id = uuid4()
    synthesis = StubSynthesis(
        SynthesisResult(
            answer="Beta Service has a 99.9% uptime SLA.",
            claims=[
                Claim(
                    text="Beta Service has a 99.9% uptime SLA.",
                    citation_ids=[f"chunk:{chunk_id}"],
                )
            ],
        )
    )
    agent = build_agent(chunk_id=chunk_id, synthesis=synthesis)

    response = asyncio.run(agent.aquery(uuid4(), "what governs alpha?"))

    assert response.verifier_flag is True
    assert response.insufficient_evidence is True
    assert response.claims == []
    assert response.citations == []
    assert "could not verify" in response.answer.lower()
    assert "99.9%" not in response.answer
    assert synthesis.calls == 1


def test_numeric_and_named_entity_contradictions_are_dropped() -> None:
    chunk_id = uuid4()
    synthesis = StubSynthesis(
        SynthesisResult(
            answer="Alpha is governed by Omega Policy v2.",
            claims=[
                Claim(text="Alpha is governed.", citation_ids=[f"chunk:{chunk_id}"]),
                Claim(
                    text="Alpha is governed by Omega Policy v2.",
                    citation_ids=[f"chunk:{chunk_id}"],
                ),
                Claim(text="Alpha is governed by 42 policies.", citation_ids=[f"chunk:{chunk_id}"]),
            ],
        )
    )
    agent = build_agent(chunk_id=chunk_id, synthesis=synthesis)

    response = asyncio.run(agent.aquery(uuid4(), "what governs alpha?"))

    assert [claim.text for claim in response.claims] == ["Alpha is governed."]
    assert "Omega" not in response.answer
    assert "42" not in response.answer
    assert "Uncertainty notice" in response.answer
    assert response.verifier_flag is True
    assert response.insufficient_evidence is False


def test_duplicate_claims_are_merged() -> None:
    chunk_id = uuid4()
    synthesis = StubSynthesis(
        SynthesisResult(
            answer="Alpha is governed. Alpha is governed.",
            claims=[
                Claim(text="Alpha is governed.", citation_ids=[f"chunk:{chunk_id}"]),
                Claim(text="Alpha is governed.", citation_ids=[f"chunk:{chunk_id}"]),
            ],
        )
    )
    agent = build_agent(chunk_id=chunk_id, synthesis=synthesis)

    response = asyncio.run(agent.aquery(uuid4(), "what governs alpha?"))

    assert response.answer == "Alpha is governed."
    assert len(response.claims) == 1


def test_no_claims_refuses_without_leaking_answer_text() -> None:
    chunk_id = uuid4()
    synthesis = StubSynthesis(
        SynthesisResult(answer=f"Fabricated answer [chunk:{chunk_id}]", claims=[])
    )
    agent = build_agent(chunk_id=chunk_id, synthesis=synthesis)

    response = asyncio.run(agent.aquery(uuid4(), "what governs alpha?"))

    assert response.insufficient_evidence is True
    assert response.claims == []
    assert "Fabricated" not in response.answer
    assert "could not verify" in response.answer.lower()


def test_unresolved_explicit_query_version_refuses_without_synthesis() -> None:
    chunk_id = uuid4()
    synthesis = StubSynthesis(
        SynthesisResult(
            answer=f"Next is affected [chunk:{chunk_id}].",
            claims=[Claim(text="Alpha is governed.", citation_ids=[f"chunk:{chunk_id}"])],
        )
    )
    agent = build_agent(chunk_id=chunk_id, synthesis=synthesis)

    response = asyncio.run(
        agent.aquery(uuid4(), "Which vulnerabilities affect npm:next@16.3.0?")
    )

    assert response.insufficient_evidence is True
    assert response.claims == []
    assert synthesis.calls == 0


def test_resolved_explicit_query_version_allows_synthesis() -> None:
    chunk_id = uuid4()
    entity = CanonicalEntity(
        canonical_id=uuid4(),
        tenant_id=uuid4(),
        entity_type="Component",
        canonical_name="npm:next@16.3.1",
        normalized_name="npm next 16 3 1",
        name_embedding=[0.0, 1.0, 0.0, 0.0],
    )
    synthesis = StubSynthesis(
        SynthesisResult(
            answer=f"Alpha is governed [chunk:{chunk_id}].",
            claims=[Claim(text="Alpha is governed.", citation_ids=[f"chunk:{chunk_id}"])],
        )
    )
    agent = HybridAgent(
        retriever=FakeRetriever(
            context=context_with(chunk_id),
            link_result=LinkResult(entities=(entity,), confidence=1.0, method="exact"),
        ),
        decision=StaticDecisionProvider(make_decision()),  # type: ignore[arg-type]
        synthesis=synthesis,
        settings=make_settings(llm_provider="fake"),
    )

    response = asyncio.run(agent.aquery(uuid4(), "What governs npm:next@16.3.1?"))

    assert response.insufficient_evidence is False
    assert synthesis.calls == 1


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
