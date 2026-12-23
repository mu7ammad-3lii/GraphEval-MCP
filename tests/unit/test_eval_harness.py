"""Unit tests for evaluation evidence/citation accounting."""

from __future__ import annotations

from evals.harness import _cited_ids, _retrieved_evidence
from src.agent.graph import AgentResponse, Citation


def test_path_citation_expands_to_underlying_chunks_and_edges() -> None:
    path_id = "a" * 24
    response = AgentResponse(
        answer="Alpha reaches beta.",
        citations=[Citation(citation_id=f"path:{path_id}", source_type="path", text="")],
        evidence=[
            {
                "evidence_id": f"path:{path_id}",
                "source_type": "edge",
                "text": "Alpha --DEPENDS_ON--> Beta",
                "chunk_ids": ["11111111-1111-1111-1111-111111111111"],
                "edge_ids": ["22222222-2222-2222-2222-222222222222"],
            }
        ],
        decision={},
    )

    cited = _cited_ids(response)
    retrieved, paths = _retrieved_evidence(response)

    assert cited == {
        "chunk:11111111-1111-1111-1111-111111111111",
        "edge:22222222-2222-2222-2222-222222222222",
    }
    assert retrieved == cited
    assert paths == [["edge:22222222-2222-2222-2222-222222222222"]]
