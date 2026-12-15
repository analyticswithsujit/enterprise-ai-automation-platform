"""Tests for the two-node LangGraph router between document QA and analysis."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.agent.router import classify_question, run_agent_query


def test_classify_question_routes_broad_vs_specific_queries() -> None:
    """Broad summary/analysis prompts route to analysis; factual questions route to QA."""
    assert classify_question("Give me an executive summary of this report") == "document_analysis"
    assert classify_question("Please provide strategic recommendations") == "document_analysis"
    assert classify_question("What was Apex Logistics Q1 2026 revenue?") == "document_qa"

    with pytest.raises(ValueError, match="empty"):
        classify_question("   ")


def test_run_agent_query_routes_to_document_qa_with_citations() -> None:
    """Factual questions execute the document_qa node and preserve citations."""
    store = SimpleNamespace(
        chunks=["Q1 revenue reached $148.5 million."],
        search_with_scores=lambda q, k=5: [("Q1 revenue reached $148.5 million.", 0.08)],
    )
    calls: list[str] = []

    def _generate_content(*, model: str, contents: str) -> SimpleNamespace:
        calls.append(contents)
        return SimpleNamespace(text="Revenue was $148.5 million [Chunk 1].")

    client = SimpleNamespace(models=SimpleNamespace(generate_content=_generate_content))

    result = run_agent_query(
        "What was Q1 revenue?",
        store,
        client=client,
        k=1,
    )

    assert result["route"] == "document_qa"
    assert result["answer"] == "Revenue was $148.5 million [Chunk 1]."
    assert len(result["citations"]) == 1
    assert result["citations"][0]["chunk_id"] == 1
    assert "ONLY using the retrieved document context" in calls[0]


def test_run_agent_query_routes_to_document_analysis() -> None:
    """Analysis questions execute the document_analysis node over full document text."""
    store = SimpleNamespace(
        chunks=["Fallback chunk"],
        search_with_scores=lambda q, k=5: pytest.fail("Should not run vector search for analysis"),
    )
    calls: list[str] = []

    def _generate_content(*, model: str, contents: str) -> SimpleNamespace:
        calls.append(contents)
        return SimpleNamespace(text="1. Executive Summary: Strong quarter.")

    client = SimpleNamespace(models=SimpleNamespace(generate_content=_generate_content))

    result = run_agent_query(
        "Give me an executive summary and pricing analysis.",
        store,
        document_text="Full Q1 report text with financial metrics.",
        client=client,
    )

    assert result["route"] == "document_analysis"
    assert result["answer"] == "1. Executive Summary: Strong quarter."
    assert result["citations"] == []
    assert "Full Q1 report text with financial metrics." in calls[0]
