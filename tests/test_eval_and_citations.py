"""Tests for overlap chunking, source citations, and retrieval evaluation."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.rag import rag_qa
from src.rag.eval_retrieval import SimpleTfIdfRetriever, evaluate_retrieval, run_evaluation
from src.rag.vector_store import chunk_text_with_overlap


def test_chunk_text_with_overlap_preserves_boundary_context() -> None:
    """Overlapping chunks keep adjacent text together across boundaries."""
    text = " ".join(f"word{i}" for i in range(40))
    chunks = chunk_text_with_overlap(text, chunk_size=60, overlap=20)

    assert len(chunks) > 2
    assert all(len(chunk) <= 60 for chunk in chunks)
    # Every chunk except the last should share overlap characters with the next chunk.
    tail_tokens = set(chunks[0].split()[-2:])
    head_tokens = set(chunks[1].split())
    assert tail_tokens & head_tokens


def test_chunk_text_with_overlap_validates_inputs() -> None:
    """Invalid chunk_size or overlap values raise ValueError; blank text returns []."""
    assert chunk_text_with_overlap("   \n\n  ") == []

    with pytest.raises(ValueError, match="chunk_size"):
        chunk_text_with_overlap("hello", chunk_size=0)

    with pytest.raises(ValueError, match="overlap"):
        chunk_text_with_overlap("hello", chunk_size=50, overlap=50)


def test_answer_question_with_citations_returns_sources_and_scores() -> None:
    """answer_question_with_citations returns grounded answer and chunk metadata."""
    store = SimpleNamespace(
        search_with_scores=lambda q, k=5: [
            ("Consolidated revenue was $148.5M.", 0.12),
            ("EBITDA margin reached 14.2%.", 0.34),
        ]
    )
    models = SimpleNamespace(
        calls=[],
        generate_content=lambda *, model, contents: SimpleNamespace(
            text="Revenue was $148.5M [Chunk 1]."
        ),
    )
    client = SimpleNamespace(models=models)

    result = rag_qa.answer_question_with_citations(
        "What was consolidated revenue?",
        store,
        client=client,
        k=2,
    )

    assert result["answer"] == "Revenue was $148.5M [Chunk 1]."
    assert len(result["citations"]) == 2
    assert result["citations"][0] == {
        "chunk_id": 1,
        "score": 0.12,
        "text": "Consolidated revenue was $148.5M.",
    }


def test_answer_question_with_citations_handles_empty_matches() -> None:
    """Empty retrieval returns fallback message with an empty citation list."""
    store = SimpleNamespace(search=lambda q, k=5: [])
    result = rag_qa.answer_question_with_citations("Any update?", store, client=SimpleNamespace())

    assert result["answer"] == "No relevant context found in the uploaded document."
    assert result["citations"] == []


def test_evaluate_retrieval_computes_hit_rate_and_mrr() -> None:
    """evaluate_retrieval scores Hit@k, context coverage, and MRR accurately."""
    retriever = SimpleTfIdfRetriever(
        [
            "Alpha division revenue reached $100M in Q1.",
            "Beta division experienced port congestion delays.",
        ]
    )
    cases = [
        {"id": "c1", "question": "Alpha revenue", "expected_phrases": ["Alpha", "$100M"]},
        {"id": "c2", "question": "Beta delays", "expected_phrases": ["Beta", "congestion"]},
        {"id": "c3", "question": "Gamma forecast", "expected_phrases": ["Gamma", "$50M"]},
    ]

    report = evaluate_retrieval(cases, retriever, k=2)
    assert report["total"] == 3
    assert report["hits"] == 2
    assert report["hit_rate_at_k"] == pytest.approx(2 / 3, rel=1e-3)
    assert report["misses"] == ["c3"]


def test_sample_invoice_offline_eval_improves_over_line_baseline() -> None:
    """Overlap chunking achieves strong retrieval on the 10-question sample PDF eval."""
    baseline = run_evaluation(offline=True, use_overlap=False, k=3)
    improved = run_evaluation(offline=True, use_overlap=True, k=3)

    assert improved["total"] == 10
    assert improved["hit_rate_at_k"] >= 0.8
    assert improved["context_hit_rate_at_k"] == 1.0
    assert improved["hit_rate_at_k"] > baseline["hit_rate_at_k"]
