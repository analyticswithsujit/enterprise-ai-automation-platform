"""Tests for Gemini document analysis and RAG Q&A modules."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from src.nlp import gemini_analyzer
from src.rag import rag_qa
from src.rag.vector_store import VectorStore


class _FakeGeminiModels:
    def __init__(self, reply_text: str | None = "Mocked Gemini answer") -> None:
        self.reply_text = reply_text
        self.calls: list[dict[str, str]] = []

    def generate_content(self, *, model: str, contents: str) -> SimpleNamespace:
        self.calls.append({"model": model, "contents": contents})
        return SimpleNamespace(text=self.reply_text)


class _FakeGeminiClient:
    def __init__(self, reply_text: str | None = "Mocked Gemini answer") -> None:
        self.models = _FakeGeminiModels(reply_text=reply_text)


def test_get_gemini_client_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Missing GEMINI_API_KEY raises a clear ValueError."""
    monkeypatch.setattr(gemini_analyzer, "load_dotenv", lambda: None)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        gemini_analyzer.get_gemini_client()


def test_analyze_document_builds_prompt_and_returns_text() -> None:
    """analyze_document passes document text to Gemini and strips output."""
    client = _FakeGeminiClient("  Executive Summary: Strong Q1  ")
    result = gemini_analyzer.analyze_document("Revenue grew 8.4%", client=client)

    assert result == "Executive Summary: Strong Q1"
    assert len(client.models.calls) == 1
    assert "Revenue grew 8.4%" in client.models.calls[0]["contents"]


def test_analyze_document_rejects_empty_text() -> None:
    """Blank document text raises ValueError."""
    with pytest.raises(ValueError, match="empty document"):
        gemini_analyzer.analyze_document("   ", client=_FakeGeminiClient())


def test_answer_question_retrieves_context_and_queries_gemini() -> None:
    """RAG Q&A retrieves top chunks from VectorStore and sends grounded prompt."""
    store = SimpleNamespace(search=lambda q, k=5: ["Unit price is $12.50", "MOQ is 100"])
    client = _FakeGeminiClient("The unit price is $12.50.")

    answer = rag_qa.answer_question("What is the unit price?", store, client=client, k=2)
    assert answer == "The unit price is $12.50."
    prompt = client.models.calls[0]["contents"]
    assert "Unit price is $12.50" in prompt
    assert "What is the unit price?" in prompt


def test_answer_question_handles_none_response_text() -> None:
    """If Gemini returns None text (e.g. blocked), return empty string safely."""
    store = SimpleNamespace(search=lambda q, k=5: ["Chunk A"])
    client = _FakeGeminiClient(reply_text=None)

    assert rag_qa.answer_question("Summarize", store, client=client) == ""


def test_answer_question_rejects_blank_question() -> None:
    """Blank questions raise ValueError before touching VectorStore or Gemini."""
    store = VectorStore(chunks=["a"], embedding_model=None, index=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="empty"):
        rag_qa.answer_question("   ", store, client=_FakeGeminiClient())
