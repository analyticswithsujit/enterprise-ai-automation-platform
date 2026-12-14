"""Tests for chunking and FAISS vector store search utilities."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from src.rag.vector_store import VectorStore, chunk_text


class _DummyEmbeddingModel:
    """Deterministic bag-of-characters embedding model for unit testing."""

    def encode(self, sentences: list[str]) -> np.ndarray:
        vectors = []
        for s in sentences:
            lower = s.lower()
            vectors.append(
                [
                    float(lower.count("price") + lower.count("cost")),
                    float(lower.count("fabric") + lower.count("cotton")),
                    float(lower.count("supplier") + lower.count("vendor")),
                    float(len(lower) / 100.0),
                ]
            )
        return np.array(vectors, dtype="float32")


class _FakeIndexFlatL2:
    """Mimics faiss.IndexFlatL2, including -1 padding when k > ntotal."""

    def __init__(self, dimension: int) -> None:
        self.dimension = dimension
        self._vectors: np.ndarray | None = None

    def add(self, vectors: np.ndarray) -> None:
        self._vectors = vectors if self._vectors is None else np.vstack([self._vectors, vectors])

    def search(self, query: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        assert self._vectors is not None
        diffs = self._vectors - query[0]
        dists = np.sum(diffs * diffs, axis=1)
        order = np.argsort(dists)

        indices = np.full((1, k), -1, dtype="int64")
        distances = np.full((1, k), float("inf"), dtype="float32")
        count = min(k, len(order))
        indices[0, :count] = order[:count]
        distances[0, :count] = dists[order[:count]]
        return distances, indices


@pytest.fixture(autouse=True)
def _mock_faiss(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_faiss = SimpleNamespace(IndexFlatL2=_FakeIndexFlatL2)
    monkeypatch.setitem(sys.modules, "faiss", fake_faiss)


def test_chunk_text_filters_blank_lines() -> None:
    """Blank lines are dropped and remaining lines are stripped."""
    raw = "  First line \n\n   \nSecond line\n"
    assert chunk_text(raw) == ["First line", "Second line"]
    assert chunk_text("") == []


def test_vector_store_rejects_empty_chunks() -> None:
    """Building a VectorStore with no chunks raises ValueError instead of IndexError."""
    with pytest.raises(ValueError, match="empty chunks"):
        VectorStore.from_chunks([], _DummyEmbeddingModel())


def test_vector_store_handles_k_larger_than_chunk_count() -> None:
    """Search with k > len(chunks) must not duplicate chunks via FAISS -1 indices."""
    chunks = ["Supplier vendor contract", "Cotton fabric quality"]
    store = VectorStore.from_chunks(chunks, _DummyEmbeddingModel())

    results = store.search("cotton fabric", k=5)
    assert len(results) == 2
    assert results[0] == "Cotton fabric quality"
    assert len(set(results)) == 2


def test_vector_store_rejects_invalid_queries() -> None:
    """Empty queries or non-positive k raise ValueError."""
    store = VectorStore.from_chunks(["Sample chunk"], _DummyEmbeddingModel())

    with pytest.raises(ValueError, match="empty"):
        store.search("   ")

    with pytest.raises(ValueError, match="positive"):
        store.search("price", k=0)
