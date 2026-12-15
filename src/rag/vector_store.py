"""Text chunking and FAISS vector store utilities."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Protocol

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


class EmbeddingModel(Protocol):
    """Protocol for embedding models providing an encode method."""

    def encode(self, sentences: list[str]) -> Any:
        """Encode text strings into dense embedding vectors."""


def chunk_text(text: str, *, min_length: int = 1) -> list[str]:
    """Split raw document text into non-empty stripped line chunks."""
    if not text:
        return []
    return [
        line.strip()
        for line in text.splitlines()
        if len(line.strip()) >= min_length
    ]


def chunk_text_with_overlap(
    text: str,
    *,
    chunk_size: int = 450,
    overlap: int = 100,
) -> list[str]:
    """Split normalized document text into overlapping fixed-size character chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and strictly less than chunk_size.")
    if not text or not text.strip():
        return []

    normalized = " ".join(line.strip() for line in text.splitlines() if line.strip())
    if not normalized:
        return []
    if len(normalized) <= chunk_size:
        return [normalized]

    step = chunk_size - overlap
    chunks: list[str] = []
    for start in range(0, len(normalized), step):
        piece = normalized[start : start + chunk_size].strip()
        if piece:
            chunks.append(piece)
        if start + chunk_size >= len(normalized):
            break
    return chunks


def load_embedding_model(model_name: str = "all-MiniLM-L6-v2") -> Any:
    """Load the SentenceTransformer embedding model lazily."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name)


def _to_float32_matrix(vectors: Any) -> np.ndarray:
    """Normalize encoder output into a contiguous 2D float32 numpy array."""
    arr = np.asarray(vectors, dtype="float32")
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError("Embeddings must form a non-empty 2D matrix.")
    return np.ascontiguousarray(arr)


class VectorStore:
    """In-memory FAISS vector index paired with source text chunks."""

    def __init__(
        self,
        chunks: list[str],
        embedding_model: EmbeddingModel,
        index: Any,
    ) -> None:
        self.chunks = chunks
        self.embedding_model = embedding_model
        self.index = index

    @classmethod
    def from_chunks(
        cls,
        chunks: list[str],
        embedding_model: EmbeddingModel,
    ) -> VectorStore:
        """Build a FAISS IndexFlatL2 vector store from non-empty text chunks."""
        if not chunks:
            raise ValueError("Cannot build vector store from empty chunks.")

        import faiss

        embeddings = _to_float32_matrix(embedding_model.encode(chunks))
        dimension = int(embeddings.shape[1])
        index = faiss.IndexFlatL2(dimension)
        index.add(embeddings)
        return cls(chunks=list(chunks), embedding_model=embedding_model, index=index)

    def search_with_scores(self, query: str, k: int = 5) -> list[tuple[str, float]]:
        """Return up to k (chunk, L2_distance) matches for a query string."""
        if not query or not query.strip():
            raise ValueError("Search query cannot be empty.")
        if k <= 0:
            raise ValueError("k must be a positive integer.")

        top_k = min(k, len(self.chunks))
        query_embedding = _to_float32_matrix(self.embedding_model.encode([query]))
        distances, indices = self.index.search(query_embedding, top_k)

        results: list[tuple[str, float]] = []
        seen: set[int] = set()
        for distance, idx in zip(distances[0], indices[0], strict=True):
            index_int = int(idx)
            # FAISS pads unavailable neighbors with -1; guard bounds and duplicates.
            if 0 <= index_int < len(self.chunks) and index_int not in seen:
                seen.add(index_int)
                results.append((self.chunks[index_int], float(distance)))
        return results

    def search(self, query: str, k: int = 5) -> list[str]:
        """Return up to k matching text chunks for a query string."""
        return [chunk for chunk, _ in self.search_with_scores(query, k=k)]


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for building and querying a sample vector store."""
    from src.ocr.pdf_processor import extract_text_from_pdf

    args = argv if argv is not None else sys.argv[1:]
    pdf_path = args[0] if args else "sample_docs/invoice.pdf"
    query = args[1] if len(args) > 1 else "supplier pricing analysis"

    full_text = extract_text_from_pdf(pdf_path)
    chunks = chunk_text(full_text)
    if not chunks:
        raise RuntimeError(f"No readable text found in {pdf_path}")

    model = load_embedding_model()
    store = VectorStore.from_chunks(chunks, model)
    matches = store.search(query, k=3)

    print("\n========== SEARCH RESULTS ==========\n")
    for chunk in matches:
        print(chunk)
        print("\n-----------------\n")


if __name__ == "__main__":
    main()
