"""Offline and vector-store retrieval evaluation for Fashion AI Document Intelligence."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.ocr.pdf_processor import extract_text_from_pdf  # noqa: E402
from src.rag.vector_store import (  # noqa: E402
    VectorStore,
    chunk_text,
    chunk_text_with_overlap,
    load_embedding_model,
)

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:\.[a-z0-9]+)?")


def _tokenize(text: str) -> list[str]:
    """Extract normalized alphanumeric tokens preserving decimal numbers."""
    return _TOKEN_PATTERN.findall(text.lower())


class SimpleTfIdfRetriever:
    """Lightweight dependency-free TF-IDF cosine retriever for offline evaluation."""

    def __init__(self, chunks: list[str]) -> None:
        if not chunks:
            raise ValueError("Cannot build retriever from empty chunks.")
        self.chunks = list(chunks)
        tokenized = [_tokenize(chunk) for chunk in self.chunks]

        vocab: dict[str, int] = {}
        doc_freq: dict[str, int] = {}
        for tokens in tokenized:
            for token in set(tokens):
                doc_freq[token] = doc_freq.get(token, 0) + 1
                if token not in vocab:
                    vocab[token] = len(vocab)

        self._vocab = vocab
        n_docs = len(self.chunks)
        self._idf = np.zeros(len(vocab), dtype="float32")
        for token, idx in vocab.items():
            self._idf[idx] = math.log((1.0 + n_docs) / (1.0 + doc_freq[token])) + 1.0

        self._matrix = np.zeros((n_docs, len(vocab)), dtype="float32")
        for row_idx, tokens in enumerate(tokenized):
            if not tokens:
                continue
            counts: dict[int, int] = {}
            for token in tokens:
                col_idx = vocab[token]
                counts[col_idx] = counts.get(col_idx, 0) + 1
            for col_idx, count in counts.items():
                self._matrix[row_idx, col_idx] = (count / len(tokens)) * self._idf[col_idx]
            norm = float(np.linalg.norm(self._matrix[row_idx]))
            if norm > 0:
                self._matrix[row_idx] /= norm

    def search_with_scores(self, query: str, k: int = 5) -> list[tuple[str, float]]:
        """Return up to k (chunk, cosine_similarity) matches."""
        if not query or not query.strip():
            raise ValueError("Search query cannot be empty.")
        if k <= 0:
            raise ValueError("k must be a positive integer.")

        tokens = _tokenize(query)
        q_vec = np.zeros(len(self._vocab), dtype="float32")
        if tokens:
            counts: dict[int, int] = {}
            for token in tokens:
                col_idx = self._vocab.get(token)
                if col_idx is not None:
                    counts[col_idx] = counts.get(col_idx, 0) + 1
            for col_idx, count in counts.items():
                q_vec[col_idx] = (count / len(tokens)) * self._idf[col_idx]
            norm = float(np.linalg.norm(q_vec))
            if norm > 0:
                q_vec /= norm

        scores = self._matrix @ q_vec
        top_k = min(k, len(self.chunks))
        top_indices = np.argsort(-scores, kind="stable")[:top_k]
        return [(self.chunks[int(idx)], float(scores[int(idx)])) for idx in top_indices]

    def search(self, query: str, k: int = 5) -> list[str]:
        """Return up to k matching chunks for a query."""
        return [chunk for chunk, _ in self.search_with_scores(query, k=k)]


def load_eval_dataset(dataset_path: str | Path) -> list[dict[str, Any]]:
    """Load golden Q&A retrieval evaluation cases from JSON."""
    path = Path(dataset_path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError(f"Evaluation dataset at {path} must be a non-empty list.")
    return data


def _chunk_matches_case(chunk: str, expected_phrases: list[str]) -> bool:
    """Return True if all expected phrases appear in the candidate chunk."""
    lowered = chunk.lower()
    return all(phrase.lower() in lowered for phrase in expected_phrases)


def evaluate_retrieval(
    eval_cases: list[dict[str, Any]],
    retriever: Any,
    *,
    k: int = 3,
) -> dict[str, Any]:
    """Compute Hit Rate@k, Context Coverage@k, and MRR over an eval dataset."""
    if k <= 0:
        raise ValueError("k must be a positive integer.")
    if not eval_cases:
        raise ValueError("eval_cases cannot be empty.")

    hits = 0
    context_hits = 0
    rr_sum = 0.0
    misses: list[str] = []
    details: list[dict[str, Any]] = []

    for case in eval_cases:
        question = str(case["question"])
        expected_phrases = [str(p) for p in case["expected_phrases"]]
        retrieved = retriever.search(question, k=k)

        first_rank: int | None = None
        for rank, chunk in enumerate(retrieved, start=1):
            if _chunk_matches_case(chunk, expected_phrases):
                first_rank = rank
                break

        combined_context = " ".join(retrieved)
        context_covered = _chunk_matches_case(combined_context, expected_phrases)
        if context_covered:
            context_hits += 1

        if first_rank is not None:
            hits += 1
            rr_sum += 1.0 / first_rank
        else:
            misses.append(str(case.get("id", question)))

        details.append(
            {
                "id": case.get("id", question),
                "hit": first_rank is not None,
                "context_covered": context_covered,
                "rank": first_rank,
            }
        )

    total = len(eval_cases)
    return {
        "total": total,
        "hits": hits,
        "context_hits": context_hits,
        "k": k,
        "hit_rate_at_k": round(hits / total, 4),
        "context_hit_rate_at_k": round(context_hits / total, 4),
        "mrr": round(rr_sum / total, 4),
        "misses": misses,
        "details": details,
    }


def run_evaluation(
    pdf_path: str | Path = "sample_docs/invoice.pdf",
    dataset_path: str | Path = "sample_docs/eval_dataset.json",
    *,
    k: int = 3,
    chunk_size: int = 450,
    overlap: int = 100,
    offline: bool = True,
    use_overlap: bool = True,
) -> dict[str, Any]:
    """Extract PDF text, chunk it, build retriever, and evaluate retrieval quality."""
    full_text = extract_text_from_pdf(pdf_path)
    chunks = (
        chunk_text_with_overlap(full_text, chunk_size=chunk_size, overlap=overlap)
        if use_overlap
        else chunk_text(full_text)
    )
    if not chunks:
        raise RuntimeError(f"No readable text extracted from {pdf_path}")

    if offline:
        retriever: Any = SimpleTfIdfRetriever(chunks)
    else:
        model = load_embedding_model()
        retriever = VectorStore.from_chunks(chunks, model)

    cases = load_eval_dataset(dataset_path)
    summary = evaluate_retrieval(cases, retriever, k=k)
    summary["chunk_count"] = len(chunks)
    summary["chunk_mode"] = "overlap" if use_overlap else "line"
    return summary


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for running retrieval evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate RAG retrieval on sample_docs.")
    parser.add_argument("--pdf", default="sample_docs/invoice.pdf")
    parser.add_argument("--dataset", default="sample_docs/eval_dataset.json")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--offline", action="store_true", help="Use pure-NumPy TF-IDF retriever.")
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Compare line-by-line chunking against overlap chunking.",
    )
    args = parser.parse_args(argv)

    if args.compare:
        baseline = run_evaluation(
            args.pdf,
            args.dataset,
            k=args.k,
            offline=args.offline,
            use_overlap=False,
        )
        improved = run_evaluation(
            args.pdf,
            args.dataset,
            k=args.k,
            offline=args.offline,
            use_overlap=True,
        )
        print("Baseline (line):", json.dumps(baseline, indent=2))
        print("Improved (overlap):", json.dumps(improved, indent=2))
        return

    report = run_evaluation(args.pdf, args.dataset, k=args.k, offline=args.offline)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
