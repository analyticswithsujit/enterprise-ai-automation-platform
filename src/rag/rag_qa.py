"""Retrieval-Augmented Generation (RAG) Q&A over PDF documents."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.nlp.gemini_analyzer import DEFAULT_MODEL, get_gemini_client  # noqa: E402
from src.ocr.pdf_processor import extract_text_from_pdf  # noqa: E402
from src.rag.vector_store import (  # noqa: E402
    VectorStore,
    chunk_text_with_overlap,
    load_embedding_model,
)


def build_rag_prompt(context: str, question: str) -> str:
    """Build a context-grounded prompt for document Q&A."""
    return f"""You are an AI fashion business analyst.

Answer the user question ONLY using the retrieved document context.

Retrieved Context:
{context}

User Question:
{question}
"""


def retrieve_with_citations(
    question: str,
    vector_store: Any,
    *,
    k: int = 5,
) -> list[dict[str, Any]]:
    """Retrieve matching chunks paired with 1-based citation IDs and optional scores."""
    cleaned_question = question.strip()
    if not cleaned_question:
        raise ValueError("Question cannot be empty.")

    if hasattr(vector_store, "search_with_scores"):
        matches: list[tuple[str, float | None]] = [
            (chunk, float(score))
            for chunk, score in vector_store.search_with_scores(cleaned_question, k=k)
        ]
    else:
        matches = [(chunk, None) for chunk in vector_store.search(cleaned_question, k=k)]

    return [
        {
            "chunk_id": idx + 1,
            "score": score,
            "text": chunk,
        }
        for idx, (chunk, score) in enumerate(matches)
    ]


def answer_question_with_citations(
    question: str,
    vector_store: Any,
    *,
    client: Any | None = None,
    k: int = 5,
    model: str = DEFAULT_MODEL,
) -> dict[str, Any]:
    """Retrieve relevant chunks, query Gemini, and return answer plus source citations."""
    citations = retrieve_with_citations(question, vector_store, k=k)
    if not citations:
        return {
            "answer": "No relevant context found in the uploaded document.",
            "citations": [],
        }

    retrieved_context = "\n\n".join(
        f"[Chunk {item['chunk_id']}]\n{item['text']}" for item in citations
    )
    prompt = build_rag_prompt(retrieved_context, question.strip())
    active_client = client or get_gemini_client()
    response = active_client.models.generate_content(model=model, contents=prompt)
    answer_text = (getattr(response, "text", None) or "").strip()
    return {"answer": answer_text, "citations": citations}


def answer_question(
    question: str,
    vector_store: VectorStore,
    *,
    client: Any | None = None,
    k: int = 5,
    model: str = DEFAULT_MODEL,
) -> str:
    """Retrieve relevant chunks and query Gemini for a grounded answer."""
    result = answer_question_with_citations(
        question,
        vector_store,
        client=client,
        k=k,
        model=model,
    )
    return str(result["answer"])


def run_cli_loop(pdf_path: str = "sample_docs/invoice.pdf") -> None:
    """Start an interactive CLI Q&A session for a PDF document."""
    full_text = extract_text_from_pdf(pdf_path)
    chunks = chunk_text_with_overlap(full_text)
    if not chunks:
        raise RuntimeError(f"No readable text found in {pdf_path}")

    embedding_model = load_embedding_model()
    vector_store = VectorStore.from_chunks(chunks, embedding_model)
    client = get_gemini_client()
    print("FAISS Vector Store Ready")

    while True:
        query = input("\nAsk Question About Document (type 'exit' to quit): ").strip()
        if query.lower() == "exit":
            print("AI Assistant Closed")
            break
        if not query:
            print("Please enter a valid question.")
            continue

        result = answer_question_with_citations(query, vector_store, client=client)
        print("\n========== AI ANSWER ==========\n")
        print(result["answer"])
        if result["citations"]:
            print("\n---------- CITATIONS ----------")
            for citation in result["citations"]:
                print(f"[Chunk {citation['chunk_id']}] {citation['text']}")


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for interactive RAG Q&A."""
    args = argv if argv is not None else sys.argv[1:]
    pdf_path = args[0] if args else "sample_docs/invoice.pdf"
    run_cli_loop(pdf_path=pdf_path)


if __name__ == "__main__":
    main()
