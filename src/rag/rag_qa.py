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
from src.rag.vector_store import VectorStore, chunk_text, load_embedding_model  # noqa: E402


def build_rag_prompt(context: str, question: str) -> str:
    """Build a context-grounded prompt for document Q&A."""
    return f"""You are an AI fashion business analyst.

Answer the user question ONLY using the retrieved document context.

Retrieved Context:
{context}

User Question:
{question}
"""


def answer_question(
    question: str,
    vector_store: VectorStore,
    *,
    client: Any | None = None,
    k: int = 5,
    model: str = DEFAULT_MODEL,
) -> str:
    """Retrieve relevant chunks and query Gemini for a grounded answer."""
    cleaned_question = question.strip()
    if not cleaned_question:
        raise ValueError("Question cannot be empty.")

    matched_chunks = vector_store.search(cleaned_question, k=k)
    if not matched_chunks:
        return "No relevant context found in the uploaded document."

    retrieved_context = "\n".join(matched_chunks)
    prompt = build_rag_prompt(retrieved_context, cleaned_question)
    active_client = client or get_gemini_client()
    response = active_client.models.generate_content(model=model, contents=prompt)
    return (getattr(response, "text", None) or "").strip()


def run_cli_loop(pdf_path: str = "sample_docs/invoice.pdf") -> None:
    """Start an interactive CLI Q&A session for a PDF document."""
    full_text = extract_text_from_pdf(pdf_path)
    chunks = chunk_text(full_text)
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

        answer = answer_question(query, vector_store, client=client)
        print("\n========== AI ANSWER ==========\n")
        print(answer)


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for interactive RAG Q&A."""
    args = argv if argv is not None else sys.argv[1:]
    pdf_path = args[0] if args else "sample_docs/invoice.pdf"
    run_cli_loop(pdf_path=pdf_path)


if __name__ == "__main__":
    main()
