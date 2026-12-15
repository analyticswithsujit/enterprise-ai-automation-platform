"""Streamlit dashboard for Fashion AI Document Intelligence."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Any

import streamlit as st

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.nlp.gemini_analyzer import get_gemini_client  # noqa: E402
from src.ocr.pdf_processor import extract_text_from_bytes  # noqa: E402
from src.rag.rag_qa import answer_question, retrieve_with_citations  # noqa: E402
from src.rag.vector_store import (  # noqa: E402
    VectorStore,
    chunk_text_with_overlap,
    load_embedding_model,
)


@st.cache_resource(show_spinner="Loading embedding model...")
def get_cached_embedding_model() -> Any:
    """Load and cache the SentenceTransformer embedding model across reruns."""
    return load_embedding_model()


def build_document_index(
    pdf_bytes: bytes,
    embedding_model: Any,
) -> tuple[list[str], VectorStore]:
    """Extract PDF text in memory, split into overlapping chunks, and build a VectorStore."""
    full_text = extract_text_from_bytes(pdf_bytes, use_ocr_fallback=True)
    chunks = chunk_text_with_overlap(full_text)
    if not chunks:
        raise ValueError("No readable text found in PDF.")
    vector_store = VectorStore.from_chunks(chunks, embedding_model)
    return chunks, vector_store


def main() -> None:
    """Render the Streamlit Fashion AI Document Intelligence application."""
    st.set_page_config(
        page_title="Fashion AI Document Intelligence",
        layout="wide",
    )
    st.title("Fashion AI Document Intelligence Platform")
    st.sidebar.title("AI Business Copilot")

    uploaded_file = st.file_uploader(
        "Upload Fashion Business Document",
        type=["pdf"],
    )

    if uploaded_file is None:
        return

    st.success("PDF Uploaded Successfully")
    pdf_bytes = uploaded_file.getvalue()
    file_digest = hashlib.sha256(pdf_bytes).hexdigest()

    if st.session_state.get("doc_digest") != file_digest:
        try:
            with st.spinner("Extracting text and building vector database..."):
                embedding_model = get_cached_embedding_model()
                chunks, vector_store = build_document_index(pdf_bytes, embedding_model)
        except (ValueError, RuntimeError) as exc:
            for key in ("doc_digest", "doc_chunks", "vector_store"):
                st.session_state.pop(key, None)
            st.error(str(exc))
            st.stop()
            return

        st.session_state["doc_digest"] = file_digest
        st.session_state["doc_chunks"] = chunks
        st.session_state["vector_store"] = vector_store

    chunks = st.session_state["doc_chunks"]
    vector_store = st.session_state["vector_store"]
    st.info(f"Total Text Chunks: {len(chunks)}")
    st.success("Vector Database Ready")

    st.subheader("Ask Questions About Document")
    user_question = st.text_input("Enter your business question")

    if user_question and user_question.strip():
        try:
            client = get_gemini_client()
            with st.spinner("Analyzing Document..."):
                answer = answer_question(user_question, vector_store, client=client)
        except ValueError as exc:
            st.error(str(exc))
            return

        st.subheader("AI Business Insight")
        st.write(answer or "No response generated.")

        if hasattr(vector_store, "search_with_scores") or hasattr(vector_store, "search"):
            citations = retrieve_with_citations(user_question, vector_store)
            if citations:
                st.subheader("Source Citations")
                for citation in citations:
                    st.write(f"[Chunk {citation['chunk_id']}] {citation['text']}")


if __name__ == "__main__":
    main()
