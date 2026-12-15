"""Minimal two-node LangGraph router between document Q&A and full analysis."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Literal, TypedDict

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.nlp.gemini_analyzer import DEFAULT_MODEL, analyze_document  # noqa: E402
from src.rag.rag_qa import answer_question_with_citations  # noqa: E402

RouteName = Literal["document_qa", "document_analysis"]

ANALYSIS_KEYWORDS = (
    "executive summary",
    "full analysis",
    "analyze document",
    "analyse document",
    "summarize",
    "summary",
    "strategic recommendations",
    "pricing analysis",
    "inventory analysis",
    "supplier observations",
    "risks or anomalies",
    "overall risk",
    "overview",
)


class AgentState(TypedDict, total=False):
    """State passed through the two-node document routing graph."""

    question: str
    document_text: str
    route: RouteName
    answer: str
    citations: list[dict[str, Any]]


def classify_question(question: str) -> RouteName:
    """Route broad analysis requests to document_analysis and specific queries to document_qa."""
    cleaned = question.strip().lower()
    if not cleaned:
        raise ValueError("Question cannot be empty.")

    if any(keyword in cleaned for keyword in ANALYSIS_KEYWORDS):
        return "document_analysis"
    return "document_qa"


def build_document_graph(
    vector_store: Any,
    *,
    client: Any | None = None,
    k: int = 5,
    model: str = DEFAULT_MODEL,
) -> Any:
    """Build and compile a two-node LangGraph workflow for QA vs. full-document analysis."""
    from langgraph.graph import END, START, StateGraph

    def document_qa_node(state: AgentState) -> dict[str, Any]:
        result = answer_question_with_citations(
            state["question"],
            vector_store,
            client=client,
            k=k,
            model=model,
        )
        return {
            "route": "document_qa",
            "answer": result["answer"],
            "citations": result["citations"],
        }

    def document_analysis_node(state: AgentState) -> dict[str, Any]:
        doc_text = (state.get("document_text") or "").strip()
        if not doc_text and hasattr(vector_store, "chunks"):
            doc_text = "\n".join(vector_store.chunks)
        analysis = analyze_document(doc_text, client=client, model=model)
        return {
            "route": "document_analysis",
            "answer": analysis,
            "citations": [],
        }

    graph = StateGraph(AgentState)
    graph.add_node("document_qa", document_qa_node)
    graph.add_node("document_analysis", document_analysis_node)
    graph.add_conditional_edges(
        START,
        lambda state: classify_question(state["question"]),
        {
            "document_qa": "document_qa",
            "document_analysis": "document_analysis",
        },
    )
    graph.add_edge("document_qa", END)
    graph.add_edge("document_analysis", END)
    return graph.compile()


def run_agent_query(
    question: str,
    vector_store: Any,
    *,
    document_text: str = "",
    client: Any | None = None,
    k: int = 5,
    model: str = DEFAULT_MODEL,
) -> dict[str, Any]:
    """Execute the compiled LangGraph router for a single user query."""
    classify_question(question)
    compiled = build_document_graph(
        vector_store,
        client=client,
        k=k,
        model=model,
    )
    result = compiled.invoke(
        {
            "question": question.strip(),
            "document_text": document_text,
        }
    )
    return {
        "route": result["route"],
        "answer": result["answer"],
        "citations": result.get("citations", []),
    }
