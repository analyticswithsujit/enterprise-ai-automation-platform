"""Gemini-powered business document analysis."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.ocr.pdf_processor import extract_text_from_pdf  # noqa: E402

DEFAULT_MODEL = "gemini-2.5-flash"


def get_gemini_client(api_key: str | None = None) -> Any:
    """Create an authenticated Gemini API client."""
    load_dotenv()
    resolved_key = (api_key or os.getenv("GEMINI_API_KEY") or "").strip()
    if not resolved_key:
        raise ValueError(
            "GEMINI_API_KEY is not configured. Set it in your environment or .env file."
        )

    from google import genai

    return genai.Client(api_key=resolved_key)


def build_analysis_prompt(document_text: str) -> str:
    """Construct the structured fashion business analysis prompt."""
    if not document_text or not document_text.strip():
        raise ValueError("Cannot analyze an empty document.")

    return f"""You are an AI fashion business analyst.

Analyze this document and provide:

1. Executive Summary
2. Important Business Insights
3. Pricing Analysis
4. Inventory Analysis
5. Supplier Observations
6. Risks or anomalies
7. Strategic Recommendations

Document Content:
{document_text}
"""


def analyze_document(
    document_text: str,
    *,
    client: Any | None = None,
    model: str = DEFAULT_MODEL,
) -> str:
    """Generate a structured business analysis for extracted document text."""
    prompt = build_analysis_prompt(document_text)
    active_client = client or get_gemini_client()
    response = active_client.models.generate_content(model=model, contents=prompt)
    return (getattr(response, "text", None) or "").strip()


def analyze_pdf(
    pdf_path: str | os.PathLike[str],
    *,
    client: Any | None = None,
    model: str = DEFAULT_MODEL,
) -> str:
    """Extract text from a PDF and run Gemini business analysis."""
    full_text = extract_text_from_pdf(pdf_path)
    return analyze_document(full_text, client=client, model=model)


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for running business analysis on a PDF."""
    args = argv if argv is not None else sys.argv[1:]
    pdf_path = args[0] if args else "sample_docs/invoice.pdf"
    analysis = analyze_pdf(pdf_path)
    print("\n========== GEMINI BUSINESS ANALYSIS ==========\n")
    print(analysis)


if __name__ == "__main__":
    main()
