"""Tests for PDF text extraction and OCR fallback utilities."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import fitz
import pytest

from src.ocr import pdf_processor


def _make_pdf_bytes(pages: list[str | None]) -> bytes:
    """Create an in-memory PDF where None represents a blank/scanned page."""
    doc = fitz.open()
    for content in pages:
        page = doc.new_page()
        if content:
            page.insert_text((72, 72), content)
    data = doc.tobytes()
    doc.close()
    return data


def test_extract_text_from_sample_invoice_pdf() -> None:
    """Real sample_docs/invoice.pdf extracts non-empty text across 2 pages."""
    sample = Path("sample_docs/invoice.pdf")
    assert sample.is_file()
    text = pdf_processor.extract_text_from_pdf(sample, use_ocr_fallback=False)
    assert "CORPORATE PERFORMANCE REPORT" in text
    assert "Apex Logistics" in text


def test_extract_text_joins_pages_with_newline(tmp_path: Path) -> None:
    """Pages must be joined with newline so boundary words do not merge."""
    pdf_path = tmp_path / "multipage.pdf"
    pdf_path.write_bytes(_make_pdf_bytes(["Line on page one", "Line on page two"]))

    text = pdf_processor.extract_text_from_pdf(pdf_path, use_ocr_fallback=False)
    assert text == "Line on page one\nLine on page two"


def test_extract_text_from_missing_file_raises() -> None:
    """Missing PDF file raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        pdf_processor.extract_text_from_pdf("does_not_exist.pdf")


def test_extract_text_from_empty_bytes_raises() -> None:
    """Empty PDF byte payload raises ValueError."""
    with pytest.raises(ValueError, match="empty"):
        pdf_processor.extract_text_from_bytes(b"")


def test_per_page_ocr_fallback_only_runs_for_blank_pages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mixed PDF runs OCR only on blank/scanned pages and preserves text pages."""
    pdf_bytes = _make_pdf_bytes(["Embedded page text", None])
    ocr_calls: list[int] = []

    def fake_ocr(page, *, tesseract_cmd=None) -> str:
        ocr_calls.append(page.number)
        return "Scanned page OCR text"

    monkeypatch.setattr(pdf_processor, "_ocr_page", fake_ocr)

    text = pdf_processor.extract_text_from_bytes(pdf_bytes, use_ocr_fallback=True)
    assert ocr_calls == [1]
    assert text == "Embedded page text\nScanned page OCR text"


def test_configure_tesseract_uses_env_var(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """configure_tesseract respects TESSERACT_CMD without hardcoded user paths."""
    fake_pytesseract = SimpleNamespace(
        pytesseract=SimpleNamespace(tesseract_cmd=None),
        TesseractNotFoundError=RuntimeError,
        image_to_string=lambda img: "ok",
    )
    monkeypatch.setitem(sys.modules, "pytesseract", fake_pytesseract)
    monkeypatch.setenv("TESSERACT_CMD", "/usr/bin/tesseract")

    resolved = pdf_processor.configure_tesseract()
    assert resolved == "/usr/bin/tesseract"
    assert fake_pytesseract.pytesseract.tesseract_cmd == "/usr/bin/tesseract"
