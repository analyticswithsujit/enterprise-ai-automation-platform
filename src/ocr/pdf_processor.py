"""PDF text extraction utilities with per-page OCR fallback."""

from __future__ import annotations

import io
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import fitz

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def configure_tesseract(tesseract_cmd: str | None = None) -> str | None:
    """Resolve and configure the Tesseract executable path if available."""
    resolved = tesseract_cmd or os.getenv("TESSERACT_CMD") or shutil.which("tesseract")
    if resolved:
        import pytesseract

        pytesseract.pytesseract.tesseract_cmd = resolved
    return resolved


def _ocr_page(page: Any, *, tesseract_cmd: str | None = None) -> str:
    """Render a PyMuPDF page to PNG and extract text via Tesseract OCR."""
    try:
        import pytesseract
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError(
            "OCR dependencies (pytesseract and Pillow) are required for scanned PDFs."
        ) from exc

    configure_tesseract(tesseract_cmd)
    pix = page.get_pixmap()
    img_bytes = pix.tobytes("png")
    with Image.open(io.BytesIO(img_bytes)) as image:
        try:
            return pytesseract.image_to_string(image)
        except pytesseract.TesseractNotFoundError as exc:
            raise RuntimeError(
                "Tesseract OCR binary was not found. Install tesseract-ocr or set TESSERACT_CMD."
            ) from exc


def _extract_from_document(
    doc: fitz.Document,
    *,
    use_ocr_fallback: bool = True,
    force_ocr: bool = False,
    tesseract_cmd: str | None = None,
) -> str:
    """Extract text across all pages of an open PyMuPDF document."""
    page_texts: list[str] = []
    for page in doc:
        text = "" if force_ocr else page.get_text()
        if (force_ocr or not text.strip()) and use_ocr_fallback:
            text = _ocr_page(page, tesseract_cmd=tesseract_cmd)
        if text.strip():
            page_texts.append(text.strip())
    return "\n".join(page_texts)


def extract_text_from_pdf(
    pdf_path: str | os.PathLike[str],
    *,
    use_ocr_fallback: bool = True,
    force_ocr: bool = False,
    tesseract_cmd: str | None = None,
) -> str:
    """Extract text from a PDF file path, falling back to OCR per scanned page."""
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF file not found: {path}")

    with fitz.open(path) as doc:
        return _extract_from_document(
            doc,
            use_ocr_fallback=use_ocr_fallback,
            force_ocr=force_ocr,
            tesseract_cmd=tesseract_cmd,
        )


def extract_text_from_bytes(
    pdf_bytes: bytes,
    *,
    use_ocr_fallback: bool = True,
    force_ocr: bool = False,
    tesseract_cmd: str | None = None,
) -> str:
    """Extract text from in-memory PDF bytes without writing temporary files."""
    if not pdf_bytes:
        raise ValueError("PDF payload is empty.")

    with fitz.open(stream=pdf_bytes, filetype="pdf") as doc:
        return _extract_from_document(
            doc,
            use_ocr_fallback=use_ocr_fallback,
            force_ocr=force_ocr,
            tesseract_cmd=tesseract_cmd,
        )


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for testing PDF text extraction."""
    args = argv if argv is not None else sys.argv[1:]
    pdf_path = args[0] if args else "sample_docs/invoice.pdf"
    extracted = extract_text_from_pdf(pdf_path)
    print("OCR/Text Extraction Completed Successfully\n")
    print("========== EXTRACTED TEXT ==========\n")
    print(extracted[:3000])


if __name__ == "__main__":
    main()
