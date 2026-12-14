"""Tests for Streamlit dashboard module using a lightweight Streamlit stub."""

from __future__ import annotations

import importlib
import sys
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace

import fitz
import pytest


def _make_fake_streamlit(*, uploaded_file=None, question: str = "") -> ModuleType:
    """Build a minimal Streamlit stub to verify app.py logic without a live server."""
    st_mod = ModuleType("streamlit")
    st_mod.session_state = {}
    st_mod.messages: list[tuple[str, str]] = []
    st_mod.stopped = False

    def cache_resource(**_kwargs):
        return lambda fn: fn

    st_mod.cache_resource = cache_resource
    st_mod.set_page_config = lambda **_kwargs: None
    st_mod.title = lambda text: None
    st_mod.sidebar = SimpleNamespace(title=lambda text: None)
    st_mod.file_uploader = lambda *_args, **_kwargs: uploaded_file
    st_mod.spinner = lambda _text="": nullcontext()
    st_mod.subheader = lambda text: None
    st_mod.text_input = lambda _label: question
    st_mod.success = lambda msg: st_mod.messages.append(("success", str(msg)))
    st_mod.info = lambda msg: st_mod.messages.append(("info", str(msg)))
    st_mod.warning = lambda msg: st_mod.messages.append(("warning", str(msg)))
    st_mod.error = lambda msg: st_mod.messages.append(("error", str(msg)))
    st_mod.write = lambda msg: st_mod.messages.append(("write", str(msg)))

    def _stop() -> None:
        st_mod.stopped = True

    st_mod.stop = _stop
    return st_mod


def _load_app_with_stub(monkeypatch: pytest.MonkeyPatch, st_mod: ModuleType):
    monkeypatch.setitem(sys.modules, "streamlit", st_mod)
    sys.modules.pop("src.dashboard.app", None)
    return importlib.import_module("src.dashboard.app")


def test_dashboard_idle_when_no_file_uploaded(monkeypatch: pytest.MonkeyPatch) -> None:
    """Dashboard renders cleanly and returns early when no PDF is uploaded."""
    st_mod = _make_fake_streamlit(uploaded_file=None)
    app = _load_app_with_stub(monkeypatch, st_mod)
    app.main()
    assert st_mod.messages == []


def test_dashboard_processes_pdf_and_answers_question(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Uploading a PDF indexes chunks once in session_state and answers questions."""
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Silk scarf wholesale price is $24.\nMOQ is 50 units.")
    pdf_bytes = doc.tobytes()
    doc.close()

    uploaded = SimpleNamespace(getvalue=lambda: pdf_bytes)
    st_mod = _make_fake_streamlit(uploaded_file=uploaded, question="What is the price?")
    app = _load_app_with_stub(monkeypatch, st_mod)

    monkeypatch.setattr(app, "get_cached_embedding_model", lambda: object())
    monkeypatch.setattr(
        app,
        "build_document_index",
        lambda data, model: (["Silk scarf wholesale price is $24.", "MOQ is 50 units."], "STORE"),
    )
    monkeypatch.setattr(app, "get_gemini_client", lambda: object())
    monkeypatch.setattr(
        app,
        "answer_question",
        lambda q, store, client=None: f"Answered '{q}' from {store}",
    )

    app.main()
    assert ("info", "Total Text Chunks: 2") in st_mod.messages
    assert ("write", "Answered 'What is the price?' from STORE") in st_mod.messages


def test_dashboard_handles_empty_pdf_gracefully(monkeypatch: pytest.MonkeyPatch) -> None:
    """Empty PDF clears stale state, shows an error, and stops."""
    st_mod = _make_fake_streamlit(
        uploaded_file=SimpleNamespace(getvalue=lambda: b"%PDF-empty"),
        question="",
    )
    st_mod.session_state["doc_digest"] = "stale"
    app = _load_app_with_stub(monkeypatch, st_mod)

    monkeypatch.setattr(app, "get_cached_embedding_model", lambda: object())

    def _raise_empty(_bytes, _model):
        raise ValueError("No readable text found in PDF.")

    monkeypatch.setattr(app, "build_document_index", _raise_empty)

    app.main()
    assert st_mod.stopped is True
    assert "doc_digest" not in st_mod.session_state
    assert ("error", "No readable text found in PDF.") in st_mod.messages
