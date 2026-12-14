"""Tests for S3 storage, upload manager, and MCP product client."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests

from src.mcp import mcp_client
from src.storage import s3_client
from src.uploads import upload_manager


class _FakeS3:
    def __init__(self) -> None:
        self.uploads: list[tuple[str, str, str]] = []

    def list_buckets(self) -> dict[str, list[dict[str, str]]]:
        return {"Buckets": [{"Name": "fashion-raw"}, {"Name": "fashion-curated"}]}

    def upload_file(self, filename: str, bucket: str, key: str) -> None:
        self.uploads.append((filename, bucket, key))


def test_list_buckets() -> None:
    """list_buckets extracts bucket names cleanly."""
    assert s3_client.list_buckets(client=_FakeS3()) == ["fashion-raw", "fashion-curated"]


def test_upload_file_to_s3_validates_inputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """upload_file_to_s3 checks missing file, missing bucket, and uploads valid file."""
    monkeypatch.setattr(s3_client, "load_dotenv", lambda: None)
    monkeypatch.delenv("S3_BUCKET_NAME", raising=False)
    fake_s3 = _FakeS3()

    with pytest.raises(FileNotFoundError):
        s3_client.upload_file_to_s3(tmp_path / "missing.pdf", "k", bucket_name="b", client=fake_s3)

    sample = tmp_path / "doc.pdf"
    sample.write_bytes(b"%PDF-1.4")

    with pytest.raises(ValueError, match="S3_BUCKET_NAME"):
        s3_client.upload_file_to_s3(sample, "raw/doc.pdf", client=fake_s3)

    uri = s3_client.upload_file_to_s3(sample, "raw/doc.pdf", bucket_name="my-bucket", client=fake_s3)
    assert uri == "s3://my-bucket/raw/doc.pdf"
    assert fake_s3.uploads == [(str(sample), "my-bucket", "raw/doc.pdf")]


def test_upload_pdf_rejects_non_pdf_and_uploads_pdf(tmp_path: Path) -> None:
    """upload_manager.upload_pdf validates extension and uses raw-data/pdfs prefix."""
    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError, match=r"\.pdf"):
        upload_manager.upload_pdf(txt_file, bucket_name="b", client=_FakeS3())

    pdf_file = tmp_path / "invoice.pdf"
    pdf_file.write_bytes(b"%PDF-1.4")
    fake_s3 = _FakeS3()
    uri = upload_manager.upload_pdf(pdf_file, bucket_name="fashion-bucket", client=fake_s3)
    assert uri == "s3://fashion-bucket/raw-data/pdfs/invoice.pdf"


def test_fetch_products_checks_http_errors_and_schema(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """fetch_products uses timeout, raises on HTTP error, and validates payload schema."""
    captured: dict[str, object] = {}

    def fake_get_ok(url: str, timeout: float) -> SimpleNamespace:
        captured["timeout"] = timeout
        return SimpleNamespace(
            raise_for_status=lambda: None,
            json=lambda: {"products": [{"id": 1, "title": "Silk Scarf — Café"}]},
        )

    monkeypatch.setattr(requests, "get", fake_get_ok)
    data = mcp_client.fetch_products(timeout=10)
    assert captured["timeout"] == 10
    assert data["products"][0]["title"] == "Silk Scarf — Café"

    def fake_get_http_error(url: str, timeout: float) -> SimpleNamespace:
        def _raise() -> None:
            raise requests.HTTPError("503 Service Unavailable")

        return SimpleNamespace(raise_for_status=_raise, json=lambda: {})

    monkeypatch.setattr(requests, "get", fake_get_http_error)
    with pytest.raises(requests.HTTPError):
        mcp_client.fetch_products()

    def fake_get_bad_schema(url: str, timeout: float) -> SimpleNamespace:
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"unexpected": []})

    monkeypatch.setattr(requests, "get", fake_get_bad_schema)
    with pytest.raises(ValueError, match="products"):
        mcp_client.fetch_products()


def test_save_products_writes_utf8_and_syncs_to_s3(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unicode product data is written cleanly in UTF-8 and uploaded to S3."""
    payload = {"products": [{"id": 1, "title": "Crème Cashmere — €199"}]}
    monkeypatch.setattr(mcp_client, "fetch_products", lambda **_: payload)

    out_path = tmp_path / "nested" / "products.json"
    fake_s3 = _FakeS3()
    data, uri = mcp_client.sync_products_to_s3(
        output_path=out_path,
        bucket_name="fashion-bucket",
        client=fake_s3,
    )

    assert data == payload
    assert uri == "s3://fashion-bucket/raw-data/mcp/products.json"
    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    assert loaded == payload
