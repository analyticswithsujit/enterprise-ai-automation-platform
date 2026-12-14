"""MCP product feed client and S3 synchronization utilities."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import requests

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.storage.s3_client import upload_file_to_s3  # noqa: E402

MCP_URL = "https://dummyjson.com/products"
DEFAULT_TIMEOUT_SECONDS = 15


def fetch_products(
    url: str = MCP_URL,
    *,
    timeout: int | float = DEFAULT_TIMEOUT_SECONDS,
) -> dict[str, Any]:
    """Fetch and validate product catalog JSON from the MCP endpoint."""
    response = requests.get(url, timeout=timeout)
    response.raise_for_status()
    data = response.json()

    if not isinstance(data, dict) or not isinstance(data.get("products"), list):
        raise ValueError("Invalid MCP response: expected JSON object with 'products' list.")
    return data


def save_products(
    data: dict[str, Any],
    output_path: str | os.PathLike[str] = "products.json",
) -> Path:
    """Persist product catalog JSON locally using UTF-8 encoding."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)
    return path


def sync_products_to_s3(
    *,
    url: str = MCP_URL,
    output_path: str | os.PathLike[str] = "products.json",
    s3_key: str = "raw-data/mcp/products.json",
    bucket_name: str | None = None,
    client: Any | None = None,
    timeout: int | float = DEFAULT_TIMEOUT_SECONDS,
) -> tuple[dict[str, Any], str]:
    """Fetch MCP products, save locally, and upload to S3."""
    data = fetch_products(url=url, timeout=timeout)
    saved_path = save_products(data, output_path=output_path)
    uri = upload_file_to_s3(
        saved_path,
        s3_key,
        bucket_name=bucket_name,
        client=client,
    )
    return data, uri


def main() -> None:
    """CLI entrypoint to sync MCP products locally and to S3."""
    data, uri = sync_products_to_s3()
    products = data["products"]
    print("MCP Data Fetched Successfully")
    print(f"Total Products: {len(products)}")
    if products:
        print("\nSample Product:")
        print(products[0].get("title", "<untitled>"))
    print(f"JSON Uploaded to S3 Successfully: {uri}")


if __name__ == "__main__":
    main()
