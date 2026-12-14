"""Document upload manager for S3 ingestion."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.storage.s3_client import upload_file_to_s3  # noqa: E402


def upload_pdf(
    file_path: str | os.PathLike[str] = "sample_docs/invoice.pdf",
    *,
    prefix: str = "raw-data/pdfs",
    bucket_name: str | None = None,
    client: Any | None = None,
) -> str:
    """Validate and upload a local PDF document to S3."""
    path = Path(file_path)
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Expected a .pdf file, got: {path.name}")

    clean_prefix = prefix.strip("/")
    s3_key = f"{clean_prefix}/{path.name}" if clean_prefix else path.name
    return upload_file_to_s3(
        path,
        s3_key,
        bucket_name=bucket_name,
        client=client,
    )


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint to upload a PDF document to S3."""
    args = argv if argv is not None else sys.argv[1:]
    file_path = args[0] if args else "sample_docs/invoice.pdf"
    uri = upload_pdf(file_path)
    print(f"{Path(file_path).name} uploaded successfully to {uri}")


if __name__ == "__main__":
    main()
