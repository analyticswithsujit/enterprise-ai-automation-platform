"""AWS S3 client and upload helpers."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))


def get_s3_client(
    aws_access_key_id: str | None = None,
    aws_secret_access_key: str | None = None,
    region_name: str | None = None,
) -> Any:
    """Create a boto3 S3 client using explicit credentials or environment config."""
    load_dotenv()
    import boto3

    kwargs: dict[str, str] = {}
    key_id = aws_access_key_id or os.getenv("AWS_ACCESS_KEY_ID")
    secret = aws_secret_access_key or os.getenv("AWS_SECRET_ACCESS_KEY")
    region = region_name or os.getenv("AWS_DEFAULT_REGION")

    if key_id and secret:
        kwargs["aws_access_key_id"] = key_id
        kwargs["aws_secret_access_key"] = secret
    if region:
        kwargs["region_name"] = region

    return boto3.client("s3", **kwargs)


def resolve_bucket_name(bucket_name: str | None = None) -> str:
    """Resolve and validate the target S3 bucket name."""
    load_dotenv()
    resolved = (bucket_name or os.getenv("S3_BUCKET_NAME") or "").strip()
    if not resolved:
        raise ValueError(
            "S3_BUCKET_NAME is not configured. Set it in your environment or .env file."
        )
    return resolved


def list_buckets(client: Any | None = None) -> list[str]:
    """Return the list of accessible S3 bucket names."""
    s3 = client or get_s3_client()
    response = s3.list_buckets()
    return [bucket["Name"] for bucket in response.get("Buckets", [])]


def upload_file_to_s3(
    file_path: str | os.PathLike[str],
    s3_key: str,
    *,
    bucket_name: str | None = None,
    client: Any | None = None,
) -> str:
    """Upload a local file to S3 and return the resulting s3:// URI."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"File not found for S3 upload: {path}")
    if not s3_key or not s3_key.strip():
        raise ValueError("S3 object key cannot be empty.")

    resolved_bucket = resolve_bucket_name(bucket_name)
    s3 = client or get_s3_client()
    s3.upload_file(str(path), resolved_bucket, s3_key)
    return f"s3://{resolved_bucket}/{s3_key}"


def main() -> None:
    """CLI entrypoint to verify S3 connectivity and list buckets."""
    buckets = list_buckets()
    print("S3 Connected Successfully")
    for bucket in buckets:
        print(bucket)


if __name__ == "__main__":
    main()
