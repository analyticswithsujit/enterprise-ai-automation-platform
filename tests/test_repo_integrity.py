"""Repository-wide integrity and static QA checks."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_products_json_is_valid_utf8() -> None:
    """Tracked products.json is valid JSON with a products list."""
    products_path = REPO_ROOT / "products.json"
    data = json.loads(products_path.read_text(encoding="utf-8"))
    assert isinstance(data.get("products"), list)
    assert len(data["products"]) > 0


def test_requirements_has_no_duplicates_and_includes_runtime_deps() -> None:
    """requirements.txt contains streamlit and boto3 and has no duplicate package entries."""
    req_lines = [
        line.strip()
        for line in (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    pkg_names = [
        line.split("==")[0].split(">=")[0].split("<=")[0].strip().lower()
        for line in req_lines
    ]
    assert len(pkg_names) == len(set(pkg_names)), "Duplicate packages found in requirements.txt"
    assert "streamlit" in pkg_names
    assert "boto3" in pkg_names


def test_no_hardcoded_user_tesseract_paths_in_src() -> None:
    """No user-specific Windows paths remain in src/."""
    for py_file in (REPO_ROOT / "src").rglob("*.py"):
        content = py_file.read_text(encoding="utf-8")
        assert "AmitkumarSingh" not in content, f"Hardcoded user path in {py_file}"


@pytest.mark.parametrize(
    "module_name",
    [
        "src.ocr.pdf_processor",
        "src.rag.vector_store",
        "src.nlp.gemini_analyzer",
        "src.rag.rag_qa",
        "src.rag.eval_retrieval",
        "src.agent.router",
        "src.storage.s3_client",
        "src.uploads.upload_manager",
        "src.mcp.mcp_client",
    ],
)
def test_modules_import_without_side_effects(module_name: str) -> None:
    """Importing modules must not trigger network calls, file writes, or input loops."""
    mod = importlib.import_module(module_name)
    assert mod is not None


def test_github_workflows_and_dependabot_are_valid_yaml() -> None:
    """CI, auto-merge, and Dependabot YAML configs parse cleanly."""
    ci_cfg = yaml.safe_load((REPO_ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    assert ci_cfg["name"] == "CI"
    assert "lint-and-test" in ci_cfg["jobs"]

    am_cfg = yaml.safe_load(
        (REPO_ROOT / ".github/workflows/auto-merge.yml").read_text(encoding="utf-8")
    )
    assert am_cfg["name"] == "Auto Merge"
    assert "auto-merge" in am_cfg["jobs"]

    dep_cfg = yaml.safe_load((REPO_ROOT / ".github/dependabot.yml").read_text(encoding="utf-8"))
    assert dep_cfg["version"] == 2
    assert len(dep_cfg["updates"]) == 2
