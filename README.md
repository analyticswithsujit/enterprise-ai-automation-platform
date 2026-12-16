# Enterprise AI Automation Platform

AI-powered PDF document intelligence platform using PyMuPDF, Tesseract OCR fallback, SentenceTransformers + FAISS vector search, Google Gemini analysis/RAG Q&A, AWS S3 storage, and a Streamlit dashboard.

## Local Setup

```bash
python -m venv venv
# Windows: venv\Scripts\activate
# Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
```

Configure environment variables in `.env`:

- `GEMINI_API_KEY` — Google Gemini API key
- `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` / `S3_BUCKET_NAME` — optional AWS S3 ingestion
- `TESSERACT_CMD` — optional path to `tesseract` binary if not on `PATH`

Run the Streamlit dashboard:

```bash
streamlit run src/dashboard/app.py
```

Run the 10-question retrieval evaluation (offline TF-IDF baseline vs. overlap chunking):

```bash
python src/rag/eval_retrieval.py --offline --compare
```

## Testing & Linting

```bash
pip install -r requirements-dev.txt
ruff check src tests
pytest
```

## CI & Auto-Merge Setup

- [CI workflow](.github/workflows/ci.yml): runs `ruff check`, `compileall`, and `pytest` on every push and pull request targeting `main`.
- [Auto-merge workflow](.github/workflows/auto-merge.yml): runs after `CI` succeeds on a pull request and squash-merges non-draft same-repo PRs from Dependabot or carrying the `auto-merge` label.

To activate auto-merge in GitHub repository settings:

1. **Settings → General → Pull Requests**: enable **Allow auto-merge**.
2. **Settings → Branches → Branch protection rules (`main`)**: enable **Require status checks to pass before merging** and select **`lint-and-test`**.
3. **Settings → Actions → General → Workflow permissions**: ensure GitHub Actions can read/write pull requests (or keep the workflow's scoped `pull-requests: write` + `contents: write` enabled).
