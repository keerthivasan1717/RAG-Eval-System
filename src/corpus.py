"""Fetch a curated set of FastAPI Markdown docs as our RAG corpus."""

from __future__ import annotations

from pathlib import Path

import httpx

BASE_URL = "https://raw.githubusercontent.com/fastapi/fastapi/master/docs/en/docs"

DOC_PATHS = [
    "tutorial/first-steps.md",
    "tutorial/path-params.md",
    "tutorial/query-params.md",
    "tutorial/body.md",
    "tutorial/query-params-str-validations.md",
    "tutorial/path-params-numeric-validations.md",
    "tutorial/body-multiple-params.md",
    "tutorial/body-fields.md",
    "tutorial/response-model.md",
    "tutorial/response-status-code.md",
    "tutorial/request-forms.md",
    "tutorial/request-files.md",
    "tutorial/handling-errors.md",
    "tutorial/dependencies/index.md",
    "tutorial/dependencies/classes-as-dependencies.md",
    "tutorial/dependencies/sub-dependencies.md",
    "tutorial/dependencies/dependencies-with-yield.md",
    "tutorial/security/first-steps.md",
    "tutorial/security/oauth2-jwt.md",
    "tutorial/middleware.md",
    "tutorial/cors.md",
    "tutorial/sql-databases.md",
    "tutorial/background-tasks.md",
    "tutorial/testing.md",
    "advanced/events.md",
    "advanced/websockets.md",
    "advanced/async-tests.md",
    "advanced/settings.md",
]


def fetch_fastapi_docs(output_dir: str | Path = "data/raw") -> list[Path]:
    """Download FastAPI Markdown docs into `output_dir` if not already cached."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    with httpx.Client(timeout=20.0, follow_redirects=True) as client:
        for rel in DOC_PATHS:
            doc_name = rel.replace("/", "__")
            target = out / doc_name
            if not target.exists():
                url = f"{BASE_URL}/{rel}"
                resp = client.get(url)
                resp.raise_for_status()
                target.write_text(resp.text, encoding="utf-8")
            saved.append(target)

    return saved


if __name__ == "__main__":
    files = fetch_fastapi_docs()
    print(f"Ready: {len(files)} FastAPI Markdown documents in data/raw/")

