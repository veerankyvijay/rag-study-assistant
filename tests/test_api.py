"""Tests for the FastAPI endpoints (fast pipeline swapped in, no model download)."""

import pytest
from fastapi.testclient import TestClient

from app.main import app, get_pipeline
from tests.conftest import SAMPLE_PDF


@pytest.fixture
def client(pipeline):
    app.dependency_overrides[get_pipeline] = lambda: pipeline
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_health(client) -> None:
    assert client.get("/health").json() == {"status": "ok"}


def test_ask_before_ingest_returns_409(client) -> None:
    assert client.post("/ask", json={"question": "What is duality?"}).status_code == 409


def test_ingest_then_ask(client) -> None:
    with SAMPLE_PDF.open("rb") as f:
        r = client.post("/ingest", files={"file": ("notes.pdf", f, "application/pdf")})
    assert r.status_code == 200
    assert r.json()["chunks_added"] > 0
    r = client.post("/ask", json={"question": "What is a shadow price?", "top_k": 2})
    body = r.json()
    assert r.status_code == 200
    assert len(body["sources"]) == 2
    assert body["sources"][0]["source"] == "notes.pdf"


def test_rejects_non_pdf_and_short_question(client) -> None:
    r = client.post("/ingest", files={"file": ("a.txt", b"hello", "text/plain")})
    assert r.status_code == 400
    assert client.post("/ask", json={"question": "hi"}).status_code == 422
